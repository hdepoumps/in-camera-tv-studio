"""Shooting session state machine and broadcast to the pilot pages (ARCHITECTURE.md §7, protocol.ts).

Every presenter-facing text is kept in ENGLISH with its parameters (`Instruction.text` + `params`) and translated
with `studio.i18n.tr(text, locale, **params)` only when a message is sent, in the session locale (`cfg.ui.locale`
at start, changed by the `set_locale` command). Switching the locale re-sends the state and the last instruction.

`Session` is also the notifier of `CalibrationSequence`: a callable `session(event)`, safe from any thread.
Events are either `/ws/pilot` protocol messages (instruction, light, alert, measurements, ready_to_shoot) carrying
untranslated text, or internal events that change the state and then broadcast it:

    {"type": "instruction", "text", "params"?, "level"?, "step"?}   (or "instruction": Instruction)
    {"type": "light", "color"}
    {"type": "alert", "code", "text", "params"?, "blocking"?}
    {"type": "alert.clear", "code", "restore_light"?}   (the cause of a blocking alert is gone)
    {"type": "measurements", "measurements"}
    {"type": "ready_to_shoot"}
    {"type": "step", "key", "status", "detail"?, "params"?}
    {"type": "session.state", "state", "force"?}
    {"type": "session.criteria", "criteria": [Criterion | dict]}
    {"type": "session.seam", "mean_y_px", "points_px"}
    {"type": "session.scene", "scene_id"}
    {"type": "session.backdrop", "shown", "scene_id"?}   (what the TV shows: the backdrop, or a pattern / idle)
    {"type": "session.recording", "active", "duration_s", "file"}

Blocking alerts are tracked by code (`active_alerts`): the state is "alert" while at least one is active, and
`clear_alert(code)` (the TV page is back, the stream is back...) returns to the state before the alerts once none is
left (and, with `restore_light`, to the light requested before the first one). While a take is recording, the
"alert" state does not widen the allowed transitions: only "ready" (stop) stays possible.

Green light: it never shows while no backdrop is on the TV. A green request is shown orange until the sequence
reports the backdrop on the TV (`session.backdrop`), with the instruction to choose a scene; the "backdrop"
criterion is added to the published criteria.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Literal, Optional

from studio.contracts import Config, Criterion, Instruction
from studio.i18n import LOCALES_DIR, tr

log = logging.getLogger(__name__)

STATES = ("idle", "warmup", "checks", "lighting", "empty_calibration", "remove_probe", "seating",
          "recalibration", "ready", "shooting", "alert")

# Allowed transitions (in addition to: to itself, to "alert", to "idle", and from "alert" to any state).
TRANSITIONS: dict[str, set[str]] = {
    "idle": {"warmup", "checks", "lighting", "empty_calibration"},
    "warmup": {"checks", "lighting", "empty_calibration"},
    "checks": {"warmup", "lighting", "empty_calibration"},
    "lighting": {"checks", "empty_calibration", "ready"},
    "empty_calibration": {"lighting", "checks", "remove_probe"},
    "remove_probe": {"empty_calibration", "seating"},
    "seating": {"remove_probe", "empty_calibration", "recalibration"},
    "recalibration": {"seating", "empty_calibration", "ready"},
    "ready": {"lighting", "empty_calibration", "remove_probe", "seating", "recalibration", "shooting"},
    "shooting": {"ready"},
    "alert": set(STATES),
}

# Step keys and English titles (translated at send time).
STEPS: list[tuple[str, str]] = [
    ("warmup", "TV warm-up"),
    ("checks", "Settings locked (TV, computer, camera)"),
    ("lens", "Lens calibration (ChArUco, once)"),
    ("lighting", "Lighting capture (360 camera)"),
    ("empty_calibration", "Empty-set calibration"),
    ("remove_probe", "Remove the 360 camera"),
    ("seating", "Presenter seating"),
    ("recalibration", "Short recalibration"),
    ("backdrop", "Final backdrop on the TV"),
    ("ready", "Ready to shoot"),
]

MANUAL_CHECKS = ("battery", "sd_card")   # the webcam stream does not report these
HISTORY_SIZE = 20                        # instructions / alerts replayed to a page that connects

# Texts produced by this module (all have an entry in locales/fr/orchestrator.json).
TEXT_WARMUP_DONE = "TV warm-up finished: you can start the calibration."
TEXT_WARMUP_DETAIL = "TV warmed up"
TEXT_CONFIRMED = "confirmed manually"
TEXT_CRIT_NO_BACKDROP = "No backdrop on the TV: choose a scene on the pilot page (the light turns green once it is shown)."
TEXT_NO_BACKDROP_VALUE = "none"
BACKDROP_CRITERION = "backdrop"

StepStatus = Literal["todo", "running", "ok", "failed"]
LightColor = Literal["red", "orange", "green"]
LIGHT_COLORS = ("red", "orange", "green")
STEP_STATUSES = ("todo", "running", "ok", "failed")


class TransitionError(RuntimeError):
    pass


def available_locales() -> list[str]:
    """English plus every locale that has a catalog in locales/."""
    found = {"en"}
    if LOCALES_DIR.exists():
        found |= {p.stem for p in LOCALES_DIR.glob("*.json")}
        found |= {p.name for p in LOCALES_DIR.iterdir() if p.is_dir()}
    return sorted(found)


def _drop_none(d: dict[str, Any]) -> dict[str, Any]:
    """Optional protocol fields are omitted rather than sent as null."""
    return {k: v for k, v in d.items() if v is not None}


class Session:
    """Session state machine + broadcast to every `/ws/pilot` client."""

    def __init__(self, cfg: Config, mode: Literal["real", "simulation"] = "real",
                 clock: Callable[[], float] = time.monotonic):
        self.cfg = cfg
        self.mode = mode
        self.clock = clock
        self.locale = cfg.ui.locale
        self._lock = threading.RLock()
        self.state = "idle"
        self.state_before_alert: Optional[str] = None
        self.active_alerts: dict[str, dict[str, Any]] = {}   # blocking alerts not cleared yet, by code
        self._light_before_alerts: Optional[LightColor] = None
        # step: {"key", "title" (English), "status", "detail" (English or None), "params"}
        self.steps: dict[str, dict[str, Any]] = {
            key: {"key": key, "title": title, "status": "todo", "detail": None, "params": {}} for key, title in STEPS}
        self.light: LightColor = "red"
        self.requested_light: LightColor = "red"     # what the sequence asked; green is capped without a backdrop
        self.backdrop_on_tv = False
        self.backdrop_scene: Optional[str] = None
        self._cap_notified = False
        self.scene_id: Optional[str] = None
        self.seam_y_px: Optional[float] = None
        self.seam_points_px: Optional[list[list[float]]] = None
        self.recording: dict[str, Any] = {"active": False, "duration_s": 0.0, "file": None}
        self.checks: dict[str, bool] = {c: False for c in MANUAL_CHECKS}
        self.criteria: list[Criterion] = []
        self.instructions: deque[Instruction] = deque(maxlen=HISTORY_SIZE)
        self.alerts: deque[dict[str, Any]] = deque(maxlen=HISTORY_SIZE)
        self.measurements: dict[str, Any] = {}
        self._warmup_start: Optional[float] = None
        self._warmup_skipped = False
        self._timer: Optional[asyncio.TimerHandle] = None
        self._subscribers: list[Callable[[dict[str, Any]], Any]] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ------------------------------------------------------------------ translation
    def t(self, text: str, **params: Any) -> str:
        """Translate an English text into the session locale."""
        return tr(text, self.locale, **params)

    def translate_instruction(self, ins: Instruction) -> dict[str, Any]:
        return _drop_none({"type": "instruction", "text": self.t(ins.text, **ins.params), "level": ins.level,
                           "step": ins.step})

    def set_locale(self, locale: str) -> None:
        """Change the locale of server texts; re-sends the state and the last instruction, translated."""
        locale = str(locale)
        if locale not in available_locales():
            raise ValueError(f"Unknown locale: {locale}")
        with self._lock:
            self.locale = locale
            last = self.instructions[-1] if self.instructions else None
        self.broadcast_state()
        if last is not None:
            self.broadcast(self.translate_instruction(last))

    # ------------------------------------------------------------------ broadcast
    def attach_loop(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Event loop where sends to clients are scheduled (called by the app at start-up)."""
        self._loop = loop or asyncio.get_running_loop()

    def subscribe(self, fn: Callable[[dict[str, Any]], Any]) -> Callable[[], None]:
        """Add a recipient (plain function or coroutine function); returns the unsubscribe function."""
        with self._lock:
            self._subscribers.append(fn)

        def unsubscribe() -> None:
            with self._lock:
                if fn in self._subscribers:
                    self._subscribers.remove(fn)
        return unsubscribe

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def broadcast(self, message: dict[str, Any]) -> None:
        """Send an (already translated) protocol message to every subscriber. Safe from any thread."""
        with self._lock:
            subs = list(self._subscribers)
        for fn in subs:
            if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__call__", None)):
                self._schedule(fn, message)
            else:
                try:
                    fn(message)
                except Exception:   # a broken recipient does not block the others
                    log.exception("Cannot send to a subscriber")

    def _schedule(self, fn: Callable[[dict[str, Any]], Any], message: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        async def send() -> None:
            try:
                await fn(message)
            except Exception:
                log.debug("Pilot client disconnected during a send", exc_info=True)

        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is loop:
            loop.create_task(send())
        else:
            loop.call_soon_threadsafe(lambda: loop.create_task(send()))

    def broadcast_state(self) -> None:
        self.broadcast({"type": "state", "state": self.state_json()})

    def initial_messages(self) -> list[dict[str, Any]]:
        """What a connecting client receives: the state, the light, the latest instructions."""
        with self._lock:
            out: list[dict[str, Any]] = [{"type": "state", "state": self.state_json()},
                                         {"type": "light", "color": self.light}]
            out += [self.translate_instruction(i) for i in self.instructions]
            if self.measurements:
                out.append({"type": "measurements", "measurements": dict(self.measurements)})
            return out

    # ------------------------------------------------------------------ notifier
    def __call__(self, event: dict[str, Any]) -> None:
        self.handle_event(event)

    def handle_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type")
        if kind == "instruction":
            ins = ev.get("instruction")
            if ins is None:
                ins = Instruction(text=ev.get("text", ""), level=ev.get("level", "info"), step=ev.get("step"),
                                  params=ev.get("params") or {})
            self.instruct(ins)
        elif kind == "light":
            self.set_light(ev["color"])
        elif kind == "alert":
            self.alert(ev.get("code", "alert"), ev.get("text", ""), ev.get("params") or {},
                       blocking=bool(ev.get("blocking", False)))
        elif kind == "alert.clear":
            self.clear_alert(str(ev.get("code", "")), restore_light=bool(ev.get("restore_light", False)))
        elif kind == "measurements":
            self.publish_measurements(ev.get("measurements", {}))
        elif kind == "ready_to_shoot":
            self.ready_to_shoot()
        elif kind == "step":
            self.set_step(ev["key"], ev["status"], ev.get("detail"), ev.get("params"))
        elif kind == "session.state":
            self.change_state(ev["state"], force=bool(ev.get("force", False)))
        elif kind == "session.criteria":
            self.set_criteria(ev.get("criteria", []))
        elif kind == "session.seam":
            self.set_seam(ev.get("mean_y_px"), ev.get("points_px"))
        elif kind == "session.scene":
            self.select_scene(ev.get("scene_id"))
        elif kind == "session.backdrop":
            self.set_backdrop(bool(ev.get("shown", False)), ev.get("scene_id"))
        elif kind == "session.recording":
            self.set_recording(ev.get("active", False), ev.get("duration_s", 0.0), ev.get("file"))
        else:
            log.warning("Unknown session event: %s", kind)

    # ------------------------------------------------------------------ state machine
    def transition_allowed(self, to: str) -> bool:
        if to not in STATES:
            return False
        frm = self.state
        if frm == "alert" and self.recording.get("active"):
            # a take is still recording: an alert must not open the calibration / lighting states
            return to in ("alert", "shooting", "ready", "idle")
        return to in (frm, "alert", "idle") or to in TRANSITIONS.get(frm, set())

    def change_state(self, to: str, force: bool = False) -> None:
        with self._lock:
            if to not in STATES:
                raise TransitionError(f"Unknown state: {to}")
            if not force and not self.transition_allowed(to):
                raise TransitionError(f"Transition not allowed: {self.state} -> {to}")
            if to == "alert" and self.state != "alert":
                self.state_before_alert = self.state
            elif to != "alert":
                self.active_alerts.clear()   # left the alert state some other way (stop, new action)
            self.state = to
            if to in self.steps and self.steps[to]["status"] in ("todo", "failed"):
                self.steps[to]["status"] = "running"
            start_warmup = to == "warmup" and self._warmup_start is None
        if start_warmup:
            self.start_warmup(broadcast=False)
        self.broadcast_state()

    def leave_alert(self) -> None:
        """Return to the state before the alert (or "ready"); forgets the blocking alerts still listed."""
        with self._lock:
            if self.state != "alert":
                return
            to = self.state_before_alert or "ready"
            self.state_before_alert = None
            self.active_alerts.clear()
        self.change_state(to, force=True)

    def set_step(self, key: str, status: StepStatus, detail: Optional[str] = None,
                 params: Optional[dict[str, Any]] = None) -> None:
        if status not in STEP_STATUSES:
            raise ValueError(f"Unknown step status: {status}")
        with self._lock:
            if key not in self.steps:
                self.steps[key] = {"key": key, "title": key, "status": "todo", "detail": None, "params": {}}
            step = self.steps[key]
            step["status"] = status
            if detail is not None:
                step["detail"] = detail
                step["params"] = dict(params or {})
        self.broadcast_state()

    def current_step(self) -> Optional[str]:
        with self._lock:
            for key, step in self.steps.items():
                if step["status"] == "running":
                    return key
            return None

    def confirm_step(self, key: Optional[str] = None) -> Optional[str]:
        """Confirm a step by hand (default: the running one); this is how the warm-up is skipped."""
        with self._lock:
            if key is None and self.state in self.steps and self.steps[self.state]["status"] == "running":
                key = self.state   # the step of the current state first (e.g. remove_probe, seating)
            key = key or self.current_step() or ("warmup" if self.state == "warmup" else None)
            if key is None:
                return None
            if key == "warmup":
                self._warmup_skipped = True
                if self._timer is not None:
                    self._timer.cancel()
                    self._timer = None
            if key not in self.steps:
                self.steps[key] = {"key": key, "title": key, "status": "todo", "detail": None, "params": {}}
            self.steps[key].update(status="ok", detail=TEXT_CONFIRMED, params={})
        self.broadcast_state()
        return key

    # ------------------------------------------------------------------ warm-up
    def start_warmup(self, broadcast: bool = True) -> None:
        with self._lock:
            self._warmup_start = self.clock()
            self._warmup_skipped = False
            self.steps["warmup"]["status"] = "running"
            duration = self.cfg.session.warmup_min * 60.0
            loop = self._loop
            if loop is not None and not loop.is_closed():
                def plan() -> None:
                    self._timer = loop.call_later(duration, self._warmup_finished)
                try:
                    current = asyncio.get_running_loop()
                except RuntimeError:
                    current = None
                if current is loop:
                    plan()
                else:
                    loop.call_soon_threadsafe(plan)
        if broadcast:
            self.broadcast_state()

    def _warmup_finished(self) -> None:
        self._timer = None
        if self.steps["warmup"]["status"] != "ok":
            self.set_step("warmup", "ok", TEXT_WARMUP_DETAIL)
            self.instruct(Instruction(text=TEXT_WARMUP_DONE, level="info", step="warmup"))

    def warmup_remaining_s(self) -> Optional[float]:
        with self._lock:
            if self._warmup_start is None:
                return None
            if self._warmup_skipped:
                return 0.0
            remaining = max(0.0, self.cfg.session.warmup_min * 60.0 - (self.clock() - self._warmup_start))
            if remaining == 0.0 and self.steps["warmup"]["status"] == "running":
                self.steps["warmup"]["status"] = "ok"
                self.steps["warmup"]["detail"] = TEXT_WARMUP_DETAIL
            return remaining

    def warmup_done(self) -> bool:
        if self.steps["warmup"]["status"] == "ok":
            return True
        r = self.warmup_remaining_s()
        return r is not None and r <= 0.0

    # ------------------------------------------------------------------ messages
    def instruct(self, instruction: Instruction | str, level: str = "info", step: Optional[str] = None,
                 **params: Any) -> None:
        """Broadcast an instruction (English text + params, translated at send time)."""
        ins = instruction if isinstance(instruction, Instruction) else \
            Instruction(text=str(instruction), level=level, step=step, params=params)
        with self._lock:
            self.instructions.append(ins)
        self.broadcast(self.translate_instruction(ins))

    def set_light(self, color: LightColor) -> None:
        """Light requested by the sequence; green becomes orange while no backdrop is on the TV."""
        if color not in LIGHT_COLORS:
            raise ValueError(f"Unknown light colour: {color}")
        with self._lock:
            self.requested_light = color
            shown = self._effective_light(color)
            changed = shown != self.light
            self.light = shown
            notify = color == "green" and shown != "green" and not self._cap_notified
            if notify:
                self._cap_notified = True
        self.broadcast({"type": "light", "color": shown})
        if notify:
            self.instruct(TEXT_CRIT_NO_BACKDROP, "action", "backdrop")
        if changed:
            self.broadcast_state()

    def _effective_light(self, color: LightColor) -> LightColor:
        return "orange" if color == "green" and not self.backdrop_on_tv else color

    def set_backdrop(self, shown: bool, scene_id: Optional[str] = None) -> None:
        """What the TV shows: the backdrop (`shown`) or something else (pattern, idle screen)."""
        with self._lock:
            changed = bool(shown) != self.backdrop_on_tv or (shown and scene_id != self.backdrop_scene)
            self.backdrop_on_tv = bool(shown)
            self.backdrop_scene = scene_id if shown else None
            if shown:
                self._cap_notified = False
            light = self._effective_light(self.requested_light)
            light_changed = light != self.light
            self.light = light
        if light_changed:
            self.broadcast({"type": "light", "color": light})
        if changed or light_changed:
            self.broadcast_state()

    def backdrop_criterion(self) -> Criterion:
        """Green-light criterion "backdrop": a backdrop is shown on the TV."""
        ok = self.backdrop_on_tv
        return Criterion(name=BACKDROP_CRITERION, ok=ok, value=(self.backdrop_scene or self.scene_id or "")
                         if ok else TEXT_NO_BACKDROP_VALUE, message="" if ok else TEXT_CRIT_NO_BACKDROP)

    def alert(self, code: str, text: str, params: Optional[dict[str, Any]] = None, blocking: bool = False) -> None:
        entry = {"code": code, "text": text, "params": dict(params or {})}
        with self._lock:
            self.alerts.append(entry)
            if blocking:
                if not self.active_alerts:
                    self._light_before_alerts = self.requested_light
                self.active_alerts[code] = entry
        self.broadcast({"type": "alert", "code": code, "text": self.t(text, **entry["params"])})
        if blocking and self.state != "alert":
            self.change_state("alert")

    def clear_alert(self, code: str, restore_light: bool = False) -> bool:
        """The cause of the blocking alert `code` is gone. When no blocking alert is left, back to the state before
        the alerts (and, with `restore_light`, to the light requested before the first one). True when the session
        left the "alert" state."""
        with self._lock:
            if self.active_alerts.pop(code, None) is None:
                return False
            if self.active_alerts:
                return False
            light = self._light_before_alerts
            self._light_before_alerts = None
            leave = self.state == "alert"
        if leave:
            self.leave_alert()
        if restore_light and light is not None:
            self.set_light(light)
        return leave

    def publish_measurements(self, measurements: dict[str, Any]) -> None:
        with self._lock:
            self.measurements.update(measurements)
        self.broadcast({"type": "measurements", "measurements": measurements})

    def ready_to_shoot(self) -> None:
        self.broadcast({"type": "ready_to_shoot"})

    def set_criteria(self, criteria: list[Any]) -> None:
        out = [c if isinstance(c, Criterion) else Criterion.model_validate(dict(c)) for c in criteria]
        with self._lock:
            self.criteria = out
        self.broadcast_state()

    def set_seam(self, mean_y_px: Optional[float], points_px: Optional[list[list[float]]]) -> None:
        with self._lock:
            self.seam_y_px = None if mean_y_px is None else float(mean_y_px)
            self.seam_points_px = None if points_px is None else [[float(a) for a in p] for p in points_px]
        self.broadcast_state()

    def select_scene(self, scene_id: Optional[str]) -> None:
        with self._lock:
            self.scene_id = scene_id
        self.broadcast_state()

    def set_recording(self, active: bool, duration_s: float = 0.0, file: Optional[str] = None) -> None:
        with self._lock:
            self.recording = {"active": bool(active), "duration_s": float(duration_s), "file": file}
        self.broadcast_state()

    def check(self, key: str, value: bool) -> None:
        with self._lock:
            self.checks[str(key)] = bool(value)
        self.broadcast_state()

    def checks_done(self) -> bool:
        with self._lock:
            return all(self.checks.get(c, False) for c in MANUAL_CHECKS)

    # ------------------------------------------------------------------ export
    def _criterion_json(self, c: Criterion) -> dict[str, Any]:
        value = self.t(c.value) if isinstance(c.value, str) else c.value
        threshold = self.t(c.threshold) if isinstance(c.threshold, str) else c.threshold
        return _drop_none({"name": c.name, "ok": bool(c.ok), "value": value, "threshold": threshold,
                           "message": self.t(c.message) if c.message else ""})

    def state_json(self) -> dict[str, Any]:
        """Dict matching `SessionState` (web/src/shared/protocol.ts), texts translated to the session locale."""
        remaining = self.warmup_remaining_s()
        with self._lock:
            steps = []
            for s in self.steps.values():
                d = {"key": s["key"], "title": self.t(s["title"]), "status": s["status"]}
                if s.get("detail"):
                    d["detail"] = self.t(s["detail"], **(s.get("params") or {}))
                steps.append(d)
            return {
                "state": self.state,
                "steps": steps,
                "light": self.light,
                "scene_id": self.scene_id,
                "seam_y_px": self.seam_y_px,
                "seam_points_px": self.seam_points_px,
                "warmup_remaining_s": remaining,
                "recording": dict(self.recording),
                "checks": dict(self.checks),
                "criteria": [self._criterion_json(c) for c in self.criteria] +
                            ([self._criterion_json(self.backdrop_criterion())]
                             if self.criteria and not any(c.name == BACKDROP_CRITERION for c in self.criteria)
                             else []),
                "mode": self.mode,
                "locale": self.locale,
            }
