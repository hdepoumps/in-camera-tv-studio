"""Pilot console commands (`/ws/pilot` and POST `/api/command`), ARCHITECTURE.md §7.

`Pilot` turns the commands (calibrate_lens, capture_lighting, lighting_test, calibrate, recalibrate, shoot, stop,
select_scene, confirm_step, check, set_locale, cancel) into `CalibrationSequence` actions. While a take records, every
long command is refused (the TV shows what is recorded). Long actions run as an asyncio task (one at a
time); their progress reaches the pilots through the `Session`. Command answers are translated into the session
locale.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Awaitable, Callable, Optional

from .session import Session, TransitionError

log = logging.getLogger(__name__)

COMMANDS = ("calibrate_lens", "capture_lighting", "lighting_test", "calibrate", "recalibrate", "shoot", "stop",
            "select_scene", "confirm_step", "check", "set_locale", "cancel")
CANCEL_GRACE_S = 5.0   # "cancel": time given to the action to end by itself before its task is cancelled
LONG_COMMANDS = ("calibrate_lens", "calibrate", "recalibrate", "select_scene", "capture_lighting", "lighting_test")

TEXT_UNKNOWN_COMMAND = "Unknown command: {name}"
TEXT_BUSY = "Action \"{name}\" is running: wait until it finishes."
TEXT_WARMUP_RUNNING = "TV warm-up in progress ({min} min left). Confirm the step to skip it."
TEXT_NOT_FROM_STATE = "Not possible from the state \"{state}\": {target}"
TEXT_MISSING_SCENE = "select_scene: the scene_id argument is missing"
TEXT_SCENE_SELECTED_LATER = "Scene \"{scene}\" selected: it will be shown after the calibration."
TEXT_SCENE_SELECTED = "Scene selected"
TEXT_REMEMBER_CHECKS = "Remember to check: {items} (checkboxes)."
TEXT_LIGHTING_HOWTO = ("Put the 360 camera lens at the position and height of your head, with the ring light and the "
                       "laptop screen on as during the take (the TV shows its grey screen or the last backdrop). "
                       "Trigger an exposure bracket (AEB), then add the photos with the \"Send the brackets\" button "
                       "below (or start the relay with --x5-folder: they are sent automatically).")
TEXT_WAITING_BRACKETS = "Waiting for the brackets"
TEXT_MISSING_MODULE = "Missing studio module: {error}"
TEXT_COMMAND_FAILED = "{name} failed: {error}"
TEXT_STARTED = "{name} started"
TEXT_STEP_CONFIRMED = "Step confirmed: {key}"
TEXT_NO_STEP = "No running step to confirm"
TEXT_CHECK_UPDATED = "Checkbox updated"
TEXT_RECORDING = "Recording: {file}"
TEXT_STOPPED = "Stopped: {file}"
TEXT_NOTHING_TO_STOP = "Nothing to stop"
TEXT_LOCALE_SET = "Language changed"
TEXT_UNKNOWN_LOCALE = "Unknown language: {locale}"
TEXT_NOT_HANDLED = "Command not handled: {name}"
TEXT_LIGHTING_WHILE_SHOOTING = "Stop the take before measuring the light: the TV must show the measuring images."
TEXT_COMMAND_WHILE_SHOOTING = ("Stop the take first: \"{name}\" would change what the TV shows during the "
                               "recording.")
TEXT_CANCELLED = "Action \"{name}\" cancelled."
TEXT_NOTHING_TO_CANCEL = "No action to cancel"


class Refusal(Exception):
    """A command refused with a presenter message (English text + params)."""

    def __init__(self, text: str, **params: Any):
        super().__init__(text)
        self.text = text
        self.params = params


class Pilot:
    """Runs the commands. `context` provides `cfg`, `mode`, `session`, `sequence` and `get_sequence()`."""

    def __init__(self, context: Any):
        self.ctx = context
        self.task: Optional[asyncio.Task] = None
        self.task_name: Optional[str] = None

    @property
    def session(self) -> Session:
        return self.ctx.session

    @property
    def busy(self) -> bool:
        return self.task is not None and not self.task.done()

    def _ok(self, text: str, **params: Any) -> dict[str, Any]:
        return {"ok": True, "message": self.session.t(text, **params)}

    def _refuse(self, text: str, **params: Any) -> dict[str, Any]:
        self.session.instruct(text, "alert", None, **params)
        return {"ok": False, "message": self.session.t(text, **params)}

    # ------------------------------------------------------------------ execution
    async def execute(self, name: str, args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Run a command; returns {"ok", "message"} without waiting for long actions to finish."""
        args = args or {}
        if name not in COMMANDS:
            return self._refuse(TEXT_UNKNOWN_COMMAND, name=name)
        try:
            if name == "set_locale":
                locale = str(args.get("locale", ""))
                try:
                    self.session.set_locale(locale)
                except ValueError:
                    return self._refuse(TEXT_UNKNOWN_LOCALE, locale=locale)
                return self._ok(TEXT_LOCALE_SET)
            if name == "check":
                self.session.check(str(args.get("key")), bool(args.get("value", True)))
                return self._ok(TEXT_CHECK_UPDATED)
            if name == "confirm_step":
                key = self.session.confirm_step(args.get("key"))
                if key is None:
                    return {"ok": False, "message": self.session.t(TEXT_NO_STEP)}
                seq = self._existing_sequence()
                if seq is not None:
                    seq.confirm(key)
                return self._ok(TEXT_STEP_CONFIRMED, key=key)
            if name == "stop":
                seq = self._existing_sequence()
                file = await seq.stop() if seq is not None else None
                return self._ok(TEXT_STOPPED, file=file) if file else self._ok(TEXT_NOTHING_TO_STOP)
            if name == "shoot":
                return await self._shoot()
            if name == "cancel":
                return await self._cancel()
            if name in LONG_COMMANDS and self._shooting():
                # what the TV shows is recorded: no pattern, no other backdrop, no released plates during a take
                raise Refusal(TEXT_COMMAND_WHILE_SHOOTING, name=name)
            if name in LONG_COMMANDS and self.busy:
                return self._refuse(TEXT_BUSY, name=self.task_name)
            if name == "calibrate":
                if not self._warmup_ok():
                    remaining = (self.session.warmup_remaining_s() or 0.0) / 60.0
                    return self._refuse(TEXT_WARMUP_RUNNING, min=f"{remaining:.0f}")
                self._check_transition("empty_calibration")
                return self._launch(name, self._calibrate_all)
            if name == "recalibrate":
                return self._launch(name, self._recalibrate)
            if name == "calibrate_lens":
                return self._launch(name, lambda: self._seq().calibrate_lens())
            if name == "select_scene":
                scene_id = args.get("scene_id")
                if not scene_id:
                    return self._refuse(TEXT_MISSING_SCENE)
                scene_id = str(scene_id)
                self.session.select_scene(scene_id)
                seq = self._seq()
                seq.scene_id = scene_id
                if seq.current_calibration() is None:
                    self.session.instruct(TEXT_SCENE_SELECTED_LATER, "info", "backdrop", scene=scene_id)
                    return self._ok(TEXT_SCENE_SELECTED)
                return self._launch(name, lambda: seq.prepare_backdrop(scene_id))
            if name == "capture_lighting":
                return await self._capture_lighting(args)
            if name == "lighting_test":
                return self._lighting_test(args)
        except Refusal as exc:
            return self._refuse(exc.text, **exc.params)
        except TransitionError as exc:
            return self._refuse(TEXT_COMMAND_FAILED, name=name, error=str(exc))
        except ImportError as exc:
            return self._refuse(TEXT_MISSING_MODULE, error=str(exc))
        except Exception as exc:
            if isinstance(getattr(exc, "text", None), str):   # CalibrationError, TVError, SourceError: translated
                return self._refuse(exc.text, **(getattr(exc, "params", None) or {}))
            log.exception("Command %s", name)
            return self._refuse(TEXT_COMMAND_FAILED, name=name, error=str(exc) or type(exc).__name__)
        return self._refuse(TEXT_NOT_HANDLED, name=name)

    def _check_transition(self, target: str) -> None:
        if not self.session.transition_allowed(target):
            raise Refusal(TEXT_NOT_FROM_STATE, state=self.session.state, target=target)

    def _warmup_ok(self) -> bool:
        if self.ctx.mode == "simulation":
            return True
        remaining = self.session.warmup_remaining_s()
        return remaining is None or remaining <= 0.0 or self.session.warmup_done()

    def _seq(self) -> Any:
        return self.ctx.get_sequence()

    def _existing_sequence(self) -> Any:
        return getattr(self.ctx, "sequence", None)

    def _launch(self, name: str, factory: Callable[[], Awaitable[Any]]) -> dict[str, Any]:
        self._seq()   # creates the sequence (and raises at once if a module is missing)

        async def run() -> None:
            try:
                await factory()
            except Exception as exc:   # already reported by the sequence; keep a trace
                log.warning("Action %s ended with an error: %s", name, exc)

        self.task_name = name
        self.task = asyncio.get_running_loop().create_task(run(), name=f"pilot-{name}")
        return self._ok(TEXT_STARTED, name=name)

    async def _cancel(self) -> dict[str, Any]:
        """Stop the running long action (a Blender render included: only our own process is stopped)."""
        if not self.busy:
            return self._ok(TEXT_NOTHING_TO_CANCEL)
        name = self.task_name
        task = self.task
        seq = self._existing_sequence()
        if seq is not None and callable(getattr(seq, "cancel", None)):
            seq.cancel()       # the waits return, a Blender render / post-processing stops (own processes)
        # let the action end by itself (its thread sees the flag), then cancel what still waits (asyncio waits)
        await asyncio.wait({task}, timeout=CANCEL_GRACE_S)
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if seq is not None and callable(getattr(seq, "cancel_done", None)):
            done = seq.cancel_done()   # waits until the render / post threads have really stopped
            if inspect.isawaitable(done):
                await done
        self.session.instruct(TEXT_CANCELLED, "info", None, name=name)
        return self._ok(TEXT_CANCELLED, name=name)

    async def wait(self) -> None:
        """Wait for the running long action (tests, server shutdown)."""
        if self.task is not None:
            await asyncio.gather(self.task, return_exceptions=True)

    # ------------------------------------------------------------------ chains
    async def _calibrate_all(self) -> None:
        """Empty-set calibration -> backdrop (if a scene is selected) -> probe removal, seating, recalibration."""
        seq = self._seq()
        calib = await seq.empty_calibration()
        if calib.pose is None:
            return
        if self.session.scene_id:
            await seq.prepare_backdrop(self.session.scene_id)
        await seq.seating_and_recalibration()

    async def _recalibrate(self) -> None:
        await self._seq().seating_and_recalibration()

    async def _shoot(self) -> dict[str, Any]:
        seq = self._seq()
        if not self.session.checks_done():
            missing = [c for c, v in self.session.checks.items() if not v]
            self.session.instruct(TEXT_REMEMBER_CHECKS, "info", "ready", items=", ".join(missing))
        self._check_transition("shooting")
        file = await seq.shoot()
        return self._ok(TEXT_RECORDING, file=file)

    def _shooting(self) -> bool:
        seq = self._existing_sequence()
        return bool(seq is not None and getattr(seq, "shooting", False))

    def _restore_state(self, previous: str) -> None:
        """Back to the state before a lighting action (e.g. "ready": shooting stays possible)."""
        if self.session.state == "lighting" and previous != "lighting" and self.session.transition_allowed(previous):
            self.session.change_state(previous)

    def _transport_requested(self, args: dict[str, Any]) -> bool:
        """capture_lighting measures the TV light transport with {"transport": true}, and by default in simulation
        (the virtual studio synthesises the head HDRI; there are no brackets to send)."""
        value = args.get("transport")
        if value is None:
            return self.ctx.mode == "simulation" and hasattr(self.ctx, "lighting_flow")
        return bool(value)

    async def _capture_lighting(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._shooting():
            raise Refusal(TEXT_LIGHTING_WHILE_SHOOTING)
        self._check_transition("lighting")
        if self._transport_requested(args):
            if self.busy:
                raise Refusal(TEXT_BUSY, name=self.task_name)
            previous = self.session.state
            self.session.change_state("lighting")
            seq = self._seq()
            flow = self.ctx.lighting_flow(args.get("folder"))

            async def run() -> None:
                try:
                    await seq.capture_tv_light(flow, self.session.scene_id, restart=bool(args.get("restart")))
                finally:
                    self._restore_state(previous)
            return self._launch("capture_lighting", run)
        self.session.change_state("lighting")
        paths, times = args.get("paths"), args.get("times")
        if paths and times:
            seq = self._seq()
            return self._launch("capture_lighting",
                                lambda: seq.process_brackets(list(paths), list(times), self.session.scene_id))
        self.session.instruct(TEXT_LIGHTING_HOWTO, "action", "lighting")
        return self._ok(TEXT_WAITING_BRACKETS)

    def _lighting_test(self, args: dict[str, Any]) -> dict[str, Any]:
        """Lighting-test protocol (ARCHITECTURE.md §13) on {"scenes": [...]} (default: the built-in test images
        and the selected scene); needs a measured TV light transport."""
        if self._shooting():
            raise Refusal(TEXT_LIGHTING_WHILE_SHOOTING)
        if self.busy:
            raise Refusal(TEXT_BUSY, name=self.task_name)
        self._check_transition("lighting")
        previous = self.session.state
        self.session.change_state("lighting")
        seq = self._seq()
        flow = self.ctx.lighting_flow(args.get("folder"))
        scenes = args.get("scenes")
        if isinstance(scenes, str):
            scenes = [x.strip() for x in scenes.split(",") if x.strip()]

        async def run() -> None:
            try:
                await seq.lighting_test(flow, list(scenes) if scenes else None)
            finally:
                self._restore_state(previous)
        return self._launch("lighting_test", run)

    # ------------------------------------------------------------------ WebSocket
    async def handle(self, websocket: Any) -> None:
        """Entry point of the `/ws/pilot` route."""
        from starlette.websockets import WebSocketDisconnect
        await websocket.accept()
        if self.session._loop is None:
            self.session.attach_loop()
        for msg in self.session.initial_messages():
            await websocket.send_json(msg)
        unsubscribe = self.session.subscribe(websocket.send_json)
        try:
            while True:
                msg = await websocket.receive_json()
                if isinstance(msg, dict) and msg.get("type") == "command":
                    await self.execute(str(msg.get("name")), msg.get("args") or {})
        except WebSocketDisconnect:
            pass
        finally:
            unsubscribe()
