"""Orchestrator FastAPI application: pages, HTTP API and WebSockets (ARCHITECTURE.md §7).

Nothing is imported from the other studio modules when the app is created: the source, the simulator and the
sequence are created on first need (a command, a `/ws/stream` connection...). A missing module gives a clear error
(HTTP 503 or an alert instruction) instead of preventing the server from starting.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.websockets import WebSocketDisconnect

from studio.config import project_path
from studio.contracts import Config, SetupAssumptions
from studio.i18n import LOCALES_DIR, tr

from .access import AccessGuard, new_token
from .distribution import Distributor
from .pilot import Pilot
from .sequence import CalibrationSequence, load_scene
from .session import Session
from .storage import Storage
from .tv import DualDisplay, SimulatedLoopDisplay, TVDisplay, TVLink, TVRenderEngine, encode_jpeg

log = logging.getLogger(__name__)

PAGES = ("tv", "pilot", "calculator", "gallery")
ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
LOCALE_RE = re.compile(r"^[a-z]{2}(-[A-Z]{2})?$")
FILENAME_RE = re.compile(r"[^A-Za-z0-9_.\-]+")
MJPEG_BOUNDARY = "frame"
BACKDROP_FILES = {"tv_loop.mp4": "video/mp4", "tv_frame0.png": "image/png"}   # served from animation.backdrops_folder
DEFAULT_JPEG_QUALITY = 90   # used when capture.relay has no jpeg_quality
# /ws/stream close code: the server does not take relay frames (capture.source is not "relay"). The relay stops
# instead of reconnecting (relay/sender.py FATAL_CLOSE_CODES).
STREAM_REFUSED_CODE = 4003

# Presenter-facing texts (English keys; French in locales/fr/orchestrator.json).
TEXT_SIMULATION_SOURCE = ("capture.source is \"simulation\" but the server runs in real mode: set capture.source to "
                          "\"relay\" (camera through the laptop) in config/local.yaml, or start with --simulation.")
TEXT_STREAM_NOT_RELAY = ("The laptop relay is connected but capture.source is \"{source}\": its frames are ignored. "
                         "Set capture.source to \"relay\" in config/local.yaml.")
TEXT_CAMERA_RESOLUTION = ("The camera delivers {w}x{h} (after a rotation of {rot} degrees) instead of {ew}x{eh}: set "
                          "the camera to {ew}x{eh} portrait, or set hardware.camera.stream_rotation_deg (90 when it "
                          "delivers landscape).")
TEXT_CAMERA_FPS = ("The camera delivers {fps} frames per second instead of {expected}: set the camera to {expected} "
                   "fps (the video would play at the wrong speed).")
TEXT_TV_REPLACED = "Another TV page took over the TV link."
TEXT_TV_REFUSED = ("A second TV page tried to connect and was refused: close it, or press T on it to take over the "
                   "TV link.")
TEXT_TV_RECONNECTED = "The TV page reconnected: the last image is shown again."
TEXT_RELAY_DISCONNECTED = "The laptop relay disconnected: check the relay window on the laptop and the network."
TEXT_RELAY_BACK = "The laptop relay is connected again."
TEXT_TV_NOT_FULL_SCREEN = ("The TV page came back but is not shown full screen at the panel size: {reason} Press F on "
                           "the TV page (or start it in kiosk mode), the backdrop is checked again.")
TEXT_TV_BACK = "The TV page is back, full screen: the backdrop is shown again."
TEXT_BRACKETS_ASSIGNED = "Brackets received for the lighting capture '{name}'."


class SourceError(RuntimeError):
    """The frame source cannot be used. `text` / `params`: English presenter message (translated on display)."""

    def __init__(self, text: str, **params: Any):
        self.text = text
        self.params = params
        super().__init__(tr(text, "en", **params))


def check_real_source(cfg: Config) -> None:
    """Real mode never reads the virtual studio: `capture.source: simulation` is refused."""
    if cfg.capture.source == "simulation":
        raise SourceError(TEXT_SIMULATION_SOURCE)


def expected_after_rotation(resolution: Any, rotation_deg: int) -> Optional[tuple[int, int]]:
    """(width, height) of a delivered resolution once the main PC applied its clockwise rotation."""
    try:
        w, h = int(resolution[0]), int(resolution[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (h, w) if int(rotation_deg) % 180 == 90 else (w, h)


def _module(name: str) -> Any:
    return importlib.import_module(name)


# ---------------------------------------------------------------------------
# Camera return (MJPEG)
# ---------------------------------------------------------------------------

class PreviewBuffer:
    """Latest composited image (while shooting) for `/stream/preview.mjpg`; `publish(image_rgb)`."""

    def __init__(self) -> None:
        self._image: Optional[np.ndarray] = None
        self._version = 0
        self._lock = threading.Lock()

    def publish(self, image: np.ndarray) -> None:
        with self._lock:
            self._image = image
            self._version += 1

    def latest(self) -> tuple[int, Optional[np.ndarray]]:
        with self._lock:
            return self._version, self._image


# ---------------------------------------------------------------------------
# Render engines
# ---------------------------------------------------------------------------

class PlanarFallbackEngine:
    """Reference `RenderEngine` when `studio.render.engines.PlanarEngine` is missing:
    wraps `studio.render.planar.render_planar_scene(scene, camera, pose, view, cfg)`."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    async def render(self, scene_id: str, view: Literal["tv", "camera"], camera: Any, pose: Any,
                     margin_px: int = 0):
        planar = _module("studio.render.planar")
        scene = load_scene(self.cfg, scene_id)
        return await asyncio.to_thread(lambda: planar.render_planar_scene(scene, camera, pose, view, self.cfg,
                                                                          margin_px=margin_px))


def planar_engine(cfg: Config) -> Any:
    try:
        return _module("studio.render.engines").PlanarEngine(cfg)
    except (ImportError, AttributeError):
        return PlanarFallbackEngine(cfg)


# ---------------------------------------------------------------------------
# Simulation adapter (the only place that assumes VirtualStudio attribute names)
# ---------------------------------------------------------------------------

def simulation_stage(studio: Any, stage: str) -> None:
    """Apply what the presenter is asked to do to the virtual studio."""
    if stage == "empty_calibration":
        if hasattr(studio, "presenter_present"):
            studio.presenter_present = False
        if hasattr(studio, "probe_present"):
            studio.probe_present = True
    elif stage == "remove_probe" and hasattr(studio, "probe_present"):
        studio.probe_present = False
    elif stage == "seating" and hasattr(studio, "presenter_present"):
        studio.presenter_present = True


# ---------------------------------------------------------------------------
# Application context
# ---------------------------------------------------------------------------

class Context:
    """All the server state: session, TV link, source/distributor, sequence (created on first need)."""

    def __init__(self, cfg: Config, mode: Literal["real", "simulation"]):
        self.cfg = cfg
        self.mode = mode
        self.session = Session(cfg, mode)
        self.tv_link = TVLink(cfg)
        self.storage = Storage(cfg)
        self.preview = PreviewBuffer()
        self.pilot = Pilot(self)
        self.source: Any = None
        self.distributor: Optional[Distributor] = None
        self.virtual_studio: Any = None
        self.sim_display: Any = None
        self.sequence: Optional[CalibrationSequence] = None
        self.relay: dict[str, Any] = {"connected": False}
        self._lock = threading.Lock()
        self.tv_link.on_state = self._tv_state
        self.tv_link.on_loop = self._tv_loop
        self.tv_link.on_restored = self._tv_restored
        self.tv_link.on_ready = self._tv_ready
        self._tv_lost = False   # the TV page disconnected after showing something (reconnection notice)
        self._tv_ready_ok = True   # last tv.ready passed the size / scale check

    def _tv_restored(self, msg: dict[str, Any]) -> None:
        """The reconnected TV page got the last display again: the backdrop is back on the TV (green light, unless
        the page failed its size check: then the `tv_not_ready` alert stays until it passes)."""
        seq = self.sequence
        if self.mode == "simulation" or seq is None or not getattr(seq, "backdrop_shown", False):
            return
        if msg.get("type") == "tv.play_loop" or (msg.get("type") == "tv.show_image" and msg.get("id") == -1):
            self.session.set_backdrop(True, seq.scene_id)
            if self._tv_ready_ok:
                self.session.clear_alert("tv_disconnected", restore_light=True)

    def _tv_ready(self, error: Any) -> None:
        """Every `tv.ready` of the TV page (load, reconnection, resize, full screen): the same check as before a
        pattern (`TVLink.check_ready`). A failure while something is shown is a blocking alert (a reloaded page
        is no longer full screen: the backdrop is shifted and the camera films it); a pass clears it."""
        if self.mode == "simulation":
            return
        self._tv_ready_ok = error is None
        if error is not None:
            if self._tv_lost or self.busy() or getattr(self.sequence, "backdrop_shown", False):
                reason = tr(getattr(error, "text", str(error)), "en", **(getattr(error, "params", None) or {}))
                self.session.alert("tv_not_ready", TEXT_TV_NOT_FULL_SCREEN, {"reason": reason},
                                   blocking=self.busy())
                if self.busy():
                    self.session.set_light("red")
            return
        was_lost = self._tv_lost
        self._tv_lost = False
        cleared = "tv_not_ready" in self.session.active_alerts
        self.session.clear_alert("tv_not_ready", restore_light=True)
        seq = self.sequence
        if not (seq is not None and getattr(seq, "backdrop_shown", False)):
            self.session.clear_alert("tv_disconnected", restore_light=True)   # nothing to restore: the link is back
        if was_lost or cleared:
            self.session.instruct(TEXT_TV_BACK if cleared else TEXT_TV_RECONNECTED, "info")

    def _tv_loop(self, event: str) -> None:
        """The TV page started the backdrop loop again (page reloaded): the plate selector starts over."""
        seq = self.sequence
        selector = getattr(seq, "selector", None) if seq is not None else None
        if event == "restarted" and selector is not None:
            selector.reset()

    # -- TV link state (pilot status, alerts) -------------------------------
    def busy(self) -> bool:
        """A calibration, a backdrop preparation or a take is running (the TV must stay connected)."""
        seq = self.sequence
        return bool(self.pilot.busy or (seq is not None and seq.shooting))

    def _tv_state(self, state: str, info: dict[str, Any]) -> None:
        self.session.publish_measurements({"tv": {"state": state, **info}})
        if self.mode == "simulation":
            return
        if state == "disconnected":
            self._tv_lost = self.tv_link.requested_id is not None
            self.session.set_backdrop(False)   # nothing on the TV: no green light until the page is back
            if self.busy():
                from .tv import TEXT_TV_DISCONNECTED
                self.session.alert("tv_disconnected", TEXT_TV_DISCONNECTED, blocking=True)
                self.session.set_light("red")
        elif state == "replaced":
            self.session.alert("tv_replaced", TEXT_TV_REPLACED, blocking=self.busy())
        elif state == "refused":
            self.session.alert("tv_refused", TEXT_TV_REFUSED)

    # -- relay (laptop) -----------------------------------------------------
    def relay_hello(self, msg: dict[str, Any]) -> None:
        """`relay.hello`: store it, show it on the pilot page, check the resolution and the measured frame rate."""
        was = self.relay.get("connected")
        self.relay = {"connected": True, **{k: msg.get(k) for k in ("camera", "resolution", "fps", "measured_fps")}}
        self.session.publish_measurements({"relay": self.relay})
        if not was and self.session.clear_alert("relay_disconnected", restore_light=True):
            self.session.instruct(TEXT_RELAY_BACK, "info")
        cam = self.cfg.hardware.camera
        rotation = int(self.cfg.capture.relay.get("rotation_deg", cam.stream_rotation_deg))
        got = expected_after_rotation(msg.get("resolution"), rotation)
        ew, eh = (int(v) for v in cam.resolution_px)
        if got is not None and got != (ew, eh):
            self.session.alert("camera_resolution", TEXT_CAMERA_RESOLUTION,
                               {"w": got[0], "h": got[1], "rot": rotation, "ew": ew, "eh": eh}, blocking=True)
        elif got is not None:
            self.session.clear_alert("camera_resolution", restore_light=True)
        fps = msg.get("measured_fps")
        if isinstance(fps, (int, float)) and fps > 0 and abs(fps / cam.fps - 1.0) > self.cfg.capture.fps_tolerance:
            self.session.alert("camera_fps", TEXT_CAMERA_FPS, {"fps": f"{fps:.2f}", "expected": f"{cam.fps:g}"},
                               blocking=True)
        elif isinstance(fps, (int, float)) and fps > 0:
            self.session.clear_alert("camera_fps", restore_light=True)

    def relay_disconnected(self) -> None:
        self.relay = {**self.relay, "connected": False}
        self.session.publish_measurements({"relay": self.relay})
        if self.mode == "real" and self.busy():
            self.session.alert("relay_disconnected", TEXT_RELAY_DISCONNECTED, blocking=True)

    # -- source -------------------------------------------------------------
    def get_distributor(self) -> Distributor:
        """Create the source (real or simulated) and start the distributor on first call."""
        with self._lock:
            if self.distributor is None:
                if self.mode == "simulation":
                    sim = _module("studio.simulation")
                    self.virtual_studio = sim.VirtualStudio(self.cfg)
                    self.source = sim.SimulatedSource(self.virtual_studio)
                    # plays animated loops in the simulator; its clock is the server clock in simulation
                    if callable(getattr(self.virtual_studio, "play_loop", None)):
                        self.sim_display = SimulatedLoopDisplay(self.virtual_studio, self.cfg)
                    else:
                        self.sim_display = sim.SimulatedDisplay(self.virtual_studio)
                    distributor = Distributor(self.source, self.cfg, step_mode=True)   # no real clock
                else:
                    check_real_source(self.cfg)
                    self.source = _module("studio.capture").create_source(self.cfg)
                    distributor = Distributor(self.source, self.cfg)
                distributor.start()
                self.distributor = distributor
            return self.distributor

    def display(self) -> Any:
        if self.mode == "simulation":
            self.get_distributor()
            return DualDisplay(self.sim_display, self.tv_link, self.cfg)
        return TVDisplay(self.tv_link, self.cfg)

    def render_engine(self) -> Any:
        """Chosen at each render: the TV page when it is connected, else the planar reference engine."""
        if self.tv_link.connected:
            return TVRenderEngine(self.tv_link, self.cfg)
        return planar_engine(self.cfg)

    def lighting_flow(self, folder: Optional[str] = None) -> Any:
        """`studio.lighting.session_flow.LightingFlow` on the session display. HDR provider: in simulation the
        virtual studio's head HDRI; in real mode a `FolderHDRProvider` waiting for each new bracket burst in
        `folder` (default `<session.lighting_folder>/incoming`, where the probe photos are copied or exported)."""
        flow = getattr(self, "_lighting_flow", None)
        if flow is not None and (folder is None or str(folder) == getattr(self, "_lighting_folder", None)):
            return flow
        validation = _module("studio.lighting.validation")
        if self.mode == "simulation":
            self.get_distributor()
            provider = validation.simulator_head_provider(self.virtual_studio)
        else:
            target = Path(folder) if folder else project_path(self.cfg, self.cfg.session.lighting_folder) / "incoming"
            target.mkdir(parents=True, exist_ok=True)
            provider = validation.FolderHDRProvider(self.cfg, target, notify=self.session)
            self._lighting_folder = str(folder) if folder else None
        flow = _module("studio.lighting.session_flow").LightingFlow(self.cfg, self.display(), provider,
                                                                    notify=self.session, mode=self.mode)
        self._lighting_flow = flow
        return flow

    def waiting_bracket_provider(self) -> Any:
        """The `FolderHDRProvider` of the lighting flow while it waits for a burst (else None)."""
        flow = getattr(self, "_lighting_flow", None)
        provider = getattr(flow, "hdr_provider", None) if flow is not None else None
        if provider is not None and getattr(provider, "waiting_for", None) and hasattr(provider, "folder"):
            return provider
        return None

    def get_sequence(self) -> CalibrationSequence:
        if self.sequence is None:
            distributor = self.get_distributor()
            on_stage = None
            if self.mode == "simulation":
                studio = self.virtual_studio
                on_stage = lambda stage: simulation_stage(studio, stage)   # noqa: E731
            self.sequence = CalibrationSequence(self.cfg, distributor, self.display(), self.render_engine,
                                                self.storage, self.session, mode=self.mode, preview=self.preview,
                                                on_stage=on_stage)
            if self.session.scene_id:
                self.sequence.scene_id = self.session.scene_id
        return self.sequence

    def close(self) -> None:
        if self.sequence is not None:
            self.sequence.abort()
            if self.sequence.shooting:
                self.sequence.stop_now()
        if self.distributor is not None:
            try:
                self.distributor.stop()
            except Exception:
                log.exception("Stopping the distributor")


# ---------------------------------------------------------------------------
# Route helpers
# ---------------------------------------------------------------------------

def dist_folder(cfg: Config) -> Path:
    return project_path(cfg, "web") / "dist"


TEXT_PAGE_TITLE = "Studio: {page} page"
TEXT_PAGE_NOT_BUILT = "Page \"{page}\" not built"
TEXT_PAGE_EXPLAIN = "The web pages are not compiled yet. In a terminal, at the project root:"
TEXT_PAGE_RELOAD = "then reload this page. (Development: {dev} and open port 5173.)"


def missing_page_html(page: str, locale: str = "en") -> str:
    import html
    t = lambda text, **kw: html.escape(tr(text, locale, **kw))   # noqa: E731
    return f"""<!doctype html><html lang="{html.escape(locale)}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{t(TEXT_PAGE_TITLE, page=page)}</title>
<style>body{{font-family:system-ui,sans-serif;background:#e9e4da;color:#2b2b2b;max-width:40rem;margin:3rem auto;
padding:0 1rem;line-height:1.5}}code{{background:#fff;padding:.1rem .3rem;border-radius:.2rem}}</style></head>
<body><h1>{t(TEXT_PAGE_NOT_BUILT, page=page)}</h1>
<p>{t(TEXT_PAGE_EXPLAIN)}</p>
<pre><code>cd web; npm run build</code></pre>
<p>{t(TEXT_PAGE_RELOAD, dev="cd web; npm run dev")}</p>
</body></html>"""


def list_scenes(cfg: Config) -> list[dict[str, Any]]:
    folder = project_path(cfg, cfg.scenes.folder)
    out: list[dict[str, Any]] = []
    if not folder.exists():
        return out
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        f = sub / "scene.json"
        if not f.exists() or not ID_RE.match(sub.name):
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Unreadable scene %s: %s", f, exc)
            continue
        out.append({"id": d.get("id", sub.name), "name": d.get("name", sub.name), "brand": d.get("brand", "neutral"),
                    "description": d.get("description", ""), "translations": d.get("translations", {})})
    return out


def merged_catalog(locale: str) -> dict[str, str]:
    """locales/<locale>.json + locales/<locale>/*.json (same merge rule as studio.i18n)."""
    if locale == "en":
        return {}
    files = [LOCALES_DIR / f"{locale}.json", *sorted((LOCALES_DIR / locale).glob("*.json"))]
    if not any(p.exists() for p in files):
        raise FileNotFoundError(locale)
    merged: dict[str, str] = {}
    for p in files:
        if p.exists():
            merged.update(json.loads(p.read_text(encoding="utf-8")))
    return merged


def parse_times(values: list[Any]) -> list[float]:
    """Exposure times sent as JSON ("[0.01, 0.04]"), as a comma-separated list or one field per value."""
    out: list[float] = []
    for v in values:
        v = str(v).strip()
        if v.startswith("["):
            out += [float(x) for x in json.loads(v)]
        else:
            out += [float(x) for x in v.replace(";", ",").split(",") if x.strip()]
    return out


def _safe_file(base: Path, rel: str) -> Path:
    base = base.resolve()
    f = (base / rel).resolve()
    if not f.is_relative_to(base) or not f.is_file():
        raise HTTPException(404, "File not found")
    return f


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def create_app(cfg: Config, mode: Literal["real", "simulation"] = "real", *,
               access_token: Optional[str] = None) -> FastAPI:
    """The server. `access_token`: the access key of every API route / WebSocket (`studio.orchestrator.access`;
    default a new random key, `app.state.access_token`); none when `network.require_token` is false."""
    if mode not in ("real", "simulation"):
        raise ValueError(f"Unknown mode: {mode}")
    ctx = Context(cfg, mode)
    token = (access_token or new_token()) if cfg.network.require_token else None

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx.session.attach_loop()
        if mode == "real":
            ctx.session.change_state("warmup")
        else:
            ctx.session.set_step("warmup", "ok", "simulation")
        yield
        if ctx.sequence is not None:
            ctx.sequence.abort()   # first: a Blender render or post-processing in a thread stops at once
        if ctx.pilot.busy:
            ctx.pilot.task.cancel()
        ctx.close()

    app = FastAPI(title="Virtual studio orchestrator", lifespan=lifespan)
    app.state.context = ctx
    app.state.access_token = token
    app.add_middleware(AccessGuard, token=token, cfg=cfg, pages=PAGES, locale=lambda: ctx.session.locale)
    dist = dist_folder(cfg)

    # -------------------------------------------------------------- pages
    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse("/pilot")

    def serve_page(page: str):
        async def route():
            f = dist / f"{page}.html"
            if f.exists():
                return FileResponse(f, media_type="text/html")
            return HTMLResponse(missing_page_html(page, ctx.session.locale))
        route.__name__ = f"page_{page}"
        return route

    for page in PAGES:
        app.add_api_route(f"/{page}", serve_page(page), methods=["GET"], include_in_schema=False)

    @app.get("/scene-files/{path:path}", include_in_schema=False)
    async def scene_files(path: str):
        return FileResponse(_safe_file(project_path(cfg, cfg.scenes.folder), path))

    # -------------------------------------------------------------- API
    @app.get("/api/state")
    async def state():
        return ctx.session.state_json()

    @app.get("/api/config")
    async def config():
        return cfg.model_dump(mode="json")

    @app.get("/api/scenes")
    async def scenes():
        return list_scenes(cfg)

    @app.get("/api/scenes/{scene_id}")
    async def scene(scene_id: str):
        if not ID_RE.match(scene_id):
            raise HTTPException(400, "Invalid scene id")
        f = project_path(cfg, cfg.scenes.folder) / scene_id / "scene.json"
        if not f.exists():
            raise HTTPException(404, f"Unknown scene: {scene_id}")
        return JSONResponse(json.loads(f.read_text(encoding="utf-8")))

    @app.post("/api/calculator")
    async def calculator(assumptions: SetupAssumptions, locale: Optional[str] = None):
        """SetupResult; `instructions` translated into `locale` (query parameter, default: the session locale)."""
        try:
            calc = _module("studio.geometry.calculator")
        except ImportError as exc:
            raise HTTPException(503, f"Calculator unavailable: {exc}")
        return calc.compute(assumptions, cfg, locale=locale or ctx.session.locale).model_dump(mode="json")

    @app.post("/api/command")
    async def command(request: Request):
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != "application/json":   # no cross-site "simple" request (text/plain form posts)
            raise HTTPException(415, 'Expected Content-Type: application/json')
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            body = None
        if not isinstance(body, dict) or "name" not in body:
            raise HTTPException(400, 'Expected body: {"name": ..., "args": {...}}')
        return await ctx.pilot.execute(str(body["name"]), body.get("args") or {})

    def png_response(png: Optional[bytes], what: str) -> Response:
        if png is None:
            raise HTTPException(404, f"{what} not published")
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/patterns/{filename}")
    async def pattern_png(filename: str):
        m = re.fullmatch(r"(-?\d+)\.png", filename)
        if not m:
            raise HTTPException(404, "Pattern not found")
        return png_response(ctx.tv_link.png(int(m.group(1))), f"Pattern {m.group(1)}")

    @app.get("/api/tv/current.png")
    async def tv_current():
        return png_response(ctx.tv_link.png(-1), "Backdrop")

    @app.get("/api/backdrops/{scene_id}/{stamp}/{name}")
    async def backdrop_file(scene_id: str, stamp: str, name: str):
        """Prepared backdrop files (ARCHITECTURE.md §12): the TV loop video (HTTP range requests, for <video>) and
        the TV image of frame 0."""
        if not ID_RE.fullmatch(scene_id) or not ID_RE.fullmatch(stamp) or name not in BACKDROP_FILES:
            raise HTTPException(404, "Not found")
        base = project_path(cfg, cfg.animation.backdrops_folder)
        f = _safe_file(base, f"{scene_id}/{stamp}/{name}")
        return FileResponse(f, media_type=BACKDROP_FILES[name], headers={"Cache-Control": "no-cache"})

    @app.post("/api/render/{job_id}")
    async def render_result(job_id: str, request: Request):
        if job_id not in ctx.tv_link.pending_jobs():
            raise HTTPException(404, f"Unknown or expired render: {job_id}")
        form = await request.form()

        async def field(name: str) -> bytes:
            v = form.get(name)
            if v is None:
                raise HTTPException(400, f'Missing field "{name}"')
            if isinstance(v, str):
                return v.encode("latin-1")
            return await v.read()

        try:
            ctx.tv_link.receive_render(job_id, await field("color"), await field("depth"))
        except KeyError:
            raise HTTPException(404, f"Unknown or expired render: {job_id}")
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"ok": True}

    @app.post("/api/lighting/brackets")
    async def brackets(request: Request):
        """Brackets of the 360 camera: one `files` part per photo and a `times` field; without `times` (upload
        button of the pilot page), the exposure times are read from the photos' EXIF (latest complete burst)."""
        cap = int(float(cfg.network.max_upload_mb) * 1024 * 1024)
        try:
            length = int(request.headers.get("content-length", ""))
        except ValueError:
            raise HTTPException(411, "Content-Length required")
        if length > cap:
            raise HTTPException(413, f"Upload larger than network.max_upload_mb ({cfg.network.max_upload_mb:g} MB)")
        form = await request.form()
        files = [v for _k, v in form.multi_items() if not isinstance(v, str)]
        times = parse_times([v for k, v in form.multi_items() if k == "times" and isinstance(v, str)])
        purpose = str(form.get("purpose") or "auto")
        if len(files) < 2 or (times and len(files) != len(times)):
            raise HTTPException(400, f"{len(files)} file(s) for {len(times)} exposure time(s): at least two "
                                     'brackets are needed, each with its time ("times" field or EXIF).')
        waiting = ctx.waiting_bracket_provider() if purpose != "ring_light" else None
        if waiting is not None:
            # a TV light measurement waits for this burst: hand the photos to its folder (they carry their EXIF
            # exposure and capture times), not to the ring-light analysis
            name = waiting.waiting_for
            stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
            waiting.folder.mkdir(parents=True, exist_ok=True)
            written = []
            for i, f in enumerate(files):
                base = FILENAME_RE.sub("_", Path(f.filename or f"bracket_{i}.jpg").name) or f"bracket_{i}.jpg"
                final = waiting.folder / f"upload_{stamp}_{i:02d}_{base}"
                part = final.with_name(final.name + ".part")   # not a bracket extension: never seen half-written
                part.write_bytes(await f.read())
                os.replace(part, final)
                written.append(final)
            ctx.session.instruct(TEXT_BRACKETS_ASSIGNED, "info", "lighting", name=name)
            return {"assigned_to": name, "folder": str(waiting.folder), "files": [str(p) for p in written]}
        folder = project_path(cfg, cfg.session.lighting_folder) / f"brackets_{datetime.now():%Y%m%d-%H%M%S}"
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, f in enumerate(files):
            name = FILENAME_RE.sub("_", Path(f.filename or f"bracket_{i}.jpg").name) or f"bracket_{i}.jpg"
            path = folder / f"{i:02d}_{name}"
            path.write_bytes(await f.read())
            paths.append(path)
        if not times:
            try:
                bursts = _module("studio.lighting.insta360").group_bursts(paths, cfg)
            except Exception as exc:
                raise HTTPException(400, f"Exposure times unreadable in the photos: {exc}")
            if not bursts:
                raise HTTPException(400, "No complete burst with readable exposure times (EXIF) in the photos.")
            paths, times = [Path(p) for p in bursts[-1][0]], [float(t) for t in bursts[-1][1]]
        try:
            seq = ctx.get_sequence()
            analysis, advice = await seq.process_brackets(paths, times, ctx.session.scene_id)
        except ImportError as exc:
            raise HTTPException(503, f"Missing module: {exc}")
        except Exception as exc:
            raise HTTPException(500, f"Lighting analysis failed: {exc}")
        return {"assigned_to": None, "analysis": analysis.model_dump(mode="json"),
                "instruction": None if advice is None else {
                    **advice.model_dump(mode="json"),
                    "translated": ctx.session.t(advice.text, **advice.params)},
                "files": [str(p) for p in paths]}

    @app.get("/api/i18n/{locale}")
    async def i18n(locale: str):
        if not LOCALE_RE.fullmatch(locale):
            raise HTTPException(400, "Invalid locale")
        try:
            return merged_catalog(locale)
        except FileNotFoundError:
            raise HTTPException(404, f"No catalog for {locale}")

    @app.get("/stream/preview.mjpg")
    async def preview(n: Optional[int] = None):
        """Composited image while shooting, raw camera frames otherwise. `n`: stop after n images (tests)."""
        quality = int(cfg.capture.relay.get("jpeg_quality", DEFAULT_JPEG_QUALITY))
        period = 1.0 / cfg.hardware.camera.fps

        async def generate():
            last_version, sent = None, 0
            while n is None or sent < n:
                version, image = ctx.preview.latest()
                shooting = ctx.sequence is not None and ctx.sequence.shooting
                if not shooting and ctx.distributor is not None:
                    d = ctx.distributor
                    if d.step_mode:
                        await asyncio.to_thread(d.capture)   # simulated clock: advance one frame
                    frame = d.latest_frame()
                    if frame is not None:   # before shooting: raw camera stream
                        version, image = ("raw", frame.index), frame.image
                if image is None or version == last_version:
                    await asyncio.sleep(period)
                    continue
                last_version = version
                jpeg = await asyncio.to_thread(encode_jpeg, image, quality)
                yield (f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                       .encode() + jpeg + b"\r\n")
                sent += 1
                await asyncio.sleep(period)

        return StreamingResponse(generate(), media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")

    # -------------------------------------------------------------- WebSockets
    @app.websocket("/ws/tv")
    async def ws_tv(websocket: WebSocket):
        await ctx.tv_link.handle(websocket)

    @app.websocket("/ws/pilot")
    async def ws_pilot(websocket: WebSocket):
        await ctx.pilot.handle(websocket)

    @app.websocket("/ws/relay")
    async def ws_relay(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_json()
                kind = msg.get("type") if isinstance(msg, dict) else None
                if kind == "relay.hello":
                    ctx.relay_hello(msg)
                elif kind == "relay.analysis":
                    ctx.session.publish_measurements({"relay_analysis": {
                        "index": msg.get("index"), "t": msg.get("t"), "results": msg.get("results", {})}})
        except WebSocketDisconnect:
            pass
        finally:
            ctx.relay_disconnected()

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket):
        await websocket.accept()
        try:
            ctx.get_distributor()
        except Exception as exc:
            reason = f"Source unavailable: {exc}"[:120]
            log.error("/ws/stream refused: %s", reason)
            await websocket.close(code=STREAM_REFUSED_CODE, reason=reason)
            return
        receive = getattr(ctx.source, "receive", None)
        if receive is None:
            source = "simulation" if mode == "simulation" else cfg.capture.source
            log.error("/ws/stream refused: capture.source is %r, not \"relay\"", source)
            if mode == "real":
                ctx.session.alert("stream_not_relay", TEXT_STREAM_NOT_RELAY, {"source": source})
            await websocket.close(code=STREAM_REFUSED_CODE,
                                  reason=f'capture.source is "{source}", not "relay": frames refused'[:120])
            return
        try:
            while True:
                receive(await websocket.receive_bytes())
        except WebSocketDisconnect:
            pass

    # -------------------------------------------------------------- built web files (Vite output), last
    @app.get("/{path:path}", include_in_schema=False)
    async def dist_files(path: str):
        if not dist.exists():
            raise HTTPException(404, "Not found")
        return FileResponse(_safe_file(dist, path))

    return app
