"""Link with the TV page (`/ws/tv`, web/src/shared/protocol.ts): pattern and backdrop display, render service.

- `TVLink` holds the WebSocket of the TV page, publishes the PNGs served at `/api/patterns/{id}.png`
  (or `/api/tv/current.png` for id −1 = backdrop), waits for the `tv.shown {id}` acknowledgements and relays the
  renders (`render.request` → POST `/api/render/{job_id}`) to `studio.render.engines.BrowserEngine`
  (or to its own job registry when that module is not available).
- `TVDisplay` implements the `Display` protocol; `TVRenderEngine` implements `RenderEngine`;
  `DualDisplay` (simulation) shows in the simulator AND on the TV page when it is connected.
- Animated backdrops (ARCHITECTURE.md §12): `play_loop` sends `tv.play_loop {id, url, frames, fps}` (a new negative
  id per start, so that late reports of a previous loop are ignored) and waits for `tv.shown {id}` or the first
  `tv.loop_frame {id}`; `tv.loop_frame` reports feed `loop_clock` (`studio.orchestrator.sync.LoopClock`) and
  `tv.ping` is answered at once with `tv.pong {page_time_ms, server_time}` while feeding `clock`
  (`studio.orchestrator.sync.ClockModel`, reset for every new TV page: its clock restarts). A reloaded page gets the
  loop again (new id, loop clock restarted).
"""
from __future__ import annotations

import asyncio
import io
import logging
import time
import uuid
from typing import Any, Callable, Literal, Optional

import numpy as np

from studio.contracts import CameraModel, Config, TVPose

from .sync import ClockModel, LoopClock

log = logging.getLogger(__name__)

BACKDROP_ID = -1
LOOP_ID_START = -1000       # ids of tv.play_loop: -1001, -1002... (patterns use 0..249, the still backdrop -1)
LOOP_START_TIMEOUT_S = 15.0  # a 4K loop must be loaded by the page before it plays; no config key (contract gaps)
SIM_LOOP_MAX_FRAMES = 50     # simulation: longer loops are filmed as a still frame 0 (25 MB per decoded 4K frame)
RENDER_TIMEOUT_S = 120.0    # 4K render in the browser; no config key (see contract gaps)
PNG_COMPRESS_LEVEL = 1      # 4K PNG: light compression keeps encoding short


# Presenter-facing texts (English keys; French in locales/fr/orchestrator.json).
TEXT_TV_NOT_CONNECTED = "The TV is not connected: open {url} full screen on the TV (key F)."
TEXT_TV_NO_ACK = ("The TV did not show image {id} within {s} s: is the /tv page open, full screen and in front of "
                  "the other windows?")
TEXT_TV_DISCONNECTED = "The TV page disconnected: check the /tv page on the TV (it reconnects by itself)."
TEXT_TV_NOT_READY = "The TV page has not reported its size yet: reload the /tv page on the TV."
TEXT_TV_WRONG_SIZE = ("The TV page is {w}x{h} physical pixels instead of {ew}x{eh}: press F on the TV page "
                      "(full screen) and check the TV resolution.")
TEXT_TV_SCALING = ("Display scaling of the TV page is {pct} %: set the Windows display scaling and the browser zoom "
                   "to 100 %.")
TEXT_TV_RENDER_TIMEOUT = "The TV page did not return the render of the scene \"{scene}\" within {s} s."
TEXT_TV_RENDER_UNREADABLE = "The render returned by the TV page is unreadable: {error}"
TEXT_TV_LOOP_NO_ACK = ("The TV did not start the backdrop video within {s} s: is the /tv page open, full screen and in "
                       "front of the other windows?")

# WebSocket close codes of /ws/tv (also in web/src/tv/link.ts).
CLOSE_REPLACED = 4001            # another TV page took over (?takeover=1): the old page does not reconnect
CLOSE_ALREADY_CONNECTED = 4002   # a TV page is already connected: the new one is refused


class TVError(RuntimeError):
    """Problem with the TV page (absent, disconnected, acknowledgement not received).

    `text` / `params`: English presenter message, translated by the notifier (like `CalibrationError`)."""

    def __init__(self, text: str, **params: Any):
        from studio.i18n import tr
        self.text = text
        self.params = params
        super().__init__(tr(text, "en", **params))


class TVNotConnected(TVError):
    pass


class TVNotReady(TVError):
    """The TV page is connected but not full screen at the panel resolution (or scaled)."""


# ---------------------------------------------------------------------------
# In-memory encoding (Pillow works in RGB natively: no BGR outside studio.image_io)
# ---------------------------------------------------------------------------

def _as_uint8(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(np.rint(img.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    return img


def encode_png(image: np.ndarray, compress_level: int = PNG_COMPRESS_LEVEL) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(_as_uint8(image)).save(buf, format="PNG", compress_level=int(compress_level))
    return buf.getvalue()


def encode_jpeg(image: np.ndarray, quality: int) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(_as_uint8(image)).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def decode_png_rgb(data: bytes) -> np.ndarray:
    """PNG -> RGB uint8 (H, W, 3)."""
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def decode_depth(data: bytes, width: int, height: int) -> np.ndarray:
    """Little-endian float32, row by row from the top -> (height, width) float32."""
    expected = width * height * 4
    if len(data) != expected:
        raise ValueError(f"Depth: received {len(data)} bytes, expected {expected} ({width}x{height})")
    return np.frombuffer(data, dtype="<f4").reshape(height, width).astype(np.float32)


def tv_info(cfg: Config) -> dict[str, Any]:
    tv = cfg.hardware.tv
    return {"resolution_px": list(tv.resolution_px), "active_area_m": list(tv.active_area_m)}


def camera_json(camera: CameraModel) -> dict[str, Any]:
    """Browser-side CameraModel (protocol.ts): width, height, K, dist."""
    return {"width": camera.width, "height": camera.height, "K": camera.K, "dist": camera.dist}


def pose_json(pose: TVPose) -> dict[str, Any]:
    return {"rvec": [float(x) for x in pose.rvec], "tvec": [float(x) for x in pose.tvec]}


# ---------------------------------------------------------------------------
# Adapter to studio.render.engines.BrowserEngine (the only place that assumes its result API)
# ---------------------------------------------------------------------------

def _engine_pending(engine: Any) -> list[str]:
    pending = getattr(engine, "pending_jobs", None)
    if callable(pending):
        pending = pending()
    return list(pending or [])


def _engine_receive(engine: Any, job_id: str, color_png: bytes, depth: bytes) -> bool:
    fn = getattr(engine, "receive_result", None)
    return bool(fn(job_id, color_png, depth)) if callable(fn) else False


def _engine_fail(engine: Any, job_id: str, message: str) -> None:
    fn = getattr(engine, "report_error", None)
    if callable(fn):
        fn(job_id, message)


# ---------------------------------------------------------------------------
# WebSocket link
# ---------------------------------------------------------------------------

class TVLink:
    """Connection with the TV page. One TV page at a time: a second page is refused (close code 4002) unless it
    asks to take over (`/ws/tv?takeover=1`); the replaced page is closed with code 4001 and does not reconnect.

    On every `tv.ready` (page (re)loaded, reconnected or resized) the last display message is sent again, so a
    reloaded TV page shows the backdrop again instead of its idle grey screen. `on_state(state, info)` is called with
    "connected", "disconnected", "replaced" or "refused" (pilot status and alerts).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ws: Any = None
        self.info: dict[str, Any] = {}             # last tv.ready {width, height, dpr, fullscreen}
        self.last_error: Optional[str] = None
        self.shown_id: Optional[int] = None        # last id acknowledged by the TV
        self.requested_id: Optional[int] = None    # last image id sent with tv.show_image
        self._last_display: Optional[dict[str, Any]] = None   # last tv.show_image / tv.show_scene / tv.idle
        self.on_state: Optional[Callable[[str, dict[str, Any]], None]] = None
        self._png: dict[int, bytes] = {}
        self._versions: dict[int, int] = {}
        self._waiters: dict[int, list[asyncio.Future]] = {}
        self._renders: dict[str, asyncio.Future] = {}
        self.on_message: Optional[Callable[[dict[str, Any]], None]] = None   # hook (logging, pilot)
        self._engine: Any = None
        self._engine_tried = False
        self.clock = ClockModel()                  # TV page clock -> server clock (tv.ping)
        self.loop_clock = LoopClock(self.clock)    # loop index shown on the TV (tv.loop_frame)
        self._loop_seq = 0
        self._loop_waiters: dict[int, list[asyncio.Future]] = {}
        self.on_loop: Optional[Callable[[str], None]] = None   # "started" / "restarted" / "stopped"
        self.on_restored: Optional[Callable[[dict[str, Any]], None]] = None   # display message sent again
        # every tv.ready: None when the page passes `check_ready`, else the TVNotReady error
        self.on_ready: Optional[Callable[[Optional[Exception]], None]] = None
        self.now: Callable[[], float] = time.monotonic
        self.shown_times: dict[int, float] = {}   # id -> server time at which the TV presented it (tv.shown)

    def browser_engine(self) -> Any:
        """`studio.render.engines.BrowserEngine` plugged on this link (None when the module is missing)."""
        if not self._engine_tried:
            self._engine_tried = True
            try:
                from studio.render.engines import BrowserEngine
                self._engine = BrowserEngine(self.send, self.cfg)
            except ImportError as exc:
                log.warning("BrowserEngine unavailable (%s): renders relayed by TVLink", exc)
                self._engine = None
        return self._engine

    # -- state --------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self.ws is not None

    # -- published images ---------------------------------------------------
    @staticmethod
    def image_path(pattern_id: int) -> str:
        return "/api/tv/current.png" if pattern_id == BACKDROP_ID else f"/api/patterns/{int(pattern_id)}.png"

    def publish_png(self, pattern_id: int, png: bytes) -> str:
        """Make a PNG available at its URL; returns the URL with a version number (no stale cache)."""
        pattern_id = int(pattern_id)
        self._png[pattern_id] = png
        self._versions[pattern_id] = self._versions.get(pattern_id, 0) + 1
        return f"{self.image_path(pattern_id)}?v={self._versions[pattern_id]}"

    async def publish_image(self, image: np.ndarray, pattern_id: int) -> str:
        png = await asyncio.to_thread(encode_png, image)
        return self.publish_png(pattern_id, png)

    def png(self, pattern_id: int) -> Optional[bytes]:
        return self._png.get(int(pattern_id))

    # -- sending ------------------------------------------------------------
    def _not_connected(self) -> TVNotConnected:
        from .addresses import page_urls
        return TVNotConnected(TEXT_TV_NOT_CONNECTED, url=" / ".join(page_urls(self.cfg, "tv")))

    def check_ready(self) -> None:
        """Raise `TVNotReady` unless the TV page reported a window at the panel resolution with a scale of 1
        (a maximised window shifts every pattern down by the browser toolbar; a scaled page is not pixel-exact)."""
        if not self.connected:
            raise self._not_connected()
        info = self.info or {}
        w, h, dpr = info.get("width"), info.get("height"), info.get("dpr")
        if w is None or h is None:
            raise TVNotReady(TEXT_TV_NOT_READY)
        if dpr is not None and abs(float(dpr) - 1.0) > 1e-6:
            raise TVNotReady(TEXT_TV_SCALING, pct=int(round(float(dpr) * 100)))
        ew, eh = self.cfg.hardware.tv.resolution_px
        if (int(w), int(h)) != (int(ew), int(eh)):
            raise TVNotReady(TEXT_TV_WRONG_SIZE, w=int(w), h=int(h), ew=int(ew), eh=int(eh))

    def _notify_state(self, state: str) -> None:
        if self.on_state is not None:
            try:
                self.on_state(state, dict(self.info))
            except Exception:
                log.exception("on_state hook")

    async def send(self, message: dict[str, Any]) -> None:
        ws = self.ws
        if ws is None:
            raise self._not_connected()
        await ws.send_json(message)

    async def show(self, image: np.ndarray, pattern_id: int, timeout_s: Optional[float] = None) -> None:
        """Publish the image, ask the TV to show it and wait for `tv.shown {id}`."""
        if not self.connected:
            raise self._not_connected()
        self._stop_loop()
        timeout = self.cfg.capture.max_latency_s if timeout_s is None else timeout_s
        url = await self.publish_image(image, pattern_id)
        fut = asyncio.get_running_loop().create_future()
        self._waiters.setdefault(int(pattern_id), []).append(fut)
        try:
            await self._send_display({"type": "tv.show_image", "id": int(pattern_id), "url": url})
            self.requested_id = int(pattern_id)
            await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            raise TVError(TEXT_TV_NO_ACK, id=int(pattern_id), s=f"{timeout:.1f}") from None
        finally:
            lst = self._waiters.get(int(pattern_id), [])
            if fut in lst:
                lst.remove(fut)

    async def _send_display(self, message: dict[str, Any]) -> None:
        """Send a display message and remember it (sent again on the next tv.ready)."""
        self._last_display = message
        await self.send(message)

    async def show_scene(self, scene_id: str, camera: CameraModel, pose: TVPose) -> None:
        await self._send_display({"type": "tv.show_scene", "scene_id": scene_id, "camera": camera_json(camera),
                                  "pose": pose_json(pose), "tv": tv_info(self.cfg)})

    async def idle(self) -> None:
        """Neutral grey idle screen of the TV page (never a black screen: the panel reflects the room)."""
        self._stop_loop()
        await self._send_display({"type": "tv.idle"})

    # -- animated backdrop (tv.play_loop) ------------------------------------
    @property
    def loop_playing(self) -> bool:
        msg = self._last_display
        return msg is not None and msg.get("type") == "tv.play_loop"

    def _next_loop_id(self) -> int:
        self._loop_seq += 1
        return LOOP_ID_START - self._loop_seq

    def _stop_loop(self) -> None:
        if self.loop_clock.loop_id is not None:
            self.loop_clock.stop()
            self._notify_loop("stopped")

    def _notify_loop(self, event: str) -> None:
        if self.on_loop is not None:
            try:
                self.on_loop(event)
            except Exception:
                log.exception("on_loop hook")

    def _start_loop_message(self, url: str, frames: int, fps: float) -> dict[str, Any]:
        loop_id = self._next_loop_id()
        self.loop_clock.start(loop_id, int(frames), float(fps), self.now())
        return {"type": "tv.play_loop", "id": loop_id, "url": url, "frames": int(frames), "fps": float(fps)}

    async def play_loop(self, url: str, frames: int, fps: float, timeout_s: Optional[float] = None) -> int:
        """Ask the TV to play the looping video at `url` and wait until it shows it (`tv.shown {id}` or a first
        `tv.loop_frame {id}`). Returns the loop id."""
        if not self.connected:
            raise self._not_connected()
        timeout = LOOP_START_TIMEOUT_S if timeout_s is None else float(timeout_s)
        msg = self._start_loop_message(url, frames, fps)
        loop_id = msg["id"]
        fut = asyncio.get_running_loop().create_future()
        self._loop_waiters.setdefault(loop_id, []).append(fut)
        try:
            await self._send_display(msg)
            self.requested_id = loop_id
            self._notify_loop("started")
            await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            raise TVError(TEXT_TV_LOOP_NO_ACK, s=f"{timeout:.0f}") from None
        finally:
            lst = self._loop_waiters.get(loop_id, [])
            if fut in lst:
                lst.remove(fut)
            if not lst:
                self._loop_waiters.pop(loop_id, None)
        return loop_id

    def _loop_acknowledged(self, loop_id: int) -> None:
        for fut in self._loop_waiters.pop(int(loop_id), []):
            if not fut.done():
                fut.set_result(None)

    def pong(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        """`tv.ping {page_time_ms}` -> the `tv.pong` answer (the sample also feeds the clock model)."""
        try:
            page_ms = float(msg.get("page_time_ms"))
        except (TypeError, ValueError):
            log.warning("tv.ping without a valid page_time_ms: %s", msg)
            return None
        now = self.now()
        self.clock.add_ping(page_ms, now)
        return {"type": "tv.pong", "page_time_ms": page_ms, "server_time": now}

    async def restore_display(self) -> bool:
        """Send the last display message again (after a TV page reload); True when something was sent."""
        msg = self._last_display
        if msg is None or not self.connected:
            return False
        if msg.get("type") == "tv.show_image" and self.png(int(msg["id"])) is None:
            return False
        if msg.get("type") == "tv.play_loop":   # the page plays the loop from its start: new id, new loop clock
            msg = self._start_loop_message(str(msg["url"]), int(msg["frames"]), float(msg["fps"]))
            self._last_display = msg
            self.requested_id = msg["id"]
            await self.send(msg)
            self._notify_loop("restarted")
            return True
        await self.send(msg)
        return True

    # -- render (internal relay, used when BrowserEngine is missing) ---------
    async def request_render(self, scene_id: str, view: Literal["tv", "camera"], camera: CameraModel,
                             pose: TVPose, width: int, height: int,
                             timeout_s: float = RENDER_TIMEOUT_S, margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Ask the TV page for a render; returns (rgb float32 0..1 encoded sRGB, depth float32 camera z)."""
        job_id = uuid.uuid4().hex
        fut = asyncio.get_running_loop().create_future()
        self._renders[job_id] = fut
        try:
            await self.send({"type": "render.request", "job_id": job_id, "scene_id": scene_id, "view": view,
                             "camera": camera_json(camera), "pose": pose_json(pose), "tv": tv_info(self.cfg),
                             "width": int(width), "height": int(height), "margin_px": int(margin_px)})
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            raise TVError(TEXT_TV_RENDER_TIMEOUT, scene=scene_id, s=f"{timeout_s:.0f}") from None
        finally:
            self._renders.pop(job_id, None)

    def pending_jobs(self) -> list[str]:
        engine = self._engine
        return list(self._renders) + (_engine_pending(engine) if engine is not None else [])

    def receive_render(self, job_id: str, color_png: bytes, depth: bytes) -> None:
        """Result POSTed by the TV page. Raises KeyError for an unknown job, ValueError for unreadable data."""
        fut = self._renders.get(job_id)
        if fut is None:
            engine = self._engine
            if engine is not None and _engine_receive(engine, job_id, color_png, depth):
                return
            raise KeyError(job_id)
        try:
            rgb8 = decode_png_rgb(color_png)
            h, w = rgb8.shape[:2]
            result = (rgb8.astype(np.float32) / 255.0, decode_depth(depth, w, h))
        except Exception as exc:
            if not fut.done():
                fut.set_exception(TVError(TEXT_TV_RENDER_UNREADABLE, error=str(exc)))
            raise ValueError(str(exc)) from exc
        if not fut.done():
            fut.set_result(result)

    # -- WebSocket loop -----------------------------------------------------
    def handle_message(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "tv.ready":
            self.info = {k: msg.get(k) for k in ("width", "height", "dpr", "fullscreen")}
            log.info("TV page ready: %s", self.info)
            self._notify_state("connected")
        elif kind == "tv.shown":
            try:
                pid = int(msg.get("id"))
            except (TypeError, ValueError):
                log.warning("tv.shown without a valid id: %s", msg)
                return
            self.shown_id = pid
            # presentation time of the image (page clock) when the page sends it, else the receive time: the
            # display-to-capture latency is measured from it (the page acknowledges a frame or two after presenting)
            page_ms = msg.get("page_time_ms")
            when = self.now()
            if isinstance(page_ms, (int, float)) and self.clock.ready:
                when = min(when, self.clock.to_server(float(page_ms)))
            self.shown_times[pid] = when
            for fut in self._waiters.pop(pid, []):
                if not fut.done():
                    fut.set_result(None)
            self._loop_acknowledged(pid)
        elif kind == "tv.loop_frame":
            try:
                loop_id, index = int(msg.get("id")), int(msg.get("index"))
                page_ms = float(msg.get("page_time_ms"))
            except (TypeError, ValueError):
                log.warning("tv.loop_frame without a valid id / index / page_time_ms: %s", msg)
                return
            media = msg.get("media_time")
            self.loop_clock.add_report(loop_id, index, page_ms, None if media is None else float(media), self.now())
            self._loop_acknowledged(loop_id)
        elif kind == "tv.ping":
            pass   # answered by `handle` (async send), see `pong`
        elif kind == "render.done":
            log.debug("Render %s done on the TV side", msg.get("job_id"))
        elif kind == "error":
            self.last_error = str(msg.get("message", ""))
            log.warning("Error reported by the TV page: %s", self.last_error)
        else:
            log.warning("Unknown TV message: %s", kind)
        if self.on_message is not None:
            try:
                self.on_message(msg)
            except Exception:
                log.exception("on_message hook")

    def _fail_waiters(self, text: str) -> None:
        for lst in list(self._waiters.values()) + list(self._loop_waiters.values()):
            for fut in lst:
                if not fut.done():
                    fut.set_exception(TVError(text))
        self._waiters.clear()
        self._loop_waiters.clear()
        for fut in self._renders.values():
            if not fut.done():
                fut.set_exception(TVError(text))
        reason = TVError(text).args[0]
        engine = self._engine
        if engine is not None:
            for job_id in _engine_pending(engine):
                try:
                    _engine_fail(engine, job_id, reason)
                except Exception:
                    log.exception("report_error")

    async def handle(self, websocket: Any) -> None:
        """Entry point of the `/ws/tv` route."""
        from starlette.websockets import WebSocketDisconnect
        await websocket.accept()
        query = getattr(websocket, "query_params", None) or {}
        takeover = str(query.get("takeover", "")).lower() in ("1", "true", "yes")
        old = self.ws
        if old is not None and not takeover:
            log.warning("A second TV page tried to connect: refused (the first one stays; ?takeover=1 replaces it)")
            self._notify_state("refused")
            await websocket.close(code=CLOSE_ALREADY_CONNECTED, reason="another TV page is connected")
            return
        self.ws = websocket
        self.info = {}
        self.clock.reset()   # a new page: its clock (performance.now) starts again
        if old is not None:
            log.warning("TV page replaced by a new one (takeover)")
            self._notify_state("replaced")
            try:
                await old.close(code=CLOSE_REPLACED, reason="replaced by another TV page")
            except Exception:
                pass
        try:
            while True:
                msg = await websocket.receive_json()
                if isinstance(msg, dict):
                    if msg.get("type") == "tv.ping":
                        answer = self.pong(msg)
                        if answer is not None:
                            await websocket.send_json(answer)
                    self.handle_message(msg)
                    if msg.get("type") == "tv.ready":
                        error: Optional[Exception] = None
                        try:
                            self.check_ready()   # same check as before a pattern (full screen, panel size, dpr 1)
                        except TVError as exc:
                            error = exc
                        if self.on_ready is not None:
                            try:
                                self.on_ready(error)
                            except Exception:
                                log.exception("on_ready hook")
                        try:
                            if await self.restore_display() and self.on_restored is not None:
                                self.on_restored(dict(self._last_display or {}))
                        except Exception:
                            log.exception("Restoring the TV display")
        except WebSocketDisconnect:
            pass
        finally:
            if self.ws is websocket:
                self.ws = None
                self.info = {}
                self._fail_waiters(TEXT_TV_DISCONNECTED)
                self._notify_state("disconnected")


# ---------------------------------------------------------------------------
# Display / RenderEngine implementations
# ---------------------------------------------------------------------------

class TVDisplay:
    """Real `Display`: the TV page over `/ws/tv`; acknowledgement timeout = capture.max_latency_s.
    Also `play_loop` (animated backdrop), `idle` (neutral grey screen) and `loop_clock`."""

    def __init__(self, link: TVLink, cfg: Config):
        self.link = link
        self.cfg = cfg

    @property
    def loop_clock(self) -> LoopClock:
        return self.link.loop_clock

    def shown_time(self, pattern_id: int) -> Optional[float]:
        """Server time at which the TV presented image `pattern_id` (from `tv.shown`), None when unknown."""
        return self.link.shown_times.get(int(pattern_id))

    async def show(self, image: np.ndarray, pattern_id: int) -> None:
        self.link.check_ready()
        self.link.shown_times.pop(int(pattern_id), None)
        await self.link.show(image, pattern_id, self.cfg.capture.max_latency_s)

    async def play_loop(self, url: str, frames: int, fps: float, first_image: Optional[np.ndarray] = None) -> int:
        """Play the backdrop loop; `first_image` (its frame 0) is published at /api/tv/current.png."""
        self.link.check_ready()
        if first_image is not None:
            await self.link.publish_image(first_image, BACKDROP_ID)
        return await self.link.play_loop(url, frames, fps)

    async def idle(self) -> None:
        if self.link.connected:
            await self.link.idle()


class _PumpedLoopClock(LoopClock):
    """Loop clock of `SimulatedLoopDisplay`: before every read, the messages the simulated TV page has sent up to
    the current studio time are delivered (no thread, no real-time pacing)."""

    def __init__(self, display: "SimulatedLoopDisplay"):
        super().__init__(display.clock)
        self._display = display

    @property
    def ready(self) -> bool:
        self._display.pump()
        return super().ready

    def position(self, server_time: float) -> Optional[float]:
        self._display.pump()
        return super().position(server_time)


class SimulatedLoopDisplay:
    """Simulation display that plays animated backdrops in the virtual studio like the TV page does.

    `play_loop(url, frames, fps, first_image)` decodes the prepared `tv_loop.mp4` (the very file the TV page plays,
    so the video colour path is part of the simulation) and plays it with `VirtualStudio.play_loop` under a new
    negative loop id. The virtual studio also stands for the TV page clock: its `tv.ping` and `tv.loop_frame`
    messages (`VirtualStudio.ping_exchange`, `tv_loop_frame`, every `ping_period_s` / `report_period_s`, delivered at
    their arrival time) feed `clock` and `loop_clock`. In simulation the server clock is the studio (frame) clock:
    `server_time()` is `VirtualStudio.studio_time`, which `CalibrationSequence` uses for the display
    acknowledgements and the frame receive times. `start_offset_s` delays the loop start by a fraction of a frame
    (non-aligned phase, tests). Loops longer than `max_frames` are shown as a still frame 0 (decoded 4K frames cost
    25 MB each)."""

    plays_loops = True

    def __init__(self, studio: Any, cfg: Config, *, report_period_s: float = 0.5, ping_period_s: float = 2.0,
                 start_offset_s: float = 0.0, max_frames: int = SIM_LOOP_MAX_FRAMES):
        import threading
        self.studio = studio
        self.cfg = cfg
        self.report_period_s = float(report_period_s)
        self.ping_period_s = float(ping_period_s)
        self.start_offset_s = float(start_offset_s)
        self.max_frames = int(max_frames)
        self.clock = ClockModel()
        self.loop_clock = _PumpedLoopClock(self)
        self.loop_id: Optional[int] = None
        self._seq = 0
        self._next_ping: Optional[float] = None
        self._next_report: Optional[float] = None
        self._lock = threading.RLock()
        self.decoded_frames = 0

    def server_time(self) -> float:
        return float(self.studio.studio_time)

    def _delay(self) -> float:
        return float(getattr(self.studio.truth, "tv_message_delay_s", 0.0))

    def pump(self) -> None:
        """Deliver the page messages sent so far (arrival time ≤ the current studio time)."""
        with self._lock:
            now = self.server_time()
            delay = self._delay()
            if self._next_ping is None:
                self._next_ping = now
            while self._next_ping + delay <= now:
                ping, pong = self.studio.ping_exchange(self._next_ping)
                self.clock.add_ping(float(ping["page_time_ms"]), float(pong["server_time"]))
                self._next_ping += self.ping_period_s
            if self.loop_id is None or self._next_report is None:
                return
            while self._next_report + delay <= now:
                msg = self.studio.tv_loop_frame(self._next_report)
                if msg is not None and int(msg["id"]) == self.loop_id:
                    arrival = self.studio.studio_time_from_page_ms(msg["page_time_ms"]) + delay
                    LoopClock.add_report(self.loop_clock, msg["id"], msg["index"], msg["page_time_ms"],
                                         msg.get("media_time"), server_time=arrival)
                self._next_report += self.report_period_s

    def _stop(self) -> None:
        with self._lock:
            self.loop_id = None
            self._next_report = None
            self.loop_clock.stop()

    async def show(self, image: np.ndarray, pattern_id: Optional[int] = None) -> None:
        self._stop()
        self.studio.show(image, pattern_id)

    async def idle(self) -> None:
        """The TV page's idle screen: uniform `patterns.neutral_background` grey (never a measuring image or a
        pattern left on the TV)."""
        self._stop()
        W, H = (int(v) for v in self.cfg.hardware.tv.resolution_px)
        grey = np.clip(np.rint(np.asarray(self.cfg.patterns.neutral_background, np.float64) * 255), 0, 255)
        self.studio.show(np.broadcast_to(grey.astype(np.uint8), (H, W, 3)), None)

    def video_path(self, url: str) -> Optional[Any]:
        """`/api/backdrops/<scene>/<stamp>/<name>` → the file in `animation.backdrops_folder`."""
        import re
        from studio.config import project_path
        m = re.match(r"^/api/backdrops/([^/?]+)/([^/?]+)/([^/?]+)", str(url))
        if not m:
            return None
        f = project_path(self.cfg, self.cfg.animation.backdrops_folder) / m.group(1) / m.group(2) / m.group(3)
        return f if f.is_file() else None

    def _decode(self, url: str, frames: int) -> Optional[np.ndarray]:
        path = self.video_path(url)
        if path is None:
            return None
        from studio.render.loops import decode_video
        out = []
        for img in decode_video(path):
            out.append(img)
            if len(out) >= frames:
                break
        if len(out) != frames:
            log.warning("Simulation: %s has %d frames instead of %d", path, len(out), frames)
            return None
        self.decoded_frames = len(out)
        return np.stack(out)

    async def play_loop(self, url: str, frames: int, fps: float, first_image: Optional[np.ndarray] = None) -> int:
        """Play the loop in the virtual studio; returns its id, or BACKDROP_ID when a still image is shown (one
        frame, too long a loop, unreadable video)."""
        frames = int(frames)
        decoded = None
        if frames <= self.max_frames:
            try:
                decoded = await asyncio.to_thread(self._decode, url, frames)
            except Exception as exc:   # ffmpeg missing, unreadable file: the still frame 0
                log.warning("Simulation: loop video not decoded (%s): still frame 0", exc)
        else:
            log.info("Simulation: loop of %d frames > %d, the simulator shows a still frame 0", frames,
                     self.max_frames)
        if decoded is None or frames == 1:
            self._stop()
            still = decoded[0] if decoded is not None else first_image
            if still is None:
                raise TVError(TEXT_TV_LOOP_NO_ACK, s=0)
            self.studio.show(still, BACKDROP_ID)
            return BACKDROP_ID
        with self._lock:
            self._seq += 1
            loop_id = LOOP_ID_START - 1000 - self._seq
            start = self.server_time() + self.start_offset_s
            await asyncio.to_thread(self.studio.play_loop, decoded, float(fps), start, pattern_id=loop_id)
            self.loop_id = loop_id
            self.loop_clock.start(loop_id, frames, float(fps), server_time=start)
            self._next_report = start
        return loop_id


class DualDisplay:
    """Simulation: shows in the simulator (mandatory) AND on the TV page when it is connected. With a
    `SimulatedLoopDisplay` primary, loops play in the simulator and its clocks are the ones exposed."""

    def __init__(self, primary: Any, link: Optional[TVLink], cfg: Config):
        self.primary = primary
        self.link = link
        self.cfg = cfg

    @property
    def server_time(self) -> Optional[Callable[[], float]]:
        return getattr(self.primary, "server_time", None)

    async def show(self, image: np.ndarray, pattern_id: int) -> None:
        await self.primary.show(image, pattern_id)
        if self.link is not None and self.link.connected:
            try:
                await self.link.show(image, pattern_id, self.cfg.capture.max_latency_s)
            except TVError as exc:
                log.warning("Display on the TV page (simulation): %s", exc)
        elif self.link is not None:
            await self.link.publish_image(image, pattern_id)   # still visible at its URL

    @property
    def loop_clock(self) -> Optional[LoopClock]:
        """The simulator's loop clock (what the camera films); None when the simulator shows a still frame 0."""
        return getattr(self.primary, "loop_clock", None) if getattr(self.primary, "plays_loops", False) else None

    async def play_loop(self, url: str, frames: int, fps: float, first_image: Optional[np.ndarray] = None) -> int:
        """The simulator (filmed) plays the loop when it can (`SimulatedLoopDisplay`), else shows frame 0 as a
        still image; the TV page, when connected, plays the loop. Returns the simulator's loop id, or BACKDROP_ID
        when what the camera films is a still frame 0."""
        result = BACKDROP_ID
        if getattr(self.primary, "plays_loops", False):
            result = await self.primary.play_loop(url, frames, fps, first_image=first_image)
        elif first_image is not None:
            await self.primary.show(first_image, BACKDROP_ID)
        if first_image is not None and self.link is not None:
            await self.link.publish_image(first_image, BACKDROP_ID)
        if self.link is not None and self.link.connected:
            try:
                await self.link.play_loop(url, frames, fps)
            except TVError as exc:
                log.warning("Loop on the TV page (simulation): %s", exc)
        return result

    async def idle(self) -> None:
        primary_idle = getattr(self.primary, "idle", None)
        if callable(primary_idle):
            await primary_idle()
        if self.link is not None and self.link.connected:
            await self.link.idle()


class TVRenderEngine:
    """Real `RenderEngine`: three.js render by the TV page, through `BrowserEngine` when available,
    otherwise through `TVLink.request_render`."""

    def __init__(self, link: TVLink, cfg: Config, timeout_s: float = RENDER_TIMEOUT_S):
        self.link = link
        self.cfg = cfg
        self.timeout_s = timeout_s

    async def render(self, scene_id: str, view: Literal["tv", "camera"], camera: CameraModel,
                     pose: TVPose, margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """`margin_px` (TV view): guard band of the render on every side (TV pixels)."""
        engine = self.link.browser_engine()
        if engine is not None:
            return await engine.render(scene_id, view, camera, pose, margin_px=margin_px)
        m = int(margin_px) if view == "tv" else 0
        if view == "tv":
            width, height = (int(v) + 2 * m for v in self.cfg.hardware.tv.resolution_px)
        else:
            width, height = camera.width, camera.height
        return await self.link.request_render(scene_id, view, camera, pose, width, height, self.timeout_s, m)
