"""Render engines (`RenderEngine` protocol of studio/contracts.py).

- `PlanarEngine`: Python reference (`studio.render.planar`), run in a worker thread (asyncio.to_thread).
- `BrowserEngine`: delegates the render to the TV page (three.js) with the `render.request` message
  (web/src/shared/protocol.ts); the result comes back as POST `/api/render/{job_id}` and the orchestrator calls
  `receive_result(job_id, png_bytes, depth_bytes)`.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional

import cv2
import numpy as np

from studio.config import project_path
from studio.contracts import CameraModel, Config, TVPose
from studio.render.planar import render_planar_scene

View = Literal["tv", "camera"]

DEFAULT_TIMEOUT_S = 60.0   # browser render timeout (software default, not a hardware value)


class PlanarEngine:
    """Renders the scenes of `cfg.scenes.folder/<id>/scene.json` (or scenes registered in memory) in Python."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._scenes: dict[str, tuple[dict[str, Any], Optional[Path]]] = {}

    def register_scene(self, scene_id: str, scene: dict[str, Any], folder: Optional[str | Path] = None) -> None:
        """Make a scene given directly as a dict available; `folder` resolves relative texture paths."""
        self._scenes[scene_id] = (scene, Path(folder) if folder is not None else None)

    def load_scene(self, scene_id: str) -> tuple[dict[str, Any], Path]:
        """Return (scene dict, scene folder). Raises FileNotFoundError for an unknown scene."""
        default_folder = project_path(self.cfg, self.cfg.scenes.folder) / scene_id
        if scene_id in self._scenes:
            scene, folder = self._scenes[scene_id]
            return scene, folder if folder is not None else default_folder
        path = default_folder / "scene.json"
        if not path.exists():
            raise FileNotFoundError(f"Scene not found: {path}")
        scene = json.loads(path.read_text(encoding="utf-8"))
        self._scenes[scene_id] = (scene, default_folder)
        return scene, default_folder

    def render_sync(self, scene_id: str, view: View, camera: CameraModel, pose: TVPose,
                    width: Optional[int] = None, height: Optional[int] = None,
                    margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
        scene, folder = self.load_scene(scene_id)
        return render_planar_scene(scene, camera, pose, view, self.cfg, width, height, folder=folder,
                                   margin_px=margin_px)

    async def render(self, scene_id: str, view: View, camera: CameraModel, pose: TVPose,
                     width: Optional[int] = None, height: Optional[int] = None,
                     margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """`margin_px` (TV view): guard band of the render on every side (TV pixels)."""
        return await asyncio.to_thread(self.render_sync, scene_id, view, camera, pose, width, height, margin_px)


def decode_render_result(png_bytes: bytes, depth_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """8-bit (or 16-bit) sRGB PNG → float32 (H, W, 3); depth = little-endian Float32, row by row from the top."""
    img = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Unreadable render PNG")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
    H, W = rgb.shape[:2]
    depth = np.frombuffer(depth_bytes, dtype="<f4")
    if depth.size != W * H:
        raise ValueError(f"Depth: {depth.size} values for a {W}x{H} image")
    return rgb, depth.reshape(H, W).astype(np.float32)


class BrowserEngine:
    """Render by the TV page. `send(message_dict)`: coroutine pushing a JSON message on /ws/tv.

    `cfg` provides the TV description of the message (default: `Config()` defaults); `timeout_s`: how long a
    render may take before `render()` raises TimeoutError.
    """

    def __init__(self, send: Callable[[dict[str, Any]], Awaitable[Any]], cfg: Optional[Config] = None, *,
                 timeout_s: float = DEFAULT_TIMEOUT_S):
        self.send = send
        self.cfg = cfg if cfg is not None else Config()
        self.timeout_s = float(timeout_s)
        self._pending: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Future]] = {}

    def request_message(self, job_id: str, scene_id: str, view: View, camera: CameraModel, pose: TVPose,
                        width: Optional[int] = None, height: Optional[int] = None,
                        margin_px: int = 0) -> dict[str, Any]:
        """The `render.request` message (protocol.ts). Default size: TV resolution (+ 2 × the guard band
        `margin_px`) or camera size."""
        tv = self.cfg.hardware.tv
        m = int(margin_px) if view == "tv" else 0
        if view == "tv":
            W, H = width or tv.resolution_px[0] + 2 * m, height or tv.resolution_px[1] + 2 * m
        elif view == "camera":
            W, H = width or camera.width, height or camera.height
        else:
            raise ValueError(f"Unknown view: {view!r}")
        return {
            "type": "render.request",
            "job_id": job_id,
            "scene_id": scene_id,
            "view": view,
            "camera": {"width": int(camera.width), "height": int(camera.height),
                       "K": [[float(x) for x in row] for row in camera.K], "dist": [float(x) for x in camera.dist]},
            "pose": {"rvec": [float(x) for x in pose.rvec], "tvec": [float(x) for x in pose.tvec]},
            "tv": {"resolution_px": [int(x) for x in tv.resolution_px],
                   "active_area_m": [float(x) for x in tv.active_area_m]},
            "width": int(W),
            "height": int(H),
            "margin_px": m,
        }

    async def render(self, scene_id: str, view: View, camera: CameraModel, pose: TVPose,
                     width: Optional[int] = None, height: Optional[int] = None,
                     margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
        job_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._pending[job_id] = (loop, future)
        try:
            await self.send(self.request_message(job_id, scene_id, view, camera, pose, width, height, margin_px))
            return await asyncio.wait_for(future, timeout=self.timeout_s)
        except asyncio.TimeoutError as e:
            raise TimeoutError(f"Render {job_id} ({scene_id}, {view}): no answer within {self.timeout_s} s") from e
        finally:
            self._pending.pop(job_id, None)

    @property
    def pending_jobs(self) -> list[str]:
        return list(self._pending)

    def _resolve(self, job_id: str, *, result=None, error: Optional[BaseException] = None) -> bool:
        entry = self._pending.get(job_id)
        if entry is None:
            return False
        loop, future = entry

        def settle():
            if future.done():
                return
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(result)
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            settle()
        else:
            loop.call_soon_threadsafe(settle)   # called from another thread (HTTP handler, worker)
        return True

    def receive_result(self, job_id: str, png_bytes: bytes, depth_bytes: bytes) -> bool:
        """Decode the result posted by the TV page and wake `render`. Returns False for an unknown job."""
        if job_id not in self._pending:
            return False
        try:
            result = decode_render_result(png_bytes, depth_bytes)
        except Exception as e:  # noqa: BLE001 - forwarded to the caller of render()
            return self._resolve(job_id, error=e)
        return self._resolve(job_id, result=result)

    def report_error(self, job_id: str, message: str) -> bool:
        """`error` message from the TV page during a render."""
        return self._resolve(job_id, error=RuntimeError(message))
