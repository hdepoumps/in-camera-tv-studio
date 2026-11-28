"""Frame sources of the main PC (ARCHITECTURE.md §3). All of them follow the `FrameSource` protocol.

Frames are RGB uint8, portrait after the clockwise rotation `rotation_deg` (multiple of 90).
"""
from __future__ import annotations

import importlib
import logging
import math
import re
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from studio.contracts import Config, Frame, FrameSource
from studio.image_io import read_image, to_uint8

log = logging.getLogger(__name__)

BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
RELAY_HEADER = struct.Struct("<II")   # uint32 index, uint32 ms (little-endian)
# Default relay queue length when none is given (create_source derives it from capture.max_latency_s x fps).
DEFAULT_RELAY_QUEUE_SIZE = 64
FPS_WINDOW = 50   # frames used to measure the delivered frame rate
_ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate(image: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotate the image clockwise by `rotation_deg` degrees (0, 90, 180, 270)."""
    r = int(rotation_deg) % 360
    if r not in _ROTATIONS:
        raise ValueError(f"Unsupported rotation: {rotation_deg} (multiples of 90 only)")
    code = _ROTATIONS[r]
    return image if code is None else cv2.rotate(image, code)


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _as_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img >> 8).astype(np.uint8)
    return to_uint8(img)


# ---------------------------------------------------------------------------
# Camera (DirectShow / Media Foundation: OBS virtual camera, UVC webcam)
# ---------------------------------------------------------------------------

class OpenCVSource:
    """`cv2.VideoCapture` capture. Requests the portrait resolution (width x height) first, then landscape, then
    the frame rate (DirectShow applies the rate to the current format, so it is set after the resolution).

    Frames: monotonic clock (`time.monotonic()` right after the read) and a running index from 0.
    `actual_resolution` holds the (width, height) delivered by the device, before rotation; `actual_fps` the rate
    the driver reports (0 or None when it does not say). The rate really delivered is measured downstream on the
    frame timestamps (relay `measured_fps`, `RelaySource.measured_fps`).
    """

    def __init__(self, index: int = 0, backend: str = "dshow", width: Optional[int] = None,
                 height: Optional[int] = None, fps: Optional[float] = None, rotation_deg: int = 0) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend: {backend!r} (expected one of {sorted(BACKENDS)})")
        rotate(np.zeros((1, 1), np.uint8), rotation_deg)   # validate the rotation now
        self.index, self.backend = int(index), backend
        self.width, self.height, self.fps = width, height, fps
        self.rotation_deg = int(rotation_deg)
        self.actual_resolution: Optional[tuple[int, int]] = None
        self.actual_fps: Optional[float] = None
        self._cap: Any = None
        self._count = 0

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index, BACKENDS[self.backend])
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Camera {self.index} not found (backend {self.backend})")
        if self.width and self.height:
            got: tuple[int, int] = (0, 0)
            for (w, h) in ((self.width, self.height), (self.height, self.width)):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
                got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                if got == (int(w), int(h)):
                    break
            else:
                log.warning("Resolution %sx%s refused by the camera (portrait and landscape), got %s",
                            self.width, self.height, got)
        if self.fps:
            cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        self.actual_resolution = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or None
        if self.fps and self.actual_fps and abs(self.actual_fps / float(self.fps) - 1.0) > 0.01:
            log.warning("Frame rate %s requested, the driver reports %.3f", self.fps, self.actual_fps)
        self._cap = cap
        self._count = 0

    def read(self) -> Optional[Frame]:
        if self._cap is None:
            raise RuntimeError("Source not open: call open()")
        ok, image = self._cap.read()
        if not ok or image is None:
            return None
        t = time.monotonic()
        frame = Frame(image=np.ascontiguousarray(rotate(_bgr_to_rgb(_as_uint8(image)), self.rotation_deg)), t=t,
                      index=self._count)
        self._count += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "OpenCVSource":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Video file or image folder
# ---------------------------------------------------------------------------

def _natural_key(p: Path) -> list[Any]:
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]


class FileSource:
    """Video file or image folder (natural sort order of the file names).

    Frame clock: `index / fps` with the video frame rate (or `fps` when the video has none); for a folder, `fps`
    when given, else the monotonic clock. `finished` becomes True at the end of the stream (without `loop`).
    """

    def __init__(self, path: str | Path, loop: bool = False, *, fps: Optional[float] = None,
                 rotation_deg: int = 0) -> None:
        rotate(np.zeros((1, 1), np.uint8), rotation_deg)
        self.path = Path(path)
        self.loop = bool(loop)
        self.fps = fps
        self.rotation_deg = int(rotation_deg)
        self.finished = False
        self._files: Optional[list[Path]] = None
        self._cap: Any = None
        self._position = 0
        self._count = 0
        self._effective_fps: Optional[float] = None

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Source not found: {self.path}")
        self.finished = False
        self._position = self._count = 0
        if self.path.is_dir() or self.path.suffix.lower() in IMAGE_EXTENSIONS:
            files = ([self.path] if self.path.is_file() else
                     sorted((p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS),
                            key=_natural_key))
            if not files:
                raise FileNotFoundError(f"No image in {self.path}")
            self._files = files
            self._effective_fps = float(self.fps) if self.fps else None
        else:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Unreadable video: {self.path}")
            self._cap = cap
            video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self._effective_fps = video_fps if video_fps > 0 else (float(self.fps) if self.fps else None)

    def _next_image(self) -> Optional[np.ndarray]:
        if self._files is not None:
            if self._position >= len(self._files):
                if not self.loop:
                    return None
                self._position = 0
            img = read_image(self._files[self._position])
            self._position += 1
            return _as_uint8(img)
        if self._cap is None:
            raise RuntimeError("Source not open: call open()")
        ok, img = self._cap.read()
        if not ok and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self._cap.read()
        return _bgr_to_rgb(_as_uint8(img)) if ok and img is not None else None

    def read(self) -> Optional[Frame]:
        if self.finished:
            return None
        img = self._next_image()
        if img is None:
            self.finished = True
            return None
        t = self._count / self._effective_fps if self._effective_fps else time.monotonic()
        frame = Frame(image=np.ascontiguousarray(rotate(img, self.rotation_deg)), t=t, index=self._count)
        self._count += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._files = None

    def __enter__(self) -> "FileSource":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Laptop relay: binary frames of /ws/stream
# ---------------------------------------------------------------------------

def pack_frame(index: int, ms: int, image_rgb: np.ndarray, jpeg_quality: int) -> bytes:
    """Binary /ws/stream message: 8-byte little-endian header (uint32 index, uint32 ms) + JPEG."""
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise IOError("JPEG encoding failed")
    return RELAY_HEADER.pack(int(index) & 0xFFFFFFFF, int(ms) & 0xFFFFFFFF) + jpeg.tobytes()


def unpack_header(data: bytes | bytearray | memoryview) -> tuple[int, int, memoryview]:
    """(index, ms, jpeg) of a /ws/stream message."""
    view = memoryview(data)
    if len(view) <= RELAY_HEADER.size:
        raise ValueError(f"/ws/stream message too short ({len(view)} bytes)")
    index, ms = RELAY_HEADER.unpack_from(view, 0)
    return index, ms, view[RELAY_HEADER.size:]


class RelaySource:
    """In-memory receiver of the relay frames (the server calls `receive` for each binary /ws/stream message).

    Bounded thread-safe queue: when it is full, the oldest frame is dropped (the receiver never blocks).
    The JPEG is decoded on read. `Frame.t` = relay clock (header ms, in seconds, unwrapped past 2³² ms) and kept
    monotonic: a backward jump that is not a 2³² wrap (the relay restarted and its clock started again from 0) opens
    a new epoch that continues after the last frame. `Frame.index` = header index. `last_receive_t` holds the local
    monotonic time of the last message; `measured_fps` the frame rate measured on the relay clock.
    """

    def __init__(self, queue_size: int = DEFAULT_RELAY_QUEUE_SIZE, rotation_deg: int = 0,
                 read_timeout_s: float = 1.0) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be at least 1")
        rotate(np.zeros((1, 1), np.uint8), rotation_deg)
        self.rotation_deg = int(rotation_deg)
        self.read_timeout_s = float(read_timeout_s)
        self._queue: deque[tuple[int, float, bytes]] = deque(maxlen=int(queue_size))
        self._cond = threading.Condition()
        self._open = True
        self._last_ms: Optional[int] = None
        self._wraps = 0
        self._epoch_offset_s = 0.0
        self._last_t: Optional[float] = None
        self._last_dt = 0.04
        self._times: deque[float] = deque(maxlen=FPS_WINDOW)
        self.epochs = 0
        self.received = 0
        self.dropped = 0
        self.undecodable = 0
        self.last_receive_t: Optional[float] = None

    def open(self) -> None:
        with self._cond:
            self._open = True
            self._queue.clear()

    def receive(self, data: bytes | bytearray | memoryview) -> bool:
        """Queue one /ws/stream message. Returns False when the source is closed."""
        index, ms, jpeg = unpack_header(data)
        with self._cond:
            if not self._open:
                return False
            if self._last_ms is not None and ms < self._last_ms:
                if self._last_ms - ms > 2 ** 31:
                    self._wraps += 1
                else:   # relay restarted: new epoch, right after the last frame
                    self.epochs += 1
                    self._epoch_offset_s = (self._last_t or 0.0) + self._last_dt - \
                        (ms + self._wraps * 2 ** 32) / 1000.0
            self._last_ms = ms
            t = (ms + self._wraps * 2 ** 32) / 1000.0 + self._epoch_offset_s
            if self._last_t is not None and t > self._last_t:
                self._last_dt = t - self._last_t
            self._last_t = t
            self._times.append(t)
            if len(self._queue) == self._queue.maxlen:
                self.dropped += 1
            self._queue.append((index, t, bytes(jpeg)))
            self.received += 1
            self.last_receive_t = time.monotonic()
            self._cond.notify()
        return True

    def read(self, timeout: Optional[float] = None) -> Optional[Frame]:
        """Oldest queued frame, or None after `timeout` seconds (default `read_timeout_s`) without a frame."""
        delay = self.read_timeout_s if timeout is None else float(timeout)
        end = time.monotonic() + delay
        while True:
            with self._cond:
                while not self._queue and self._open:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                if not self._queue:
                    return None
                index, t, jpeg = self._queue.popleft()
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:   # corrupted JPEG: skipped
                self.undecodable += 1
                if time.monotonic() >= end:
                    return None
                continue
            return Frame(image=np.ascontiguousarray(rotate(_bgr_to_rgb(image), self.rotation_deg)), t=t,
                         index=int(index))

    def flush(self) -> int:
        """Drop the queued frames; returns how many were dropped."""
        with self._cond:
            n = len(self._queue)
            self._queue.clear()
            return n

    @property
    def measured_fps(self) -> Optional[float]:
        """Frame rate of the received frames on the relay clock (last FPS_WINDOW frames), None before."""
        with self._cond:
            if len(self._times) < self._times.maxlen:
                return None
            span = self._times[-1] - self._times[0]
            return (len(self._times) - 1) / span if span > 0 else None

    def __len__(self) -> int:
        return len(self._queue)

    def close(self) -> None:
        with self._cond:
            self._open = False
            self._queue.clear()
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_source(cfg: Config, **kw: Any) -> FrameSource:
    """Source described by `cfg.capture` (type forced with `source=...`); other keywords override the config.

    - opencv: index, backend, width, height, fps, rotation_deg (defaults: capture.opencv, hardware.camera);
    - file: path, loop, fps, rotation_deg (defaults: capture.file, camera fps, no rotation);
    - relay: queue_size, rotation_deg, read_timeout_s (defaults: capture.relay, else
      ceil(capture.max_latency_s * fps), hardware.camera.stream_rotation_deg, capture.max_latency_s);
    - simulation: studio (a `studio.simulation.VirtualStudio`; created from `cfg` when missing).
    The source is not opened.
    """
    kw = dict(kw)
    kind = kw.pop("source", cfg.capture.source)
    cam = cfg.hardware.camera
    if kind == "opencv":
        o = cfg.capture.opencv
        return OpenCVSource(index=kw.get("index", o.get("index", 0)), backend=kw.get("backend", o.get("backend", "dshow")),
                            width=kw.get("width", cam.resolution_px[0]), height=kw.get("height", cam.resolution_px[1]),
                            fps=kw.get("fps", cam.fps),
                            rotation_deg=kw.get("rotation_deg", o.get("rotation_deg", cam.stream_rotation_deg)))
    if kind == "file":
        f = cfg.capture.file
        path = kw.get("path", f.get("path"))
        if not path:
            raise ValueError("File source without a path (capture.file.path or path=...)")
        from studio.config import project_path
        return FileSource(project_path(cfg, path), loop=kw.get("loop", f.get("loop", False)),
                          fps=kw.get("fps", f.get("fps", cam.fps)),
                          rotation_deg=kw.get("rotation_deg", f.get("rotation_deg", 0)))
    if kind == "relay":
        r = cfg.capture.relay
        size = kw.get("queue_size", r.get("queue_size", max(1, math.ceil(cfg.capture.max_latency_s * cam.fps))))
        return RelaySource(queue_size=int(size),
                           rotation_deg=kw.get("rotation_deg", r.get("rotation_deg", cam.stream_rotation_deg)),
                           read_timeout_s=kw.get("read_timeout_s", r.get("read_timeout_s", cfg.capture.max_latency_s)))
    if kind == "simulation":
        simulation = importlib.import_module("studio.simulation")
        studio = kw.get("studio")
        if studio is None:
            studio = simulation.VirtualStudio(cfg)
        return simulation.SimulatedSource(studio)
    raise ValueError(f"Unknown source: {kind!r}")
