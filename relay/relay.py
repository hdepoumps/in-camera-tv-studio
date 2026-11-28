"""Laptop relay: UVC capture of the camera, analysis before compression, sending to the main PC.

Threads:
- main: capture (paced at `fps`) -> JPEG -> /ws/stream; one frame in `analyze_every` goes to the analysis;
  after `reopen_after_failed_reads` failed reads in a row (USB drop of the camera) the capture is released and
  opened again; the delivered frame rate is measured on the frame timestamps and sent in `relay.hello`
  (`measured_fps`); the relay stops when the main PC refuses the stream (logged as an ERROR);
- analysis: `relay.local_analysis.analyze_frame` on the RAW image -> `relay.analysis` on /ws/relay
  (queue of 1: if the analysis is slower than expected, analysis frames are skipped, never the capture);
- two WebSocket sender threads (`relay.sender.WSConnection`) with automatic reconnection;
- X5 folder watcher (with `--x5-folder`): each new complete burst is sent as POST /api/lighting/brackets.

Orientation: frames are sent AS THE CAMERA DELIVERS THEM (rotation `send_rotation_deg`, 0 by default): on the main
PC, `studio.capture.RelaySource` applies `capture.relay.rotation_deg` / `hardware.camera.stream_rotation_deg`
(clockwise). Never set both rotations. The local analysis works on these unrotated frames (flicker bands follow the
sensor rows; the ArUco code reads in any orientation).

Settings: `cfg.capture.relay` (free dict in config/studio.yaml; only `jpeg_quality` is there today) completed by the
`RelaySettings` defaults below; the command line has the last word.
"""
from __future__ import annotations

import inspect
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict

from studio.contracts import Config, Frame

log = logging.getLogger("relay")


class RelaySettings(BaseModel):
    """Relay settings (possible keys of `capture.relay` in config/studio.yaml or config/local.yaml)."""
    model_config = ConfigDict(extra="ignore")

    jpeg_quality: int = 95
    send_rotation_deg: int = 0               # clockwise rotation applied BEFORE sending (0: the main PC rotates)
    analyze_every: int = 5                   # one frame in N is analysed
    reconnect_min_s: float = 0.5
    reconnect_max_s: float = 10.0
    reconnect_stable_s: float = 2.0          # a connection up this long resets the reconnection backoff
    send_queue_max: int = 2                  # frames waiting to be sent beyond which the oldest is dropped
    reopen_after_failed_reads: int = 25      # failed camera reads in a row before the capture is reopened
    fps_window: int = 50                     # frames used to measure the delivered frame rate
    fps_report_change: float = 0.02          # a new relay.hello is sent when the measured rate moves by this much
    ws_open_timeout_s: float = 5.0
    # local analysis
    analysis_downscale: int = 1              # downscale factor before the indicators (1 = none)
    flicker_min_cycles: float = 1.5          # cycles per frame
    flicker_max_cycles: float = 60.0
    moire_cutoff_nyquist: float = 0.5
    clip_high: int = 250
    clip_low: int = 5
    # X5 folder
    x5_poll_s: float = 2.0
    x5_stable_s: float = 3.0                 # a file unmodified for this long is considered complete
    x5_retry_max_s: float = 60.0             # maximum wait between two attempts to send a burst
    http_timeout_s: float = 60.0


def relay_settings(cfg: Optional[Config]) -> RelaySettings:
    raw = dict(cfg.capture.relay) if cfg is not None else {}
    return RelaySettings.model_validate(raw)


BACKENDS = {"dshow": "CAP_DSHOW", "msmf": "CAP_MSMF", "any": "CAP_ANY", "v4l2": "CAP_V4L2"}
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class LocalCapture:
    """Small OpenCV capture fallback (used when `studio.capture.OpenCVSource` is unavailable).

    Applies `rotation_deg` clockwise (90 = cv2.ROTATE_90_CLOCKWISE), like `studio.capture`.
    """

    def __init__(self, cfg: Config, index: int | str = 0, backend: str = "dshow", rotation_deg: int = 0):
        self.cfg = cfg
        self.index = index
        self.backend = backend
        self.rotation = int(rotation_deg) % 360
        self._cap: Any = None
        self._n = 0

    def open(self) -> None:
        api = getattr(cv2, BACKENDS.get(str(self.backend).lower(), "CAP_ANY"), cv2.CAP_ANY)
        self._cap = cv2.VideoCapture(self.index, api)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.index} (backend {self.backend})")
        w, h = self.cfg.hardware.camera.resolution_px
        if int(self.cfg.hardware.camera.stream_rotation_deg) % 180 == 90:   # the camera delivers landscape
            w, h = h, w
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self._cap.set(cv2.CAP_PROP_FPS, float(self.cfg.hardware.camera.fps))

    def read(self) -> Optional[Frame]:
        if self._cap is None:
            return None
        ok, img = self._cap.read()
        if not ok or img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.rotation in ROTATIONS:
            img = cv2.rotate(img, ROTATIONS[self.rotation])
        self._n += 1
        return Frame(image=img, t=time.monotonic(), index=self._n - 1)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def create_capture(cfg: Config, camera: int | str, backend: str, rotation_deg: int = 0):
    """`studio.capture.OpenCVSource` when available (its keyword arguments are matched by name among
    cfg / index / backend / width / height / fps / rotation_deg), else `LocalCapture`."""
    try:
        from studio.capture import OpenCVSource
        params = inspect.signature(OpenCVSource).parameters
        w, h = cfg.hardware.camera.resolution_px
        offered = {"cfg": cfg, "index": camera, "camera": camera, "device": camera, "backend": backend,
                   "width": int(w), "height": int(h), "fps": float(cfg.hardware.camera.fps),
                   "rotation_deg": int(rotation_deg)}
        kwargs = {k: v for k, v in offered.items() if k in params}
        missing = [n for n, prm in params.items() if prm.default is inspect.Parameter.empty
                   and prm.kind in (prm.POSITIONAL_OR_KEYWORD, prm.KEYWORD_ONLY) and n not in kwargs]
        if missing:
            raise TypeError(f"unknown required arguments {missing}")
        source = OpenCVSource(**kwargs)
        log.info("Capture: studio.capture.OpenCVSource")
        return source
    except Exception as exc:   # module missing, being written, or another signature
        log.warning("studio.capture.OpenCVSource unavailable (%s): using the local fallback capture", exc)
        return LocalCapture(cfg, camera, backend, rotation_deg)


class X5Watcher:
    """Watches an X5 export folder and sends each new complete burst to the main PC."""

    def __init__(self, folder: str | Path, url: str, cfg: Config, settings: RelaySettings, client: Any = None):
        self.folder = Path(folder)
        self.url = url
        self.cfg = cfg
        self.p = settings
        self.client = client
        self.seen: set[Path] = set()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.sent_bursts: list[list[Path]] = []
        self.errors = 0
        self._wait_s = settings.x5_poll_s

    def list_files(self) -> list[Path]:
        from studio.lighting.insta360 import bracket_files
        try:
            return bracket_files(self.folder, self.cfg)
        except FileNotFoundError:
            return []

    def start(self, ignore_existing: bool = True) -> "X5Watcher":
        if ignore_existing:
            self.seen.update(self.list_files())
        self._thread = threading.Thread(target=self._run, name="x5-watcher", daemon=True)
        self._thread.start()
        return self

    def check(self) -> int:
        """One pass: send the complete, stable bursts. Returns the number of bursts sent."""
        import warnings

        from relay.sender import post_brackets
        from studio.lighting.insta360 import group_bursts

        new = [f for f in self.list_files() if f not in self.seen]
        if not new:
            return 0
        now = time.time()
        try:
            stable = all(now - f.stat().st_mtime >= self.p.x5_stable_s for f in new)
        except FileNotFoundError:
            return 0
        if not stable:
            return 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bursts = group_bursts(new, self.cfg)
        for w in caught:
            log.info("%s", w.message)
        n = 0
        for paths, times in bursts:
            post_brackets(self.url, paths, times, self.p.http_timeout_s, client=self.client)
            self.seen.update(paths)
            self.sent_bursts.append(list(paths))
            log.info("X5 burst sent: %d files", len(paths))
            n += 1
        self.seen.update(new)   # the rest (incomplete burst, single photo) is ignored
        return n

    def _run(self) -> None:
        while not self._stop.wait(self._wait_s):
            try:
                self.check()
                self._wait_s = self.p.x5_poll_s
            except Exception as exc:
                self.errors += 1
                self._wait_s = min(self._wait_s * 2.0, self.p.x5_retry_max_s)
                log.warning("Cannot send the X5 burst (%s), retrying in %.0f s", exc, self._wait_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class Relay:
    """Complete relay. `run()` blocks until `stop()` (or the given limits)."""

    def __init__(self, server: str, cfg: Optional[Config] = None, camera: Optional[int | str] = None,
                 backend: Optional[str] = None, quality: Optional[int] = None, fps: Optional[float] = None,
                 analyze_every: Optional[int] = None, x5_folder: Optional[str | Path] = None, source: Any = None,
                 code_reader: Any = None, http_client: Any = None):
        if cfg is None:
            from studio.config import load_config
            cfg = load_config()
        from relay.sender import WSConnection, server_urls

        self.cfg = cfg
        self.p = relay_settings(cfg)
        self.urls = server_urls(server)
        self.camera = camera if camera is not None else cfg.capture.opencv.get("index", 0)
        self.backend = backend if backend is not None else cfg.capture.opencv.get("backend", "dshow")
        self.quality = int(quality if quality is not None else self.p.jpeg_quality)
        self.fps = float(fps if fps is not None else cfg.hardware.camera.fps)
        self.analyze_every = max(1, int(analyze_every if analyze_every is not None else self.p.analyze_every))
        self.source = source
        self.code_reader = code_reader
        self.resolution = list(cfg.hardware.camera.resolution_px)
        self._stop = threading.Event()
        self._analysis_queue: queue.Queue = queue.Queue(maxsize=1)
        self.frames = 0
        self.analyses = 0
        self.skipped_analyses = 0
        self.reopens = 0
        self.measured_fps: Optional[float] = None
        self._reported_fps: Optional[float] = None
        self._frame_times: list[float] = []
        common = dict(backoff_min_s=self.p.reconnect_min_s, backoff_max_s=self.p.reconnect_max_s,
                      open_timeout_s=self.p.ws_open_timeout_s, stable_s=self.p.reconnect_stable_s)
        self.ws_stream = WSConnection(self.urls["stream"], queue_max=self.p.send_queue_max, name="stream", **common)
        self.ws_relay = WSConnection(self.urls["relay"], on_connect=lambda: [self.hello()],
                                     queue_max=max(8, self.p.send_queue_max), name="relay", **common)
        self.x5 = X5Watcher(x5_folder, self.urls["brackets"], cfg, self.p, http_client) if x5_folder else None

    def hello(self) -> str:
        """`relay.hello {camera, resolution, fps, measured_fps}` (sent on every connection of /ws/relay, and again
        when the delivered resolution or the measured frame rate changes)."""
        return json.dumps({"type": "relay.hello", "camera": str(self.camera), "resolution": self.resolution,
                           "fps": self.fps, "measured_fps": self.measured_fps})

    def _measure_fps(self, t: float) -> None:
        """Delivered frame rate from the frame timestamps (sliding window); new relay.hello when it changes."""
        times = self._frame_times
        times.append(float(t))
        if len(times) > self.p.fps_window:
            del times[0]
        if len(times) < self.p.fps_window:
            return
        span = times[-1] - times[0]
        if span <= 0:
            return
        self.measured_fps = (len(times) - 1) / span
        ref = self._reported_fps
        if ref is None or abs(self.measured_fps / ref - 1.0) > self.p.fps_report_change:
            self._reported_fps = self.measured_fps
            if abs(self.measured_fps / self.fps - 1.0) > self.cfg.capture.fps_tolerance:
                log.error("The camera delivers %.2f fps instead of %g: the video would play at the wrong speed",
                          self.measured_fps, self.fps)
            self.ws_relay.send(self.hello())

    def _reopen(self, source: Any) -> None:
        """Release and open the capture again (the UVC device dropped and came back)."""
        log.error("No frame from the camera for %d reads: reopening the capture", self.p.reopen_after_failed_reads)
        self.reopens += 1
        self._frame_times.clear()
        try:
            source.close()
        except Exception:
            pass
        try:
            source.open()
        except Exception as exc:
            log.error("Cannot reopen the camera (%s): retrying", exc)

    def _analysis_loop(self) -> None:
        from relay.local_analysis import analyze_frame

        while not self._stop.is_set():
            try:
                index, t, image = self._analysis_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                results = analyze_frame(image, self.cfg, self.p, self.code_reader)
            except Exception as exc:
                log.warning("Cannot analyse frame %d: %s", index, exc)
                continue
            self.ws_relay.send(json.dumps({"type": "relay.analysis", "index": int(index), "t": float(t),
                                           "results": results}))
            self.analyses += 1

    def stop(self) -> None:
        self._stop.set()

    def run(self, max_frames: Optional[int] = None, max_duration_s: Optional[float] = None) -> dict[str, Any]:
        from relay.sender import frame_packet

        source = self.source if self.source is not None else create_capture(self.cfg, self.camera, self.backend,
                                                                             self.p.send_rotation_deg)
        self.ws_stream.start()
        self.ws_relay.start()
        analysis_thread = threading.Thread(target=self._analysis_loop, name="analysis", daemon=True)
        analysis_thread.start()
        if self.x5 is not None:
            self.x5.start()
        period = 1.0 / self.fps if self.fps > 0 else 0.0
        start = time.monotonic()
        t0: Optional[float] = None
        failed_reads = 0
        try:
            source.open()
            while not self._stop.is_set():
                if self.ws_stream.refused:
                    log.error("Stream refused by the main PC: %s. Relay stopped.", self.ws_stream.refused)
                    break
                if max_duration_s is not None and time.monotonic() - start >= max_duration_s:
                    break
                if max_frames is not None and self.frames >= max_frames:
                    break
                tic = time.monotonic()
                try:
                    frame = source.read()
                except Exception as exc:   # a dropped device may raise instead of returning nothing
                    log.warning("Camera read failed: %s", exc)
                    frame = None
                if frame is None:
                    failed_reads += 1
                    if failed_reads >= self.p.reopen_after_failed_reads:
                        failed_reads = 0
                        self._reopen(source)
                    self._stop.wait(min(period, 0.05) if period else 0.01)
                    continue
                failed_reads = 0
                image = np.ascontiguousarray(frame.image)
                self._measure_fps(frame.t)
                if t0 is None:
                    t0 = frame.t
                    h, w = image.shape[:2]
                    if [w, h] != self.resolution:
                        self.resolution = [w, h]
                        if self.ws_relay.connected:
                            self.ws_relay.send(self.hello())
                t_rel = frame.t - t0
                self.ws_stream.send(frame_packet(image, frame.index, int(round(t_rel * 1000.0)), self.quality))
                if self.frames % self.analyze_every == 0:
                    try:
                        self._analysis_queue.put_nowait((frame.index, t_rel, image))
                    except queue.Full:
                        self.skipped_analyses += 1
                self.frames += 1
                remaining = period - (time.monotonic() - tic)
                if remaining > 0:
                    self._stop.wait(remaining)
        finally:
            try:
                source.close()
            except Exception:
                pass
            # let the last analysis and the last frames go out
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not self._analysis_queue.empty():
                time.sleep(0.02)
            self._stop.set()
            analysis_thread.join(timeout=2.0)
            for ws in (self.ws_stream, self.ws_relay):
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline and ws.connected and ws.pending:
                    time.sleep(0.02)
                ws.stop()
            if self.x5 is not None:
                self.x5.stop()
        return {"frames": self.frames, "analyses": self.analyses, "skipped_analyses": self.skipped_analyses,
                "stream_sent": self.ws_stream.sent, "stream_dropped": self.ws_stream.dropped,
                "stream_connections": self.ws_stream.connections, "relay_connections": self.ws_relay.connections,
                "reopens": self.reopens, "measured_fps": self.measured_fps, "refused": self.ws_stream.refused}
