"""Frame distribution: the source is read once, every consumer gets the frames (ARCHITECTURE.md §3).

Two modes:
- continuous: a thread reads the source non-stop and pushes each `Frame` into the bounded queue of every
  subscriber (the oldest frame is dropped when a queue is full);
- step mode (simulator, no real clock): no thread; `Subscription.read()` triggers the capture of one frame,
  which is also broadcast to the other subscribers.

A `Subscription` implements the `FrameSource` protocol (open / read / close): it can be passed as is to
`studio.capture.wait_for_pattern`.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import Optional

from studio.contracts import Config, Frame, FrameSource

log = logging.getLogger(__name__)

# Fallbacks when no Config is given (library use without configuration).
DEFAULT_QUEUE_SIZE = 64
DEFAULT_READ_TIMEOUT_S = 2.0
DEFAULT_IDLE_WAIT_S = 0.01


class Subscription:
    """Bounded queue of one consumer. Implements `FrameSource`."""

    def __init__(self, distributor: "Distributor", size: int, timeout_s: float):
        self._dist = distributor
        self._queue: deque[Frame] = deque(maxlen=max(1, int(size)))
        self._cond = threading.Condition()
        self._closed = False
        self.timeout_s = timeout_s
        self.dropped = 0   # frames lost because the queue was full

    # -- distributor side ---------------------------------------------------
    def _push(self, frame: Frame) -> None:
        with self._cond:
            if self._closed:
                return
            if len(self._queue) == self._queue.maxlen:
                self.dropped += 1
            self._queue.append(frame)
            self._cond.notify_all()

    def _shutdown(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    # -- FrameSource protocol -----------------------------------------------
    def open(self) -> None:
        self._dist.start()

    def read(self) -> Optional[Frame]:
        """Next (oldest queued) frame; None if nothing arrives within `timeout_s` or if closed."""
        if self._dist.step_mode:
            with self._cond:
                if self._queue:
                    return self._queue.popleft()
                if self._closed:
                    return None
            self._dist.capture()
            with self._cond:
                return self._queue.popleft() if self._queue else None
        with self._cond:
            self._cond.wait_for(lambda: bool(self._queue) or self._closed, timeout=self.timeout_s)
            return self._queue.popleft() if self._queue else None

    def close(self) -> None:
        self._shutdown()
        self._dist.unsubscribe(self)

    @property
    def closed(self) -> bool:
        return self._closed

    # -- helpers ------------------------------------------------------------
    def flush(self) -> int:
        """Drop pending frames (before waiting for a new pattern); returns how many were dropped."""
        with self._cond:
            n = len(self._queue)
            self._queue.clear()
            return n

    def __len__(self) -> int:
        return len(self._queue)

    def __enter__(self) -> "Subscription":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Distributor:
    """Reads `source` (once) and broadcasts every frame to all subscribers."""

    def __init__(self, source: FrameSource, cfg: Optional[Config] = None, *, step_mode: bool = False,
                 queue_size: Optional[int] = None, read_timeout_s: Optional[float] = None,
                 rate_fps: Optional[float] = None):
        """
        queue_size: default max(2 × patterns.frames_per_pattern, 2 × fps × capture.max_latency_s).
        read_timeout_s: maximum wait of `Subscription.read()` (default capture.max_latency_s).
        rate_fps: in continuous mode, caps the read rate (a simulated source answers instantly).
        """
        self.source = source
        self.cfg = cfg
        self.step_mode = step_mode
        if queue_size is None:
            if cfg is not None:
                fps = cfg.hardware.camera.fps
                queue_size = max(2 * cfg.patterns.frames_per_pattern, 2 * math.ceil(fps * cfg.capture.max_latency_s))
            else:
                queue_size = DEFAULT_QUEUE_SIZE
        self.queue_size = int(queue_size)
        if read_timeout_s is None:
            read_timeout_s = cfg.capture.max_latency_s if cfg is not None else DEFAULT_READ_TIMEOUT_S
        self.read_timeout_s = float(read_timeout_s)
        self.rate_fps = rate_fps
        self._subs: list[Subscription] = []
        self._lock = threading.Lock()          # subscriber list, latest frame
        self._source_lock = threading.Lock()   # one source read at a time
        self._latest: Optional[Frame] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._opened = False
        self.frame_count = 0
        self.error: Optional[str] = None

    # -- life cycle ---------------------------------------------------------
    def start(self) -> "Distributor":
        with self._source_lock:
            if not self._opened:
                self.source.open()
                self._opened = True
        if not self.step_mode and (self._thread is None or not self._thread.is_alive()):
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="frame-distributor", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.read_timeout_s + 0.5))
            self._thread = None
        with self._lock:
            subs = list(self._subs)
        for s in subs:
            s._shutdown()
        with self._source_lock:
            if self._opened:
                try:
                    self.source.close()
                finally:
                    self._opened = False

    @property
    def running(self) -> bool:
        return self._opened and (self.step_mode or (self._thread is not None and self._thread.is_alive()))

    def __enter__(self) -> "Distributor":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- subscribers --------------------------------------------------------
    def subscribe(self, size: Optional[int] = None) -> Subscription:
        s = Subscription(self, size or self.queue_size, self.read_timeout_s)
        with self._lock:
            self._subs.append(s)
        return s

    def unsubscribe(self, subscription: Subscription) -> None:
        with self._lock:
            if subscription in self._subs:
                self._subs.remove(subscription)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def latest_frame(self) -> Optional[Frame]:
        with self._lock:
            return self._latest

    # -- reading ------------------------------------------------------------
    def _broadcast(self, frame: Frame) -> None:
        with self._lock:
            self._latest = frame
            self.frame_count += 1
            subs = list(self._subs)
        for s in subs:
            s._push(frame)

    def capture(self) -> Optional[Frame]:
        """Read ONE frame from the source and broadcast it (step mode; also usable to prime)."""
        if not self._opened:
            self.start()
        with self._source_lock:
            frame = self.source.read()
        if frame is not None:
            self._broadcast(frame)
        return frame

    def _loop(self) -> None:
        period = 1.0 / self.rate_fps if self.rate_fps else 0.0
        idle_wait = period or (1.0 / self.cfg.hardware.camera.fps if self.cfg is not None else DEFAULT_IDLE_WAIT_S)
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                with self._source_lock:
                    frame = self.source.read()
            except Exception as exc:  # a real source can raise (cable, network): keep going
                self.error = f"{type(exc).__name__}: {exc}"
                log.warning("Cannot read the source: %s", self.error)
                self._stop.wait(idle_wait)
                continue
            if frame is None:
                self._stop.wait(idle_wait)
                continue
            self.error = None
            self._broadcast(frame)
            if period:
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
                else:
                    next_t = time.monotonic()
