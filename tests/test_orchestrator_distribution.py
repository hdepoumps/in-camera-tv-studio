"""Distributor: continuous broadcast, bounded queues, step mode."""
from __future__ import annotations

import threading
import time

import numpy as np

from studio.config import load_config
from studio.contracts import Frame, FrameSource
from studio.orchestrator.distribution import Distributor, Subscription


class CountingSource:
    def __init__(self, limit=None):
        self.i = 0
        self.limit = limit
        self.opened = 0
        self.closed = 0
        self.lock = threading.Lock()

    def open(self):
        self.opened += 1

    def read(self):
        with self.lock:
            if self.limit is not None and self.i >= self.limit:
                return None
            self.i += 1
            return Frame(image=np.full((4, 3, 3), self.i % 256, np.uint8), t=self.i / 25.0, index=self.i)

    def close(self):
        self.closed += 1


def test_subscription_is_a_frame_source():
    d = Distributor(CountingSource(), step_mode=True)
    assert isinstance(d.subscribe(), FrameSource)


def test_step_mode_read_triggers_capture_and_broadcasts():
    src = CountingSource()
    d = Distributor(src, load_config(use_local=False), step_mode=True)
    a, b = d.subscribe(), d.subscribe()
    f1 = a.read()
    assert f1.index == 1 and src.opened == 1
    assert len(b) == 1                      # the other subscriber got it too
    assert b.read().index == 1
    assert a.read().index == 2
    assert d.latest_frame().index == 2
    assert d._thread is None                # no thread in step mode
    d.stop()
    assert src.closed == 1


def test_continuous_mode_broadcasts_to_all():
    d = Distributor(CountingSource(limit=30), read_timeout_s=1.0, queue_size=100)
    a, b = d.subscribe(), d.subscribe()
    d.start()
    got_a = [a.read() for _ in range(30)]
    got_b = [b.read() for _ in range(30)]
    assert [f.index for f in got_a] == list(range(1, 31))
    assert [f.index for f in got_b] == list(range(1, 31))
    d.stop()
    assert a.read() is None   # closed after stop


def test_bounded_queue_drops_oldest():
    src = CountingSource(limit=10)
    d = Distributor(src, queue_size=3, read_timeout_s=0.5)
    s = d.subscribe()
    d.start()
    deadline = time.monotonic() + 2
    while d.frame_count < 10 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert [s.read().index for _ in range(3)] == [8, 9, 10]
    assert s.dropped == 7
    assert s.read() is None   # nothing more within the timeout
    d.stop()


def test_unsubscribe_and_flush():
    d = Distributor(CountingSource(), step_mode=True)
    s = d.subscribe()
    other = d.subscribe()
    s.read()
    s.read()
    assert other.flush() == 2 and len(other) == 0
    s.close()
    assert d.subscriber_count == 1
    assert s.read() is None


def test_queue_size_from_config():
    cfg = load_config(use_local=False)
    d = Distributor(CountingSource(), cfg)
    expected = max(2 * cfg.patterns.frames_per_pattern,
                   2 * int(np.ceil(cfg.hardware.camera.fps * cfg.capture.max_latency_s)))
    assert d.queue_size == expected
    assert d.read_timeout_s == cfg.capture.max_latency_s


def test_source_error_does_not_kill_the_thread():
    class Flaky(CountingSource):
        def read(self):
            if self.i == 0:
                self.i += 1
                raise OSError("cable")
            return super().read()

    d = Distributor(Flaky(limit=5), read_timeout_s=1.0, queue_size=10)
    s: Subscription = d.subscribe()
    d.start()
    assert s.read() is not None
    d.stop()
