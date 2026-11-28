"""Stream robustness: refused relay stream, camera reopening, relay clock restarts, measured frame rate."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from websockets.sync.server import serve

from relay.relay import Relay
from studio.capture import PatternTimeoutError, RelaySource, pack_frame, wait_for_pattern
from studio.config import load_config
from studio.contracts import Frame

from test_relay_end_to_end import FakeSource, free_port, wait_for


@pytest.fixture
def cfg():
    return load_config(use_local=False, overrides={"capture": {"relay": {"reconnect_min_s": 0.05,
                                                                         "reconnect_max_s": 0.2}}})


class RefusingServer:
    """Accepts the WebSocket, then closes /ws/stream with the "not a relay source" code (like app.py)."""

    def __init__(self, port: int, code: int):
        self.connections = {"/ws/stream": 0, "/ws/relay": 0}
        self.code = code
        self.srv = serve(self._handler, "127.0.0.1", port, max_size=None, compression=None)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def _handler(self, conn):
        path = conn.request.path
        self.connections[path] = self.connections.get(path, 0) + 1
        if path == "/ws/stream":
            conn.close(code=self.code, reason='capture.source is "simulation", not "relay"')
            return
        for _ in conn:
            pass

    def stop(self):
        self.srv.shutdown()
        self.thread.join(timeout=5)


def test_refused_stream_stops_the_relay_instead_of_looping(cfg, caplog):
    port = free_port()
    server = RefusingServer(port, 4003)
    relay = Relay(f"http://127.0.0.1:{port}", cfg, source=FakeSource(), fps=50, code_reader=False)
    stats = {}
    thread = threading.Thread(target=lambda: stats.update(relay.run(max_duration_s=10)), daemon=True)
    try:
        with caplog.at_level("ERROR"):
            thread.start()
            thread.join(timeout=8)
        assert not thread.is_alive(), "the relay must stop when the main PC refuses the stream"
        assert stats["refused"] and "relay" in stats["refused"]
        assert server.connections["/ws/stream"] <= 2, server.connections   # was ~25 per second
        assert any("refuses" in r.getMessage() for r in caplog.records if r.levelname == "ERROR")
    finally:
        relay.stop()
        server.stop()


def test_lost_connection_backs_off(cfg):
    """A server that accepts then drops the connection (other code): reconnections are spaced, not immediate."""
    port = free_port()
    server = RefusingServer(port, 1011)
    relay = Relay(f"http://127.0.0.1:{port}", cfg, source=FakeSource(), fps=50, code_reader=False)
    thread = threading.Thread(target=lambda: relay.run(max_duration_s=1.5), daemon=True)
    thread.start()
    thread.join(timeout=8)
    server.stop()
    # backoff 0.05 -> 0.1 -> 0.2 (cap): at most ~10 connections in 1.5 s (was ~37)
    assert server.connections["/ws/stream"] <= 12, server.connections


class DroppingCamera(FakeSource):
    """Delivers frames, then nothing until it is reopened (UVC device dropped and came back)."""

    def __init__(self, good_frames: int):
        super().__init__()
        self.good = good_frames
        self.opens = 0

    def open(self):
        super().open()
        self.opens += 1
        self.left = self.good

    def read(self):
        if self.left <= 0:
            return None
        self.left -= 1
        return super().read()


def test_relay_reopens_the_camera_after_failed_reads(cfg):
    cfg = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={
        "relay": {**cfg.capture.relay, "reopen_after_failed_reads": 5}})})
    port = free_port()
    camera = DroppingCamera(good_frames=3)
    relay = Relay(f"http://127.0.0.1:{port}", cfg, source=camera, fps=100, code_reader=False)
    stats = relay.run(max_duration_s=1.0)
    assert camera.opens >= 3 and stats["reopens"] >= 2
    assert stats["frames"] >= 6        # frames again after each reopening


def test_relay_source_new_epoch_when_the_relay_restarts():
    src = RelaySource(queue_size=100)
    img = np.zeros((4, 4, 3), np.uint8)
    for i, ms in enumerate([0, 40, 80, 120, 5000, 5040]):
        src.receive(pack_frame(i, ms, img, 90))
    for i, ms in enumerate([0, 40]):          # relay restarted: its clock starts again from 0
        src.receive(pack_frame(i, ms, img, 90))
    ts = [src.read(timeout=0.1).t for _ in range(8)]
    assert all(b > a for a, b in zip(ts, ts[1:])), ts
    assert ts[6] == pytest.approx(5.08) and src.epochs == 1
    # a real 2**32 ms wrap is still a wrap, not an epoch
    src2 = RelaySource(queue_size=10)
    src2.receive(pack_frame(0, 2 ** 32 - 40, img, 90))
    src2.receive(pack_frame(1, 0, img, 90))
    a, b = src2.read(timeout=0.1).t, src2.read(timeout=0.1).t
    assert b - a == pytest.approx(0.04) and src2.epochs == 0


def test_relay_source_measures_the_frame_rate():
    src = RelaySource(queue_size=200)
    img = np.zeros((4, 4, 3), np.uint8)
    assert src.measured_fps is None
    for i in range(60):
        src.receive(pack_frame(i, round(i * 1000 / 24), img, 90))
    assert src.measured_fps == pytest.approx(24.0, rel=0.01)


class ClockResetSource:
    """Frames that never show the pattern; the clock jumps back to 0 after `reset_after` frames (relay restart)."""

    def __init__(self, reset_after: int, fps: float = 25.0):
        self.i = 0
        self.reset_after = reset_after
        self.fps = fps

    def read(self):
        self.i += 1
        k = self.i if self.i <= self.reset_after else self.i - self.reset_after
        time.sleep(0.002)
        return Frame(image=np.zeros((4, 4, 3), np.uint8), t=k / self.fps, index=self.i)


def test_wait_ends_although_the_frame_clock_goes_back(cfg):
    """Before: a clock reset during a wait made it endless (frame.t - t_ref never reached the timeout)."""
    src = ClockResetSource(reset_after=40)
    t0 = time.monotonic()
    with pytest.raises(PatternTimeoutError) as e:
        wait_for_pattern(src, 5, cfg, code_reader=lambda image: 1, flush=False)
    assert e.value.reason == "not_seen"
    assert time.monotonic() - t0 < 10.0
    delay = cfg.capture.max_latency_s + cfg.patterns.settle_time_s + cfg.patterns.frames_per_pattern / 25.0
    assert src.i <= int(delay * 25) + 3     # frame clock still counts frame periods across the reset
