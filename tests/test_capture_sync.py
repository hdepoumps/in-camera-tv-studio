"""wait_for_pattern with a fake source showing the patterns with a 5-frame latency (real ArUco codes)."""
from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from studio.capture import FileSource, PatternTimeoutError, RelaySource, pack_frame, wait_for_pattern
from studio.config import load_config
from studio.contracts import Frame
from studio.i18n import tr
from studio.image_io import write_image
from studio.patterns.layout import dictionary

LATENCY_FRAMES = 5


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def code_image(cfg, code_id):
    """Small camera image: code `code_id` on a light background, or a black image without code when None."""
    if code_id is None:
        return np.full((240, 200, 3), 6, np.uint8)
    img = np.full((240, 200, 3), 200, np.uint8)
    m = cv2.aruco.generateImageMarker(dictionary(cfg.patterns.codes.dictionary), code_id, 120, borderBits=1)
    img[60:180, 40:160] = m[..., None]
    return img


class FakeSource:
    """Shows the requested pattern `LATENCY_FRAMES` frames late; frame clock index / fps."""

    def __init__(self, cfg, shown):
        self.cfg = cfg
        self.fps = cfg.hardware.camera.fps
        self.history: list = []
        self.shown = shown
        self.cache: dict = {}

    def show(self, pattern_id):
        self.shown = pattern_id

    def open(self):
        pass

    def close(self):
        pass

    def read(self):
        i = len(self.history)
        self.history.append(self.shown)
        seen = self.history[max(0, i - LATENCY_FRAMES)]
        if seen not in self.cache:
            self.cache[seen] = code_image(self.cfg, seen)
        return Frame(image=self.cache[seen], t=i / self.fps, index=i)


def test_five_frame_latency(cfg):
    src = FakeSource(cfg, shown=2)
    for _ in range(10):
        src.read()
    src.show(3)
    i_show = len(src.history)
    frames = wait_for_pattern(src, 3, cfg)
    assert len(frames) == cfg.patterns.frames_per_pattern
    t_seen = (i_show + LATENCY_FRAMES) / src.fps
    assert frames[0].t >= t_seen + cfg.patterns.settle_time_s - 1e-9
    assert frames[0].t < t_seen + cfg.patterns.settle_time_s + 1.5 / src.fps
    assert all(src.history[max(0, f.index - LATENCY_FRAMES)] == 3 for f in frames)
    assert [f.index for f in frames] == list(range(frames[0].index, frames[0].index + len(frames)))


def test_frame_count_parameter(cfg):
    src = FakeSource(cfg, shown=7)
    assert len(wait_for_pattern(src, 7, cfg, n_frames=3)) == 3
    with pytest.raises(ValueError):
        wait_for_pattern(src, 7, cfg, n_frames=0)


def test_timeout_pattern_never_seen(cfg):
    src = FakeSource(cfg, shown=2)
    with pytest.raises(TimeoutError, match="Pattern 4") as info:
        wait_for_pattern(src, 4, cfg)
    delay = cfg.capture.max_latency_s + cfg.patterns.settle_time_s + cfg.patterns.frames_per_pattern / src.fps
    assert len(src.history) == pytest.approx(delay * src.fps, abs=2)   # counted on the frame clock
    err = info.value
    assert isinstance(err, PatternTimeoutError) and err.reason == "not_seen" and err.pattern_id == 4
    assert err.instruction.level == "alert" and err.instruction.params == {"id": 4, "name": "4"}
    assert "4" in tr(err.instruction.text, "fr", **err.instruction.params)
    assert tr(err.instruction.text, "fr", **err.instruction.params) != err.instruction.text.format(id=4, name="4")


def test_timeout_silent_source(cfg):
    class Silent:
        def open(self): pass
        def close(self): pass
        def read(self): return None

    with pytest.raises(TimeoutError) as info:
        wait_for_pattern(Silent(), 1, cfg, timeout=0.1)
    assert info.value.reason == "no_frames"


def test_timeout_ended_source(cfg, tmp_path):
    write_image(tmp_path / "a.png", code_image(cfg, 1))
    src = FileSource(tmp_path, fps=cfg.hardware.camera.fps)
    src.open()
    with pytest.raises(TimeoutError) as info:
        wait_for_pattern(src, 5, cfg)
    assert info.value.reason == "source_ended"


def test_black_without_code(cfg):
    src = FakeSource(cfg, shown=11)
    for _ in range(3):
        src.read()
    src.show(None)   # black screen: code unreadable
    i_show = len(src.history)
    with pytest.raises(TimeoutError):
        wait_for_pattern(FakeSource(cfg, shown=None), 12, cfg, timeout=1.0)   # code required by default
    frames = wait_for_pattern(src, 12, cfg, code_required=False)
    assert len(frames) == cfg.patterns.frames_per_pattern
    assert all(src.history[max(0, f.index - LATENCY_FRAMES)] is None for f in frames)
    assert frames[0].t >= (i_show + LATENCY_FRAMES) / src.fps + cfg.patterns.settle_time_s - 1e-9


def test_black_with_readable_code(cfg):
    src = FakeSource(cfg, shown=11)
    src.show(12)
    frames = wait_for_pattern(src, 12, cfg, code_required=False)
    assert all(src.history[max(0, f.index - LATENCY_FRAMES)] == 12 for f in frames)


def test_late_frame_restarts_the_wait(cfg):
    """An old code seen again after the start restarts the settle time."""
    fps = cfg.hardware.camera.fps
    seq = [2] * 3 + [3] * 2 + [2] + [3] * 40
    images = {k: code_image(cfg, k) for k in (2, 3)}

    class Source:
        def __init__(self):
            self.i = 0

        def open(self): pass
        def close(self): pass

        def read(self):
            k = seq[self.i]
            fr = Frame(image=images[k], t=self.i / fps, index=self.i)
            self.i += 1
            return fr

    frames = wait_for_pattern(Source(), 3, cfg)
    assert frames[0].t >= 6 / fps + cfg.patterns.settle_time_s - 1e-9


def test_relay_with_backlog_in_queue(cfg):
    """Relay queue full of old frames: they are dropped and the pattern is found in time."""
    fps = cfg.hardware.camera.fps
    size = int(np.ceil(cfg.capture.max_latency_s * fps))
    step_ms = int(round(1000 / fps))
    flushed = threading.Event()

    class Relay(RelaySource):
        def flush(self):
            n = super().flush()
            flushed.set()
            return n

    src = Relay(queue_size=size, read_timeout_s=1.0)
    for i in range(size):   # backlog: old pattern 2
        src.receive(pack_frame(i, i * step_ms, code_image(cfg, 2), 95))

    def producer():
        flushed.wait(5)
        for k in range(60):
            i = size + k
            src.receive(pack_frame(i, i * step_ms, code_image(cfg, 2 if k < LATENCY_FRAMES else 3), 95))
            threading.Event().wait(0.003)

    th = threading.Thread(target=producer)
    th.start()
    frames = wait_for_pattern(src, 3, cfg)
    th.join(5)
    assert len(frames) == cfg.patterns.frames_per_pattern
    assert min(f.index for f in frames) >= size + LATENCY_FRAMES


def test_custom_code_reader(cfg):
    """A code reader can be injected (for example codes already read by the relay)."""
    codes = [1] * 4 + [None, 2, 2, 2] + [2] * 30
    fps = cfg.hardware.camera.fps
    blank = np.zeros((4, 4, 3), np.uint8)

    class Source:
        def __init__(self):
            self.i = 0

        def open(self): pass
        def close(self): pass

        def read(self):
            fr = Frame(image=blank, t=self.i / fps, index=self.i)
            self.i += 1
            return fr

    frames = wait_for_pattern(Source(), 2, cfg, n_frames=2, code_reader=lambda img, s=iter(codes): next(s))
    assert len(frames) == 2 and frames[0].t >= 5 / fps + cfg.patterns.settle_time_s - 1e-9
