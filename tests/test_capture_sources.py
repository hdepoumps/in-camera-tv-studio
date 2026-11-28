"""Frame sources: relay, file, OpenCV (camera replaced by a fake VideoCapture), factory."""
from __future__ import annotations

import math
import sys
import threading
import types

import cv2
import numpy as np
import pytest

from studio.capture import (FileSource, FrameSource, OpenCVSource, RelaySource, create_source, pack_frame, rotate,
                            unpack_header)
from studio.capture import sources as sources_module
from studio.config import load_config
from studio.image_io import write_image


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def make_image(width=64, height=48, seed=0):
    """Smooth image (JPEG-friendly) with a red top-left corner."""
    y, x = np.mgrid[0:height, 0:width]
    img = np.stack([x * 255 / width, y * 255 / height, np.full_like(x, 60 + seed)], -1).astype(np.uint8)
    img[:8, :8] = (255, 0, 0)
    return img




# ---------------------------------------------------------------------------
# Relay
# ---------------------------------------------------------------------------

def test_relay_round_trip():
    src = RelaySource(queue_size=4, read_timeout_s=0.05)
    assert isinstance(src, FrameSource)
    src.open()
    img = make_image()
    msg = pack_frame(17, 123456, img, 95)
    assert unpack_header(msg)[:2] == (17, 123456)
    assert msg[:8] == (17).to_bytes(4, "little") + (123456).to_bytes(4, "little")
    assert src.receive(msg)
    fr = src.read()
    assert fr.index == 17 and fr.t == pytest.approx(123.456)
    assert fr.image.shape == img.shape and fr.image.dtype == np.uint8
    assert np.abs(fr.image.astype(int) - img.astype(int)).mean() < 3
    assert tuple(fr.image[2, 2]) == pytest.approx((255, 0, 0), abs=20)   # RGB, not BGR
    assert src.read() is None   # empty queue -> None after the timeout


def test_relay_bounded_queue_and_corrupted_jpeg():
    src = RelaySource(queue_size=2, read_timeout_s=0.02)
    for i in range(3):
        src.receive(pack_frame(i, 1000 * i, make_image(seed=i), 90))
    assert src.dropped == 1 and len(src) == 2
    assert [src.read().index, src.read().index] == [1, 2]
    src.receive((5).to_bytes(4, "little") + (0).to_bytes(4, "little") + b"not a jpeg")
    assert src.read() is None and src.undecodable == 1
    with pytest.raises(ValueError):
        src.receive(b"\x00" * 8)
    src.receive(pack_frame(9, 0, make_image(), 90))
    assert src.flush() == 1 and src.read(timeout=0.01) is None


def test_relay_default_construction():
    src = RelaySource()
    assert src._queue.maxlen >= 1
    assert src.receive(pack_frame(1, 40, make_image(), 90)) and src.read(timeout=0.5).index == 1


def test_relay_clock_wrap_and_rotation():
    src = RelaySource(queue_size=4, rotation_deg=90, read_timeout_s=0.02)
    src.receive(pack_frame(0, 2 ** 32 - 500, make_image(), 95))
    src.receive(pack_frame(1, 500, make_image(), 95))
    a, b = src.read(), src.read()
    assert b.t - a.t == pytest.approx(1.0)
    assert a.image.shape == (64, 48, 3)   # landscape 64x48 -> portrait 48x64
    assert tuple(a.image[2, -3]) == pytest.approx((255, 0, 0), abs=20)   # top-left -> top-right (clockwise)


def test_relay_threads_and_close():
    src = RelaySource(queue_size=64, read_timeout_s=1.0)
    got = []

    def reader():
        while True:
            fr = src.read(timeout=0.5)
            if fr is None:
                return
            got.append(fr.index)

    th = threading.Thread(target=reader)
    th.start()
    for i in range(20):
        src.receive(pack_frame(i, 40 * i, make_image(), 80))
    th.join(timeout=5)
    assert got == list(range(20))
    src.close()
    assert not src.receive(pack_frame(99, 0, make_image(), 80))
    assert src.read(timeout=1.0) is None


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------

def test_file_folder(tmp_path):
    for i in (1, 2, 10):
        write_image(tmp_path / f"img{i}.png", make_image(seed=i))
    (tmp_path / "notes.txt").write_text("ignored")
    src = FileSource(tmp_path, fps=25)
    assert isinstance(src, FrameSource)
    src.open()
    frames = [src.read() for _ in range(3)]
    assert [int(f.image[20, 20, 2]) for f in frames] == [61, 62, 70]   # natural order 1, 2, 10
    assert [f.index for f in frames] == [0, 1, 2]
    assert [f.t for f in frames] == pytest.approx([0, 0.04, 0.08])
    assert tuple(frames[0].image[2, 2]) == (255, 0, 0)   # RGB
    assert src.read() is None and src.finished
    src.close()

    looped = FileSource(tmp_path, loop=True, fps=25)
    looped.open()
    frames = [looped.read() for _ in range(5)]
    assert [int(f.image[20, 20, 2]) for f in frames] == [61, 62, 70, 61, 62] and frames[-1].index == 4
    looped.close()


def test_file_video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG video writing unavailable")
    for i in range(4):
        writer.write(cv2.cvtColor(make_image(seed=i * 30), cv2.COLOR_RGB2BGR))
    writer.release()
    with FileSource(path) as src:
        frames = []
        while (fr := src.read()) is not None:
            frames.append(fr)
    assert len(frames) == 4 and frames[0].image.shape == (48, 64, 3)
    assert frames[1].t == pytest.approx(0.1)
    assert tuple(frames[0].image[2, 2]) == pytest.approx((255, 0, 0), abs=30)
    with FileSource(path, loop=True) as src:
        blues = [int(src.read().image[20, 20, 2]) for _ in range(6)]
    assert blues[4:] == pytest.approx(blues[:2], abs=3) and not src.finished


def test_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        FileSource(tmp_path / "missing").open()


# ---------------------------------------------------------------------------
# OpenCV (fake camera)
# ---------------------------------------------------------------------------

class FakeCapture:
    """Camera that can only deliver 192x108 landscape, in BGR."""
    instances: list["FakeCapture"] = []

    def __init__(self, index, api):
        self.index, self.api = index, api
        self.size = (64, 36)
        self.requests: list[tuple[float, float]] = []
        self.opened = True
        self._w = 0.0
        FakeCapture.instances.append(self)

    def isOpened(self):
        return self.opened

    def set(self, prop, val):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self._w = val
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.requests.append((self._w, val))
            if (self._w, val) == (192, 108):
                self.size = (192, 108)
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.size[0], cv2.CAP_PROP_FRAME_HEIGHT: self.size[1]}.get(prop, 0)

    def read(self):
        img = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        img[:4, :4] = (0, 0, 255)   # red in BGR
        return True, img

    def release(self):
        self.opened = False


def test_opencv_source(monkeypatch):
    FakeCapture.instances.clear()
    monkeypatch.setattr(sources_module.cv2, "VideoCapture", FakeCapture)
    src = OpenCVSource(index=2, backend="msmf", width=108, height=192, fps=25, rotation_deg=90)
    assert isinstance(src, FrameSource)
    src.open()
    cap = FakeCapture.instances[-1]
    assert cap.index == 2 and cap.api == cv2.CAP_MSMF
    assert cap.requests == [(108, 192), (192, 108)]   # portrait requested first, then landscape
    assert src.actual_resolution == (192, 108)
    a, b = src.read(), src.read()
    assert a.image.shape == (192, 108, 3)
    assert tuple(a.image[1, -2]) == (255, 0, 0)   # RGB, rotated clockwise
    assert (a.index, b.index) == (0, 1) and b.t >= a.t
    src.close()
    assert not cap.opened
    with pytest.raises(ValueError):
        OpenCVSource(backend="v4l")
    with pytest.raises(ValueError):
        OpenCVSource(rotation_deg=45)


def test_opencv_source_portrait_accepted(monkeypatch):
    class PortraitCapture(FakeCapture):
        def set(self, prop, val):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self._w = val
            elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                self.requests.append((self._w, val))
                self.size = (int(self._w), int(val))
            return True

    FakeCapture.instances.clear()
    monkeypatch.setattr(sources_module.cv2, "VideoCapture", PortraitCapture)
    src = OpenCVSource(index=0, backend="dshow", width=108, height=192)
    src.open()
    assert FakeCapture.instances[-1].requests == [(108, 192)] and FakeCapture.instances[-1].api == cv2.CAP_DSHOW
    assert src.read().image.shape == (192, 108, 3)


def test_rotate():
    img = np.arange(6, dtype=np.uint8).reshape(2, 3)
    assert rotate(img, 0) is img
    assert rotate(img, 90).shape == (3, 2) and rotate(img, 90)[0, 1] == 0
    assert np.array_equal(rotate(img, 270), rotate(img, -90))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def test_create_source(cfg, tmp_path):
    r = create_source(cfg, source="relay")
    assert isinstance(r, RelaySource)
    assert r._queue.maxlen == math.ceil(cfg.capture.max_latency_s * cfg.hardware.camera.fps)
    assert r.rotation_deg == cfg.hardware.camera.stream_rotation_deg
    o = create_source(cfg, source="opencv", index=3)
    assert isinstance(o, OpenCVSource) and o.index == 3 and o.backend == cfg.capture.opencv["backend"]
    assert (o.width, o.height) == tuple(cfg.hardware.camera.resolution_px)
    assert o.rotation_deg == cfg.hardware.camera.stream_rotation_deg
    write_image(tmp_path / "a.png", make_image())
    f = create_source(cfg, source="file", path=str(tmp_path))
    assert isinstance(f, FileSource)
    f.open()
    assert f.read().image.shape == (48, 64, 3)
    with pytest.raises(ValueError):
        create_source(cfg, source="file")
    with pytest.raises(ValueError):
        create_source(cfg, source="other")


def test_create_simulation_source(cfg, monkeypatch):
    """Simulation: lazy import of studio.simulation (replaced here by a fake module)."""
    class FakeStudio:
        def __init__(self, cfg):
            self.cfg = cfg

    class FakeSimulatedSource:
        def __init__(self, studio):
            self.studio = studio

        def open(self): pass
        def read(self): return None
        def close(self): pass

    fake = types.SimpleNamespace(VirtualStudio=FakeStudio, SimulatedSource=FakeSimulatedSource)
    monkeypatch.setitem(sys.modules, "studio.simulation", fake)
    given = FakeStudio(cfg)
    s = create_source(cfg, source="simulation", studio=given)
    assert isinstance(s, FakeSimulatedSource) and s.studio is given
    s2 = create_source(cfg, source="simulation")
    assert isinstance(s2.studio, FakeStudio) and s2.studio.cfg is cfg
