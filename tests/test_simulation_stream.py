"""Virtual studio stream: latency, determinism, capture time, options, adapters."""
from __future__ import annotations

import asyncio
import time

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import Display, Frame, FrameSource
from studio.simulation import SimulatedDisplay, SimulatedSource, VirtualStudio, default_truth


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def studio(cfg):
    return VirtualStudio(cfg, seed=11)


def _flat(cfg, level):
    W, H = cfg.hardware.tv.resolution_px
    return np.full((H, W, 3), level, np.uint8)


def _panel_mask(studio, erosion=25):
    m = (studio.panel_coverage > 0.999) & (studio.occluder_alpha() < 1e-3)
    k = np.ones((2 * erosion + 1, 2 * erosion + 1), np.uint8)
    return cv2.erode(m.astype(np.uint8), k).astype(bool)


def _level(frame, mask):
    return float(frame.image[mask].mean())


def test_latency_in_frames(cfg, studio):
    studio.latency_frames = 2
    m = _panel_mask(studio)
    studio.show(_flat(cfg, 40), 10)
    for _ in range(3):
        studio.capture()
    assert studio.visible_pattern_id == 10
    dark = _level(studio.capture(), m)
    studio.show(_flat(cfg, 220), 11)
    assert studio.visible_pattern_id == 10
    f1, f2, f3 = studio.capture(), studio.capture(), studio.capture()
    assert abs(_level(f1, m) - dark) < 1 and abs(_level(f2, m) - dark) < 1
    assert _level(f3, m) > dark + 50
    assert studio.visible_pattern_id == 11
    assert f2.index == f1.index + 1 and f3.index == f2.index + 1
    assert f2.t == pytest.approx(f1.t + 1 / cfg.hardware.camera.fps)


def test_zero_latency(cfg, studio):
    studio.latency_frames = 0
    try:
        m = _panel_mask(studio)
        studio.show(_flat(cfg, 30), 1)
        a = _level(studio.capture(), m)
        studio.show(_flat(cfg, 230), 2)
        b = _level(studio.capture(), m)
        assert b > a + 50
    finally:
        studio.latency_frames = 2


def test_determinism_by_seed(cfg):
    def sequence(seed):
        s = VirtualStudio(cfg, seed=seed)
        s.show(_flat(cfg, 128), 1)
        return [s.capture().image for _ in range(4)]

    a, b, c = sequence(4), sequence(4), sequence(5)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[-1], c[-1])
    assert not np.array_equal(a[-1], a[-2])          # the noise changes from frame to frame


def test_truths_differ_by_seed(cfg):
    t1, t2 = default_truth(cfg, 1), default_truth(cfg, 2)
    assert not np.allclose(t1.tvec, t2.tvec)
    t1b = default_truth(cfg, 1)
    assert np.array_equal(t1.tvec, t1b.tvec) and np.array_equal(t1.K, t1b.K)


def test_capture_time(cfg, studio):
    studio.show(_flat(cfg, 128), 1)
    for _ in range(studio.latency_frames + 2):
        studio.capture()
    durations = []
    for _ in range(9):
        t0 = time.perf_counter()
        frame = studio.capture()
        durations.append(time.perf_counter() - t0)
    W, H = cfg.hardware.camera.resolution_px
    assert frame.image.shape == (H, W, 3)
    assert frame.image.dtype == np.uint8
    assert float(np.median(durations)) <= 0.150


def test_flicker_rolling_bands(cfg):
    s = VirtualStudio(cfg, seed=2)
    s.noise_enabled = False
    s.latency_frames = 0
    m = _panel_mask(s)
    s.show(_flat(cfg, 150), 1)
    without = [s.capture().image.astype(np.float64) for _ in range(2)]
    assert np.array_equal(without[0], without[1])
    s.flicker = True
    with_flicker = [s.capture().image.astype(np.float64) for _ in range(2)]
    rows = np.where(m.any(axis=1))[0]
    profiles = [(a[..., 1] * m).sum(axis=1)[rows] / m.sum(axis=1)[rows] for a in with_flicker]
    assert np.ptp(profiles[0]) > 2.0                                   # horizontal bands
    assert np.max(np.abs(profiles[0] - profiles[1])) > 0.5            # that roll


def test_moire_when_presenter_too_close(cfg):
    close = load_config(use_local=False, overrides={"setup_assumptions": {"presenter_to_screen_m": 0.04}})
    spread = {}
    for name, c in (("default", cfg), ("close", close)):
        s = VirtualStudio(c, seed=1)
        s.noise_enabled = False
        s.latency_frames = 0
        s.show(_flat(c, 150), 1)
        img = s.capture().image[..., 1].astype(np.float32)
        high_pass = img - cv2.GaussianBlur(img, (0, 0), 12)        # removes vignetting and non-uniformity
        m = _panel_mask(s, erosion=40)
        spread[name] = float(high_pass[m].std())
    assert spread["default"] < 0.6
    # the simulated lens opens wider than cfg (f-number × 0.8): more blur, so less moire than with cfg's lens
    assert spread["close"] > 1.2 and spread["close"] > 8 * spread["default"], spread


def test_moire_can_be_disabled(cfg):
    close = load_config(use_local=False, overrides={"setup_assumptions": {"presenter_to_screen_m": 0.04}})
    s = VirtualStudio(close, seed=1)
    s.noise_enabled = False
    s.latency_frames = 0
    s.moire = False
    s.show(_flat(close, 150), 1)
    img = s.capture().image[..., 1].astype(np.float32)
    high_pass = img - cv2.GaussianBlur(img, (0, 0), 12)
    assert float(high_pass[_panel_mask(s, erosion=40)].std()) < 0.6


def test_ring_light_and_outdoor_light(cfg):
    s = VirtualStudio(cfg, seed=6)
    s.noise_enabled = False
    s.latency_frames = 0
    m = _panel_mask(s)
    s.show(_flat(cfg, 0), 1)
    black = _level(s.capture(), m)
    s.ring_light = True
    with_ring = s.capture().image[..., 1].astype(np.float64)
    assert with_ring[m].mean() > black + 5
    assert np.ptp(with_ring[m]) > 10                                 # localised spot
    s.ring_light = False
    s.outdoor_light = 3.0
    assert _level(s.capture(), m) > black + 5


def test_source_and_display_adapters(cfg):
    s = VirtualStudio(cfg, seed=0)
    s.latency_frames = 0
    source = SimulatedSource(s)
    display = SimulatedDisplay(s)
    assert isinstance(source, FrameSource)
    assert isinstance(display, Display)
    assert source.read() is None
    source.open()
    asyncio.run(display.show(_flat(cfg, 200), 42))
    frame = source.read()
    assert isinstance(frame, Frame) and s.visible_pattern_id == 42
    source.close()
    assert source.read() is None


def test_presenter_and_table_hide_the_panel(cfg):
    s = VirtualStudio(cfg, seed=0)
    s.noise_enabled = False
    s.latency_frames = 0
    s.table_present = False
    s.show(_flat(cfg, 128), 1)
    empty = s.capture().image.astype(np.int16)
    s.presenter_present = True
    with_presenter = s.capture().image.astype(np.int16)
    changed = np.abs(with_presenter - empty).max(axis=2) > 10
    assert 0.05 < changed.mean() < 0.5
    # Presenter's head top above the seam? No: the head stays on the TV (below the seam, larger y).
    rows = np.where(changed.any(axis=1))[0]
    assert rows.min() > s.true_seam()[1]
    s.table = True                                    # alias of table_present
    assert s.table_present
    # The table hides the bottom of the screen: the last image row does not see the panel.
    assert s.occluder_alpha()[-1].min() > 0.99


def test_rejects_wrong_tv_image_size(cfg, studio):
    with pytest.raises(ValueError):
        studio.show(np.zeros((100, 100, 3), np.uint8), 1)
