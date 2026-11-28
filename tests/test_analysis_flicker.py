"""Tests for studio.analysis.flicker: rolling and fixed bands detected, clean flat accepted."""
import numpy as np
import pytest

from studio.analysis.flicker import analyze
from studio.config import load_config

W, H = 1080, 1920
CYCLES = 12.0


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _mask():
    m = np.zeros((H, W), bool)
    m[560:1700, 60:1020] = True
    return m


def _frames(amplitude, rolling=True, n=10, seed=0):
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:H, 0:W]
    vignetting = 1 - 0.25 * (((xs - 540) / 540.0) ** 2 + ((ys - 1100) / 960.0) ** 2)
    out = []
    for t in range(n):
        phase = 0.37 * t if rolling else 0.0
        bands = 1 + amplitude * np.sin(2 * np.pi * (ys / H * CYCLES + phase))
        img = np.clip((0.5 * vignetting * bands)[..., None] + rng.normal(0, 0.004, (H, W, 3)), 0, 1)
        out.append((img * 255 + 0.5).astype(np.uint8))
    return out


def test_no_bands(cfg):
    r = analyze(_frames(0.0), _mask(), cfg)
    assert r.ok
    assert r.amplitude < cfg.thresholds.flicker_amplitude_max / 4


def test_rolling_bands_detected(cfg):
    r = analyze(_frames(0.02), _mask(), cfg)
    assert not r.ok
    assert abs(r.amplitude - 0.02) < 0.004
    assert abs(r.band_cycles_per_frame - CYCLES) < 1.0


def test_fixed_bands_detected(cfg):
    r = analyze(_frames(0.02, rolling=False), _mask(), cfg)
    assert not r.ok
    assert abs(r.amplitude - 0.02) < 0.004
    assert abs(r.band_cycles_per_frame - CYCLES) < 1.0


def test_weak_bands_accepted(cfg):
    r = analyze(_frames(0.003), _mask(), cfg)
    assert r.ok
    assert abs(r.amplitude - 0.003) < 0.0015


def test_tiny_mask_is_not_an_error(cfg):
    m = np.zeros((H, W), bool)
    m[1000:1005, 100:200] = True
    r = analyze(_frames(0.02, n=2), m, cfg)
    assert r.ok and r.amplitude == 0.0
