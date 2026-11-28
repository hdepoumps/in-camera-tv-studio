"""Tests for studio.analysis.moire: real aliasing of a fine-line pattern depending on the panel's optical blur.

The camera samples the pattern (1-TV-pixel lines, period 2) through a slightly rotated TV -> camera similarity; the
optical blur (Gaussian, in TV pixels) and the photosite integration (box) attenuate each harmonic.
Little blur -> low-frequency beats (moire); 3 TV px of blur -> uniform image.
"""
import numpy as np
import pytest

from studio.analysis.moire import MOIRE_VISIBLE, analyze
from studio.config import load_config
from studio.image_io import linear_to_srgb

W, H = 1080, 1920
SCALE = 0.59          # camera pixels per TV pixel
PERIOD_TV = 2.0       # 1-TV-pixel lines
ANGLE = np.deg2rad(0.7)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _mask():
    m = np.zeros((H, W), bool)
    m[600:1650, 40:1040] = True
    return m


def _vignetting():
    ys, xs = np.mgrid[0:H, 0:W]
    return 1 - 0.3 * (((xs - 540) / 540.0) ** 2 + ((ys - 1100) / 960.0) ** 2)


def _to_frames(lin, seed, n):
    rng = np.random.default_rng(seed)
    enc = linear_to_srgb(np.clip(lin, 0, 1))[..., None] * np.ones(3)
    return [(np.clip(enc + rng.normal(0, 0.004, enc.shape), 0, 1) * 255 + 0.5).astype(np.uint8) for _ in range(n)]


def _filmed(blur_tv_px, fill=0.5, seed=0, n=4):
    """uint8 frames of the filmed pattern: TV coordinate v of each camera pixel, odd harmonics attenuated."""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    v_tv = (-np.sin(ANGLE) * xs + np.cos(ANGLE) * ys) / SCALE
    box_width_tv = fill / SCALE
    signal = np.zeros_like(v_tv)
    for k in (1, 3, 5, 7):
        f = k / PERIOD_TV
        g = np.exp(-2 * np.pi ** 2 * blur_tv_px ** 2 * f ** 2) * np.sinc(f * box_width_tv)
        signal += (4 / np.pi) / k * g * np.cos(2 * np.pi * f * v_tv)
    lin = 0.25 * (1 + 0.8 * signal) * _vignetting()      # lines at 0.05 / 0.45 linear
    return _to_frames(lin, seed, n)


def _reference(seed=10, n=4):
    return _to_frames(0.25 * _vignetting(), seed, n)


def test_moire_detected_when_sharp(cfg):
    r = analyze(_filmed(0.3), _reference(), _mask(), cfg)
    assert not r.ok
    assert r.score > cfg.thresholds.moire_score_max
    assert r.instruction == MOIRE_VISIBLE
    assert "move away from the screen" in r.instruction


def test_uniform_when_blurred(cfg):
    r = analyze(_filmed(3.0), _reference(), _mask(), cfg)
    assert r.ok
    assert r.instruction is None
    assert r.score < 0.01


def test_score_grows_as_blur_decreases(cfg):
    scores = [analyze(_filmed(f, n=2), _reference(n=2), _mask(), cfg).score for f in (1.2, 0.8, 0.5)]
    assert scores[0] < scores[1] < scores[2]


def test_empty_mask_is_unreadable(cfg):
    r = analyze(_reference(n=1), _reference(n=1), np.zeros((H, W), bool), cfg)
    assert not r.ok and r.instruction
