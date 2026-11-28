"""Tests for studio.analysis.blacks: lifted blacks and localised reflections."""
import numpy as np
import pytest

from studio.analysis.blacks import BLACKS_LIFTED, REFLECTION_VISIBLE, analyze
from studio.config import load_config

W, H = 1080, 1920


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _mask():
    m = np.zeros((H, W), bool)
    m[560:1700, 30:1050] = True
    return m


def _black(base=0.02, added=None, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W), base) + rng.normal(0, 0.004, (H, W))
    if added is not None:
        img = img + added
    img = np.clip(img[..., None] * np.ones(3), 0, 1)
    return (img * 255 + 0.5).astype(np.uint8)


def _blotch(x, y, amplitude, sigma):
    ys, xs = np.mgrid[0:H, 0:W]
    return amplitude * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma ** 2))


def test_clean_blacks(cfg):
    r = analyze(_black(), _mask(), cfg)
    assert r.ok and not r.blotches and r.instruction is None
    assert abs(r.mean_level - 0.02) < 0.003
    assert abs(r.lift - 0.02) < 0.003      # without a reference: lift = mean level


def test_lifted_blacks(cfg):
    ys = np.mgrid[0:H, 0:W][0]
    veil = 0.04 + 0.02 * (ys - 560) / 1140.0
    r = analyze(_black(added=veil), _mask(), cfg, reference_image=_black(seed=1))
    assert not r.ok
    assert abs(r.lift - 0.05) < 0.005
    assert r.instruction == BLACKS_LIFTED
    assert r.instruction.startswith("Move the ring light: it is lighting the screen")


def test_localised_reflection(cfg):
    r = analyze(_black(added=_blotch(250, 700, 0.10, 50)), _mask(), cfg, reference_image=_black(seed=1))
    assert r.blotches and not r.ok
    assert r.lift < cfg.thresholds.black_lift_max
    assert r.instruction == REFLECTION_VISIBLE


def test_reference_removes_panel_non_uniformity(cfg):
    panel = _blotch(800, 1200, 0.06, 80)   # the panel's own halo (also in the reference)
    r = analyze(_black(added=panel + 0.005), _mask(), cfg, reference_image=_black(added=panel, seed=1))
    assert r.ok and not r.blotches
    assert abs(r.lift - 0.005) < 0.003


def test_empty_mask_no_nan(cfg):
    r = analyze(_black(), np.zeros((H, W), bool), cfg)
    assert not r.ok and r.instruction
    assert np.isfinite(r.mean_level) and np.isfinite(r.lift)
