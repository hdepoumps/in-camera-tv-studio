"""Tests for studio.color.uniformity: recover a known vignetting, extrapolated to the band above the TV."""
import cv2
import numpy as np
import pytest

from studio.color.uniformity import combine, gain_map, sample
from studio.config import load_config
from studio.image_io import linear_to_srgb

W, H = 1080, 1920
TV_TOP = 480           # top edge of the TV in the camera image
VALID_BOTTOM = 1650    # below: table


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _truth():
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    r2 = ((xs - 560) ** 2 + (ys - 940) ** 2) / (0.5 * np.hypot(W, H)) ** 2
    vignetting = (1 + 0.35 * r2) ** -2
    panel = 1 + 0.03 * (xs / W - 0.5) - 0.02 * (ys / H - 0.5)
    return vignetting * panel


def _mask():
    m = np.zeros((H, W), np.uint8)
    m[TV_TOP:VALID_BOTTOM] = 1
    cv2.circle(m, (540, 1100), 130, 0, -1)    # probe
    return m.astype(bool)


def _flat(level_lin, seed, uint8=True):
    rng = np.random.default_rng(seed)
    img = linear_to_srgb((level_lin * _truth())[..., None] * np.ones(3))
    img = img + rng.normal(0, 0.004, img.shape)
    img[:TV_TOP] = 0.8      # the room above the TV: unrelated to the flat
    img = np.clip(img, 0, 1)
    return (img * 255 + 0.5).astype(np.uint8) if uint8 else img.astype(np.float32)


def _relative_error(gain, truth, zone):
    ratio = gain[zone] / truth[zone]
    ratio = ratio / np.median(ratio)
    return np.abs(ratio - 1).max()


@pytest.fixture(scope="module")
def maps(cfg):
    m = _mask()
    g18 = gain_map([_flat(0.18, k) for k in range(4)], m, cfg)
    g50 = gain_map([_flat(0.50, 10 + k) for k in range(4)], m, cfg)
    return g18, g50


def test_known_vignetting_recovered(maps):
    G, _ = maps
    m = _mask()
    assert G.shape == (H, W) and G.dtype == np.float32
    truth = _truth()
    assert _relative_error(G, truth, m) < 0.01            # valid area: < 1 %
    ys, xs = np.nonzero(m)
    assert abs(G[int(ys.mean()), int(xs.mean())] - 1) < 0.01   # reference centre ≈ 1
    # band above the TV (extrapolated, used by the extension): < 3 %
    band = np.zeros((H, W), bool)
    band[:TV_TOP] = True
    ratio = G / truth
    ratio = ratio / np.median(ratio[m])
    assert np.abs(ratio[band] - 1).max() < 0.03
    # the real darkening of the top of the image is kept (not flattened by the bounds)
    assert G[0, 0] < 0.97 * G[m].min()


def test_combine(maps):
    g18, g50 = maps
    g = combine([g18, g50])
    assert _relative_error(g, _truth(), _mask()) < 0.01
    assert np.allclose(combine([g18]), g18, atol=1e-6)


def test_sample():
    gain = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert np.allclose(sample(gain, np.array([[1.0, 1.0], [1.5, 0.0]])), [5.0, 1.5])


def test_empty_mask_gives_ones(cfg):
    G = gain_map(np.full((64, 32, 3), 0.5, np.float32), np.zeros((64, 32), bool), cfg)
    assert np.all(G == 1)
