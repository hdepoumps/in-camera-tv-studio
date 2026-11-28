"""Tests for studio.color.lut: fit on a non-linear transform with channel crosstalk, .cube files, application."""
import time

import numpy as np
import pytest

from studio.color.delta_e import delta_e_2000, stats
from studio.color.lut import (apply_gain, apply_lut, fit_lut, identity_lut, normalize_by_gain, read_cube,
                              write_cube)
from studio.config import load_config
from studio.image_io import linear_to_srgb, srgb_to_linear

CROSSTALK = np.array([[0.82, 0.14, 0.04],
                      [0.07, 0.86, 0.07],
                      [0.03, 0.12, 0.85]])


def true_transform(rgb: np.ndarray) -> np.ndarray:
    """sRGB sent -> camera-encoded: TV gamma 2.3, 3x3 crosstalk, filmic shoulder, 1/2.2 encoding, lifted black."""
    lin = np.clip(rgb, 0, 1) ** 2.3
    m = lin @ CROSSTALK.T
    k = 0.6
    film = m * (1 + k) / (m + k)
    enc = np.clip(film, 0, None) ** (1 / 2.2)
    return 0.03 + 0.95 * enc


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def fitted(cfg):
    n = cfg.color.patch_grid
    g = np.linspace(0, 1, n)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    ramp = np.repeat(np.linspace(0, 1, cfg.color.gray_ramp)[:, None], 3, 1)
    x = np.vstack([grid, ramp])
    rng = np.random.default_rng(1)
    y = true_transform(x) + rng.normal(0, 0.004, x.shape)
    t = time.perf_counter()
    lut = fit_lut(x, y, cfg)
    return lut, time.perf_counter() - t


def test_shape_and_bounds(cfg, fitted):
    lut, duration = fitted
    S = cfg.color.lut_size
    assert lut.shape == (S, S, S, 3) and lut.dtype == np.float32
    assert lut.min() >= 0 and lut.max() <= 1
    assert duration < 60, duration


def test_held_out_colours_accuracy(fitted):
    lut, _ = fitted
    rng = np.random.default_rng(123)
    test = rng.uniform(0, 1, (500, 3))
    s = stats(delta_e_2000(apply_lut(test, lut), true_transform(test)))
    assert s["mean"] < 1.0, s
    assert s["max"] < 3.0, s


def test_rgb_indexing(cfg):
    """A transform acting differently on each channel must be recovered in the [r, g, b] order."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (2000, 3))
    y = np.c_[x[:, 0] * 0.9, x[:, 1] ** 2, 1 - x[:, 2] * 0.5]
    lut = fit_lut(x, y, cfg)
    test = rng.uniform(0.05, 0.95, (200, 3))
    expected = np.c_[test[:, 0] * 0.9, test[:, 1] ** 2, 1 - test[:, 2] * 0.5]
    assert np.abs(apply_lut(test, lut) - expected).max() < 0.01


def test_zero_weight_ignores_outlier(cfg):
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, (1500, 3))
    y = x.copy()
    y[0] = [1, 0, 1]   # outlier
    w = np.ones(len(x))
    w[0] = 0
    lut = fit_lut(x, y, cfg, weights=w)
    assert np.abs(apply_lut(x[:1], lut) - x[:1]).max() < 0.01


def test_fit_rejects_bad_shapes(cfg):
    with pytest.raises(ValueError):
        fit_lut(np.zeros((4, 3)), np.zeros((5, 3)), cfg)


def test_apply_identity_and_uint8():
    lut = identity_lut(33)
    rng = np.random.default_rng(3)
    img = rng.uniform(0, 1, (64, 48, 3)).astype(np.float32)
    assert np.allclose(apply_lut(img, lut), img, atol=1e-5)
    img8 = (img * 255).astype(np.uint8)
    assert np.allclose(apply_lut(img8, lut), img8 / 255.0, atol=1e-5)
    # exact bounds: 0 and 1 fall on the extreme nodes
    assert np.allclose(apply_lut(np.array([[0, 0, 0], [1, 1, 1]], np.float32), lut), [[0, 0, 0], [1, 1, 1]])


def test_apply_trilinear_exact():
    S = 5
    rng = np.random.default_rng(4)
    lut = rng.uniform(0, 1, (S, S, S, 3)).astype(np.float32)
    p = np.array([[0.1, 0.6, 0.35]])
    q = p[0] * (S - 1)
    i0 = np.floor(q).astype(int)
    f = q - i0
    expected = np.zeros(3)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (f[0] if dr else 1 - f[0]) * (f[1] if dg else 1 - f[1]) * (f[2] if db else 1 - f[2])
                expected += w * lut[i0[0] + dr, i0[1] + dg, i0[2] + db]
    assert np.allclose(apply_lut(p, lut)[0], expected, atol=1e-6)


def test_apply_speed_1080x1920(fitted):
    lut, _ = fitted
    img = np.random.default_rng(5).uniform(0, 1, (1920, 1080, 3)).astype(np.float32)
    best = float("inf")
    for _ in range(3):   # best of three: other processes may share the machine
        t = time.perf_counter()
        apply_lut(img, lut)
        best = min(best, time.perf_counter() - t)
    assert best < 1.5, best


def test_cube_round_trip(tmp_path, fitted):
    lut, _ = fitted
    path = tmp_path / "lut.cube"
    write_cube(path, lut)
    back = read_cube(path)
    assert back.shape == lut.shape
    assert np.abs(back - lut).max() < 1e-5


def test_cube_standard_order(tmp_path):
    """In a .cube file the 2nd data line is r = step (R varies fastest)."""
    S = 3
    path = tmp_path / "id.cube"
    write_cube(path, identity_lut(S))
    data = [line for line in path.read_text().splitlines() if line and line[0].isdigit()]
    assert len(data) == S ** 3
    assert "LUT_3D_SIZE 3" in path.read_text()
    assert np.allclose([float(v) for v in data[1].split()], [0.5, 0, 0])
    assert np.allclose([float(v) for v in data[S].split()], [0, 0.5, 0])
    assert np.allclose([float(v) for v in data[S * S].split()], [0, 0, 0.5])


def test_normalize_by_gain():
    rng = np.random.default_rng(6)
    v = rng.uniform(0.05, 0.9, (50, 3)).astype(np.float32)
    g = rng.uniform(0.7, 1.1, 50).astype(np.float32)
    n = normalize_by_gain(v, g)
    expected = linear_to_srgb(srgb_to_linear(v) / g[:, None])
    assert np.allclose(n, expected, atol=1e-6)
    assert np.allclose(apply_gain(n, g), v, atol=1e-5)
    # invalid gains leave the values unchanged
    assert np.allclose(normalize_by_gain(v[:2], np.array([0.0, np.nan])), v[:2], atol=1e-6)
