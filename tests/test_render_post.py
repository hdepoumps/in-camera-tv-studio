"""Tests of the layered depth blur (studio.render.post)."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.image_io import linear_to_srgb, srgb_to_linear
from studio.render.post import DIAMETER_TO_SIGMA, apply_depth_blur, gaussian_blur


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def test_zero_diameter_is_identity(cfg):
    rng = np.random.default_rng(1)
    rgb = rng.random((60, 80, 3)).astype(np.float32)
    depth = rng.uniform(1, 10, (60, 80)).astype(np.float32)
    out = apply_depth_blur(rgb, depth, lambda z: np.zeros_like(z), cfg)
    np.testing.assert_allclose(out, rgb, atol=1e-6)


@pytest.mark.parametrize("diameter", [5.0, 30.0])
def test_constant_diameter_equals_linear_gaussian(cfg, diameter):
    rng = np.random.default_rng(2)
    rgb = cv2.resize(rng.random((20, 15, 3)).astype(np.float32), (150, 200), interpolation=cv2.INTER_NEAREST)
    depth = rng.uniform(1, 10, (200, 150)).astype(np.float32)
    out = apply_depth_blur(rgb, depth, lambda z: np.full_like(z, diameter), cfg)
    sigma = diameter / DIAMETER_TO_SIGMA
    ref = linear_to_srgb(cv2.GaussianBlur(srgb_to_linear(rgb), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE))
    tol = 1e-4 if diameter < 10 else 2e-2     # large σ: computed at reduced resolution
    assert np.abs(out - ref).mean() < tol


def test_scalar_only_blur_function(cfg):
    """A blur function that only accepts scalars is called value by value."""
    rgb = np.random.default_rng(5).random((30, 40, 3)).astype(np.float32)
    depth = np.full((30, 40), 2.0, np.float32)

    def scalar_only(z):
        if not np.isscalar(z):
            raise TypeError("scalars only")
        return 4.0

    out = apply_depth_blur(rgb, depth, scalar_only, cfg)
    assert out.std() < rgb.std()


def test_reduced_gaussian_close_to_full(cfg):
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur(rng.random((300, 200, 3)).astype(np.float32), (0, 0), 3)
    for sigma in (9.0, 20.0):
        ref = cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        out = gaussian_blur(img, sigma)
        assert out.shape == img.shape
        assert np.abs(out - ref).max() < 0.01


def test_sharp_object_over_blurred_background_has_no_halo(cfg):
    H, W = 200, 200
    bg = np.zeros((H, W, 3), np.float32)
    bg[..., 0] = np.linspace(0.3, 0.7, W)[None, :]
    bg[..., 1] = 0.6
    bg[..., 2] = 0.5
    rgb = bg.copy()
    depth = np.full((H, W), 10.0, np.float32)
    rgb[70:130, 70:130] = (1.0, 1.0, 0.0)
    depth[70:130, 70:130] = 1.0
    out = apply_depth_blur(rgb, depth, lambda z: np.where(z > 5, 25.0, 0.0), cfg)
    # The square stays sharp and keeps its colour.
    np.testing.assert_allclose(out[72:128, 72:128], rgb[72:128, 72:128], atol=1e-3)
    # Right next to it the (blurred) background contains no yellow: green and blue unchanged.
    ring = np.zeros((H, W), bool)
    ring[60:140, 60:140] = True
    ring[69:131, 69:131] = False
    np.testing.assert_allclose(out[ring][:, 1:], bg[ring][:, 1:], atol=2e-3)


def test_blurred_object_over_sharp_background_has_no_dark_edge(cfg):
    H, W = 200, 200
    rgb = np.full((H, W, 3), 0.8, np.float32)
    depth = np.full((H, W), 3.0, np.float32)
    rgb[60:140, 60:140] = (0.4, 0.6, 0.8)
    depth[60:140, 60:140] = 0.5
    out = apply_depth_blur(rgb, depth, lambda z: np.where(z < 1, 20.0, 0.0), cfg)
    assert out[100, 55, 0] < 0.79          # the blurred object spreads over the background
    low = np.minimum(rgb[0, 0], rgb[100, 100]) - 2e-3
    high = np.maximum(rgb[0, 0], rgb[100, 100]) + 2e-3
    assert np.all(out >= low) and np.all(out <= high)   # no darkening
    np.testing.assert_allclose(out[:20], rgb[:20], atol=1e-4)


def test_continuous_depth_and_speed(cfg):
    H, W = 1920, 1080
    v = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    depth = np.broadcast_to(1.0 + 20 * v, (H, W)).astype(np.float32)
    rgb = np.random.default_rng(4).random((H, W, 3)).astype(np.float32)
    t0 = time.perf_counter()
    out = apply_depth_blur(rgb, depth, lambda z: 10.0 * np.log(z), cfg)
    elapsed = time.perf_counter() - t0
    print(f"depth blur 1080x1920, {cfg.render.blur_layers} layers: {elapsed:.2f} s")
    assert out.shape == rgb.shape and np.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1.0 + 1e-6
    assert elapsed < 30, elapsed
    # The top (z ≈ 1, b ≈ 0) is much less smoothed than the bottom (b ≈ 30 px).
    assert out[:50].std() > 2 * out[-200:].std()
    assert out[-200:].std() < rgb[-200:].std() / 5
