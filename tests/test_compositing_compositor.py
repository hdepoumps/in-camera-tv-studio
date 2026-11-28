"""Tests of the live compositor (studio.compositing.compositor)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from studio.compositing.compositor import Compositor
from studio.config import load_config
from studio.contracts import Frame, NoiseModel, Plate


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def seam_mask(H, W, y_seam, feather, tilt_px=0.0):
    """Mask = 1 above a slightly tilted seam, linear feather of `feather` px."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    yc = y_seam + tilt_px * (np.arange(W, dtype=np.float32)[None, :] / W - 0.5)
    return np.clip((yc - yy) / feather + 0.5, 0, 1).astype(np.float32)


def fake_grain(shape, model, reference_image, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) * 0.01).astype(np.float32)


def noise_model():
    return NoiseModel(levels=np.array([0.0, 1.0]), sigma_rgb=np.full((2, 3), 0.01))


def test_formula_and_grain_cycle(cfg):
    H, W = 120, 80
    rng = np.random.default_rng(0)
    plate = Plate(rgb=rng.random((H, W, 3)).astype(np.float32), mask=seam_mask(H, W, 40, 6, 10))
    comp = Compositor(plate, cfg, noise_model(), seed=7, generate_grain_fn=fake_grain, grain_frames=4)
    assert comp.grain_frames == 4
    m = plate.mask[..., None]
    active = np.flatnonzero(plate.mask.max(axis=1) > 0)
    outs = []
    for i in range(6):
        frame = (rng.random((H, W, 3)) * 255).astype(np.uint8)
        out = comp.compose(Frame(image=frame, t=0.0, index=i) if i % 2 else frame)
        # float32 reference of the formula, with the grain of frame i mod 4.
        g = np.zeros((H, W, 3), np.float32)
        g[active] = fake_grain((active.size, W, 3), None, None, 7 + i % 4)
        ref = frame.astype(np.float32) / 255 * (1 - m) + np.clip(plate.rgb + g, 0, 1) * m
        assert out.dtype == np.uint8 and out.shape == frame.shape
        assert np.abs(out.astype(np.float32) - ref * 255).max() <= 0.51 + 1e-3
        below = plate.mask.max(axis=1) == 0     # below the seam (m = 0): the frame untouched
        np.testing.assert_array_equal(out[below], frame[below])
        outs.append(out)
    # The grain changes from frame to frame and comes back after 4 frames.
    top = slice(0, 30)
    assert not np.array_equal(outs[0][top], outs[1][top])
    np.testing.assert_array_equal(outs[0][top], outs[4][top])


def test_without_grain(cfg):
    H, W = 40, 30
    plate = Plate(rgb=np.full((H, W, 3), 0.5, np.float32), mask=seam_mask(H, W, 10, 4))

    def forbidden(*a):
        raise AssertionError("no grain expected")

    comp = Compositor(plate, cfg, None, generate_grain_fn=forbidden)
    assert comp.grain_frames == 1
    out = comp.compose(np.zeros((H, W, 3), np.uint8))
    assert out[0, 0, 0] == 128 and out[-1, 0, 0] == 0
    cfg_off = load_config(use_local=False, overrides={"compositing": {"grain_enabled": False}})
    Compositor(plate, cfg_off, noise_model(), generate_grain_fn=forbidden)
    with pytest.raises(ValueError):
        comp.compose(np.zeros((H + 1, W, 3), np.uint8))


def test_uint8_mask_is_accepted(cfg):
    H, W = 40, 30
    mask = (np.arange(H)[:, None] < 10).astype(np.uint8).repeat(W, axis=1) * 255
    comp = Compositor(Plate(rgb=np.full((H, W, 3), 0.5, np.float32), mask=mask), cfg)
    out = comp.compose(np.zeros((H, W, 3), np.uint8))
    assert out[0, 0, 0] == 128 and out[20, 0, 0] == 0


def test_speed_1080x1920(cfg):
    H, W = 1920, 1080
    rng = np.random.default_rng(1)
    plate = Plate(rgb=rng.random((H, W, 3)).astype(np.float32),
                  mask=seam_mask(H, W, 560, cfg.compositing.seam_feather_px, tilt_px=12))
    comp = Compositor(plate, cfg, noise_model(), generate_grain_fn=fake_grain)
    assert comp.grain_frames == 16
    frames = [(rng.random((H, W, 3)) * 255).astype(np.uint8) for _ in range(3)]
    for f in frames:
        comp.compose(f)          # warm-up
    times = []
    for i in range(30):
        t0 = time.perf_counter()
        comp.compose(frames[i % 3])
        times.append(time.perf_counter() - t0)
    median_ms = float(np.median(times)) * 1000
    print(f"compositor 1080x1920: median {median_ms:.1f} ms, max {max(times) * 1000:.1f} ms")
    assert median_ms < 25.0, median_ms
