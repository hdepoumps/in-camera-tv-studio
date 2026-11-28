"""Compositor with an animated plate (studio.compositing.compositor + a PreparedBackdrop-like source)."""
from __future__ import annotations

import time
import types

import numpy as np
import pytest

from studio.compositing.compositor import Compositor
from studio.config import load_config
from studio.contracts import Frame, NoiseModel, Plate
from studio.orchestrator.sync import PlateIndexSelector


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def seam_mask(H, W, y_seam, feather):
    yy = np.arange(H, dtype=np.float32)[:, None]
    return np.broadcast_to(np.clip((y_seam - yy) / feather + 0.5, 0, 1), (H, W)).astype(np.float32)


def fake_grain(shape, model, reference_image, seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) * 0.01).astype(np.float32)


def noise_model():
    return NoiseModel(levels=np.array([0.0, 1.0]), sigma_rgb=np.full((2, 3), 0.01))


def source(plates, mask, row_offset, H, W):
    rows = plates.shape[1]
    return types.SimpleNamespace(plates=plates, mask_rows=mask[row_offset:row_offset + rows], row_offset=row_offset,
                                 height=H, width=W)


def test_animated_formula_follows_the_selector(cfg):
    H, W, N = 120, 80, 5
    rng = np.random.default_rng(0)
    mask = seam_mask(H, W, 40, 6)
    r0, rows = 0, 50                     # rows 0..49 stored (mask > 0 down to row ~43, plus the band below)
    plates = (rng.random((N, rows, W, 3)) * 255).astype(np.uint8)
    picks = [3, 0, 4, 4, 1, 2]
    seen = []

    def selector(t, image):
        seen.append(t)
        return picks[len(seen) - 1]

    comp = Compositor(source(plates, mask, r0, H, W), cfg, noise_model(), seed=7, generate_grain_fn=fake_grain,
                      grain_frames=4, index_selector=selector)
    assert comp.animated and comp.frames == N and comp.grain_frames == 4
    active = np.flatnonzero(mask.max(axis=1) > 0)
    m = mask[..., None]
    for i, idx in enumerate(picks):
        frame = (rng.random((H, W, 3)) * 255).astype(np.uint8)
        out = comp.compose(Frame(image=frame, t=0.04 * i, index=i)) if i % 2 else comp.compose(frame, t=0.04 * i)
        assert comp.last_plate_index == idx
        g = np.zeros((H, W, 3), np.float32)
        g[active] = fake_grain((active.size, W, 3), None, None, 7 + i % 4)
        p = np.zeros((H, W, 3), np.float32)
        p[r0:r0 + rows] = plates[idx] / 255.0
        ref = frame / 255.0 * (1 - m) + np.clip(p + g, 0, 1) * m
        assert np.abs(out.astype(np.float32) - ref * 255).max() <= 1.0 + 1e-3   # grain rounded to a level
        below = mask.max(axis=1) == 0
        np.testing.assert_array_equal(out[below], frame[below])
    assert seen == pytest.approx([0.04 * i for i in range(len(picks))])


def test_loop_of_one_frame_matches_static_plate(cfg):
    H, W = 90, 60
    rng = np.random.default_rng(3)
    mask = seam_mask(H, W, 30, 6)
    full = (rng.random((H, W, 3)) * 255).astype(np.uint8)
    rows = 45
    plates = full[None, :rows].copy()
    animated = Compositor(source(plates, mask, 0, H, W), cfg, None, index_selector=lambda t, im: 99)
    static = Compositor(Plate(rgb=full.astype(np.float32) / 255, mask=mask), cfg, None)
    for _ in range(3):
        frame = (rng.random((H, W, 3)) * 255).astype(np.uint8)
        a, s = animated.compose(frame, t=1.0), static.compose(frame)
        assert animated.last_plate_index == 0
        assert np.abs(a.astype(int) - s.astype(int)).max() <= 1


def test_without_selector_the_index_advances(cfg):
    H, W, N = 40, 20, 3
    mask = seam_mask(H, W, 10, 2)
    plates = np.stack([np.full((15, W, 3), 50 * (k + 1), np.uint8) for k in range(N)])
    comp = Compositor(source(plates, mask, 0, H, W), cfg)
    vals = [int(comp.compose(np.zeros((H, W, 3), np.uint8))[0, 0, 0]) for _ in range(4)]
    assert vals == [50, 100, 150, 50]


def test_rejects_mismatched_plates(cfg):
    mask = seam_mask(40, 20, 10, 2)
    with pytest.raises(ValueError):
        Compositor(source(np.zeros((2, 15, 21, 3), np.uint8), mask, 0, 40, 20), cfg)
    comp = Compositor(source(np.zeros((2, 15, 20, 3), np.uint8), mask, 0, 40, 20), cfg)
    with pytest.raises(ValueError):
        comp.compose(np.zeros((41, 20, 3), np.uint8))


def test_speed_1080x1920_memmap_with_sync(cfg, tmp_path):
    """Memmap row slice + blend + grain + index selection with refinement: within the 25 ms budget."""
    H, W, N, rows = 1920, 1080, 40, 720
    rng = np.random.default_rng(1)
    path = tmp_path / "plates.npy"
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(N, rows, W, 3))
    base = (rng.random((rows, W, 3)) * 255).astype(np.uint8)
    for k in range(N):
        mm[k] = np.roll(base, k, axis=1)
    mm.flush()
    del mm
    plates = np.load(path, mmap_mode="r")
    mask = seam_mask(H, W, 660, cfg.compositing.seam_feather_px)
    thumbs = (rng.random((N, H // 8, W // 8, 3)) * 255).astype(np.uint8)
    tmask = np.zeros((H // 8, W // 8), bool)
    tmask[100:200, 10:120] = True
    selector = PlateIndexSelector(N, 25.0, cfg, thumbs=thumbs, thumb_mask=tmask)
    comp = Compositor(source(plates, mask, 0, H, W), cfg, noise_model(), generate_grain_fn=fake_grain,
                      index_selector=selector)
    frames = [(rng.random((H, W, 3)) * 255).astype(np.uint8) for _ in range(3)]
    for i in range(3):
        comp.compose(frames[i], t=i / 25)          # warm-up
    times = []
    for i in range(40):
        t0 = time.perf_counter()
        comp.compose(frames[i % 3], t=(i + 3) / 25)
        times.append(time.perf_counter() - t0)
    median_ms = float(np.median(times)) * 1000
    print(f"animated compositor 1080x1920 ({rows} plate rows, sync refinement): median {median_ms:.1f} ms, "
          f"max {max(times) * 1000:.1f} ms")
    assert median_ms < 25.0, median_ms
    del comp, plates
