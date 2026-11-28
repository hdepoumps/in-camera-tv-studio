"""HDR merge: synthetic exposures of a scene with known radiance."""
from __future__ import annotations

import warnings

import cv2
import numpy as np
import pytest

from studio.image_io import linear_to_srgb, read_image, to_uint8
from studio.lighting.hdr import align, auto_max_bits, merge_brackets, write_hdr

TIMES = np.array([1 / 1000, 1 / 250, 1 / 60, 1 / 15, 1 / 4, 1.0], dtype=np.float32)
ZONE_A = (slice(20, 60), slice(20, 60))      # radiance 5
ZONE_B = (slice(100, 140), slice(150, 200))  # radiance 0.5 -> ratio 10


def _lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def scene(seed=1, H=192, W=256):
    rng = np.random.default_rng(seed)
    L = np.exp(rng.uniform(np.log(0.02), np.log(20), (H // 16, W // 16, 1))) * np.array([1.0, 0.8, 0.6])
    L = cv2.resize(L.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    L[ZONE_A] = 5.0
    L[ZONE_B] = 0.5
    return L


def exposures(L, times=TIMES, gain=4.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in times:
        enc = linear_to_srgb(np.clip(L * t * gain, 0, 1))
        if noise:
            enc = enc + rng.normal(0, noise, enc.shape).astype(np.float32)
        out.append(to_uint8(np.clip(enc, 0, 1)))
    return out


def test_luminance_ratio_recovered():
    L = scene()
    hdr = merge_brackets(exposures(L, noise=0.002), TIMES)
    assert hdr.dtype == np.float32 and hdr.shape == L.shape
    assert np.isfinite(hdr).all()
    ratio = _lum(hdr[ZONE_A]).mean() / _lum(hdr[ZONE_B]).mean()
    assert ratio == pytest.approx(10.0, rel=0.10)


def test_channel_order_preserved():
    L = scene()
    imgs = exposures(L)
    a = merge_brackets(imgs, TIMES)
    b = merge_brackets([i[..., ::-1].copy() for i in imgs], TIMES)[..., ::-1]
    assert np.abs(a - b).max() <= 1e-4 * a.max()
    # the scene (outside the grey zones) is redder than blue (RGB 1 / 0.8 / 0.6): no BGR swap
    assert a[150:, :100, 0].mean() / a[150:, :100, 2].mean() > 1.3


def test_time_order_irrelevant():
    L = scene()
    imgs = exposures(L)
    perm = [3, 0, 5, 1, 4, 2]
    a = merge_brackets(imgs, TIMES)
    b = merge_brackets([imgs[i] for i in perm], TIMES[perm])
    assert np.allclose(a, b, rtol=1e-5, atol=1e-6)


def test_alignment():
    L = scene()
    imgs = exposures(L)
    _, shifts = align(imgs)
    assert all(d == (0, 0) for d in shifts)
    moved = [np.roll(im, (3, -5), axis=(0, 1)) if k == 2 else im for k, im in enumerate(imgs)]
    aligned, shifts = align(moved)
    assert shifts[2] == (5, -3)
    assert np.abs(aligned[2][10:-10, 10:-10].astype(int) - imgs[2][10:-10, 10:-10]).max() == 0
    assert auto_max_bits((128, 128)) == 3 and auto_max_bits((2160, 4320)) == 6


def test_merge_of_shifted_brackets():
    L = scene()
    imgs = exposures(L)
    moved = [np.roll(im, (2, 3), axis=(0, 1)) if k == 4 else im for k, im in enumerate(imgs)]
    hdr = merge_brackets(moved, TIMES)
    assert _lum(hdr[ZONE_A]).mean() / _lum(hdr[ZONE_B]).mean() == pytest.approx(10.0, rel=0.10)


def test_linear_16_bit_merge():
    L = scene()
    imgs = [np.clip(np.rint(np.clip(L * t * 4, 0, 1) * 65535), 0, 65535).astype(np.uint16) for t in TIMES]
    hdr = merge_brackets(imgs, TIMES, align_images=False)
    assert _lum(hdr[ZONE_A]).mean() / _lum(hdr[ZONE_B]).mean() == pytest.approx(10.0, rel=0.02)


def test_input_errors():
    imgs = exposures(scene())
    with pytest.raises(ValueError):
        merge_brackets(imgs[:1], TIMES[:1])
    with pytest.raises(ValueError):
        merge_brackets(imgs, TIMES[:3])
    with pytest.raises(ValueError):
        merge_brackets(imgs, -TIMES)


def test_write_hdr_and_exr_fallback(tmp_path):
    hdr = merge_brackets(exposures(scene()), TIMES)
    folder = tmp_path / "folder with spaces é"
    p = write_hdr(folder / "room.hdr", hdr)
    assert p.suffix == ".hdr" and p.exists()
    back = read_image(p)
    assert back.dtype == np.float32
    assert np.abs(back - hdr).max() <= 0.02 * hdr.max()
    assert back[150:, :100, 0].mean() > back[150:, :100, 2].mean()   # RGB order survives the round trip
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p2 = write_hdr(folder / "room2.exr", hdr)
    assert p2.exists()
    if p2.suffix == ".hdr":   # OpenEXR disabled: the fallback is reported
        assert any("hdr" in str(x.message) for x in caught)
