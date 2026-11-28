"""Camera noise measured on filmed flats, and generation of an equivalent grain for the extension plate.

Model: per-channel temporal standard deviation as a function of the encoded level (mean of the 3 channels), and a
Gaussian grain spatially correlated by a discrete Gaussian kernel of sigma `correlation_px` (0 = white noise),
renormalised to keep sigma. The correlation measurement inverts exactly the same kernel, so measurement and
generation stay consistent.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import cv2
import numpy as np

from studio.contracts import Config, NoiseModel

# Algorithm parameters (not hardware values).
N_LEVELS = 32                 # level bins over [0, 1]
MIN_PIXELS_PER_LEVEL = 200    # bins with fewer pixels are dropped
_KERNEL_RADIUS_SIGMAS = 4.0
_MIN_CORRELATION_PX = 0.3     # below this the grain is considered white
_MAX_CORRELATION_PX = 12.0


def _as_float(img: Any) -> tuple[np.ndarray, float]:
    """float64 image and quantisation step (1/255 for uint8, 1/65535 for uint16, 0 for float)."""
    im = np.asarray(getattr(img, "image", img))
    if im.dtype == np.uint8:
        return im.astype(np.float64) / 255.0, 1.0 / 255.0
    if im.dtype == np.uint16:
        return im.astype(np.float64) / 65535.0, 1.0 / 65535.0
    return im.astype(np.float64), 0.0


def gaussian_kernel(sigma: float) -> np.ndarray:
    """Normalised (sum 1) discrete 1D Gaussian kernel of radius ceil(4σ). σ ≈ 0 -> [1]."""
    if sigma <= 1e-6:
        return np.ones(1)
    r = max(int(np.ceil(_KERNEL_RADIUS_SIGMAS * sigma)), 1)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def lag1_correlation(sigma: float) -> float:
    """Autocorrelation at a one-pixel lag (along an axis) of white noise filtered by the separable 2D kernel."""
    k = gaussian_kernel(sigma)
    if k.size == 1:
        return 0.0
    return float(np.sum(k[:-1] * k[1:]) / np.sum(k * k))


def _sigma_from_correlation(rho: float) -> float:
    if rho <= lag1_correlation(_MIN_CORRELATION_PX):
        return 0.0
    lo, hi = _MIN_CORRELATION_PX, _MAX_CORRELATION_PX
    if rho >= lag1_correlation(hi):
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if lag1_correlation(mid) < rho:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sequences(frames: Any) -> list[list[Any]]:
    """One sequence (list of frames of the same flat) or a list of sequences."""
    if isinstance(frames, np.ndarray):
        if frames.ndim == 4:
            return [list(frames)]
        raise ValueError("frames: a list of images or a (T, H, W, 3) array")
    frames = list(frames)
    if frames and (isinstance(frames[0], (list, tuple))
                   or (isinstance(frames[0], np.ndarray) and frames[0].ndim == 4)):
        return [list(s) for s in frames]
    return [frames]


def measure_noise(frames: Any, mask: Any, cfg: Config, *, n_levels: int = N_LEVELS,
                  min_pixels_per_level: int = MIN_PIXELS_PER_LEVEL) -> NoiseModel:
    """Noise model from one or several sequences of frames of static flats.

    frames: a list of frames (≥ 2, images or Frames) of the same static scene, or a list of such sequences (e.g. the
    18 % and 50 % flats). mask: (H, W), True = usable pixels (or a list, one per sequence). Unbiased per-pixel
    temporal standard deviation, binned by mean level (mean of the channels) into `n_levels` bins over [0, 1]; the
    quantisation variance (q²/12) of integer inputs is removed. Correlation radius: from the lag-1 spatial
    autocorrelation of the temporal residual (pure noise, temporal mean removed).
    """
    del cfg   # no hardware value needed; kept for the public API
    seqs = _sequences(frames)
    masks = mask if isinstance(mask, (list, tuple)) else [mask] * len(seqs)
    if len(masks) != len(seqs):
        raise ValueError("one mask per sequence expected")
    var_sum = np.zeros((n_levels, 3))
    count = np.zeros(n_levels)
    level_sum = np.zeros(n_levels)
    corr_num, corr_den = 0.0, 0.0
    for seq, msk in zip(seqs, masks):
        if len(seq) < 2:
            raise ValueError("at least 2 frames per sequence are needed for a temporal standard deviation")
        T = len(seq)
        m = np.asarray(msk)
        m = (m > 0.5) if m.dtype != bool else m
        s1 = s2 = None
        q = 0.0
        for t in seq:
            im, q = _as_float(t)
            if im.ndim == 2:
                im = np.repeat(im[..., None], 3, axis=2)
            if s1 is None:
                s1, s2 = np.zeros_like(im), np.zeros_like(im)
            s1 += im
            s2 += im * im
        mean = s1 / T
        var = (s2 - T * mean * mean) / (T - 1) - q * q / 12.0      # unbiased, quantisation removed
        del s1, s2
        level = mean.mean(axis=2)
        bins = np.clip((level * n_levels).astype(int), 0, n_levels - 1)
        for c in range(3):
            var_sum[:, c] += np.bincount(bins[m], weights=var[..., c][m], minlength=n_levels)
        count += np.bincount(bins[m], minlength=n_levels)
        level_sum += np.bincount(bins[m], weights=level[m], minlength=n_levels)
        mh = m[:, 1:] & m[:, :-1]
        mv = m[1:, :] & m[:-1, :]
        for t in seq:
            im, _ = _as_float(t)
            if im.ndim == 2:
                im = np.repeat(im[..., None], 3, axis=2)
            res = im - mean
            corr_num += float((res[:, 1:] * res[:, :-1])[mh].sum() + (res[1:] * res[:-1])[mv].sum())
            corr_den += float((res[:, 1:] ** 2)[mh].sum() + (res[1:] ** 2)[mv].sum())
    keep = count >= min_pixels_per_level
    if not np.any(keep):
        keep = count > 0
    if not np.any(keep):
        raise ValueError("empty mask: no pixel to measure the noise on")
    levels = level_sum[keep] / count[keep]
    sigma = np.sqrt(np.clip(var_sum[keep] / count[keep, None], 0, None))
    rho = corr_num / corr_den if corr_den > 0 else 0.0
    return NoiseModel(levels=levels.astype(np.float64), sigma_rgb=sigma.astype(np.float64),
                      correlation_px=float(_sigma_from_correlation(rho)))


def sigma_per_pixel(model: NoiseModel, reference_image: np.ndarray) -> np.ndarray:
    """(H, W, 3) expected standard deviation at each pixel from the level (mean of channels) of reference_image."""
    ref, _ = _as_float(reference_image)
    level = ref.mean(axis=2) if ref.ndim == 3 else ref
    levels = np.asarray(model.levels, dtype=np.float64).reshape(-1)
    sig = np.asarray(model.sigma_rgb, dtype=np.float64).reshape(-1, 3)
    order = np.argsort(levels)
    levels, sig = levels[order], sig[order]
    out = np.empty(level.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(level, levels, sig[:, c])   # constant outside the measured levels
    return out


def generate_grain(shape: Sequence[int], model: NoiseModel, reference_image: Optional[np.ndarray],
                   seed: int) -> np.ndarray:
    """Zero-mean float32 grain (H, W, 3) to add to a 0..1 encoded image.

    Gaussian; per-pixel sigma interpolated from the level of reference_image (None -> level 0.5); spatially
    correlated by the Gaussian kernel of `model.correlation_px`, renormalised to keep sigma. Deterministic for a seed.
    """
    H, W = int(shape[0]), int(shape[1])
    rng = np.random.default_rng(int(seed))
    k = gaussian_kernel(float(model.correlation_px))
    if k.size > 1:
        # generated with a margin of the kernel radius, then cropped: no border effect (constant variance)
        r = k.size // 2
        n = rng.standard_normal((H + 2 * r, W + 2 * r, 3), dtype=np.float32)
        k32 = k.astype(np.float32)
        n = cv2.sepFilter2D(n, -1, k32, k32, borderType=cv2.BORDER_REFLECT)[r:r + H, r:r + W]
        n *= np.float32(1.0 / np.sum(k * k))          # std after separable 2D filtering = Σk² (per axis product)
    else:
        n = rng.standard_normal((H, W, 3), dtype=np.float32)
    if reference_image is None:
        reference_image = np.full((H, W, 3), 0.5, dtype=np.float32)
    sig = sigma_per_pixel(model, reference_image)
    if sig.shape[:2] != (H, W):
        raise ValueError("reference_image must have the requested shape")
    return np.ascontiguousarray(n * sig, dtype=np.float32)
