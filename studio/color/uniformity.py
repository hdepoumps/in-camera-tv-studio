"""Uniformity gain map G(x, y) (lens vignetting + panel non-uniformity), in linear light, G = 1 at the centre.

Measured on a filmed grey flat; smoothed by a robust 2D polynomial fit (Legendre basis, Tukey IRLS) of the log
gain over the valid area, then evaluated over the whole image (band above the TV included), with sane bounds.

`per_channel=True` fits R, G and B separately (colour non-uniformity of the panel, e.g. a warmer top edge) and
returns (H, W, 3). `to_light` converts the camera-encoded flat to the light domain where the gain applies
(`studio.color.model.light_from_camera`: the inverse of the centre response, so that the gain acts on the light
BEFORE the camera curve); default: sRGB decode.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np
from numpy.polynomial import legendre

from studio.contracts import Config
from studio.image_io import srgb_to_linear

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Algorithm parameters (not hardware values).
POLY_DEGREE = 4            # total degree of the 2D polynomial of log G
BLOCK_PX = 8               # the flat is averaged over BLOCK_PX x BLOCK_PX blocks before fitting
CENTER_FRACTION = 0.15     # size of the reference centre, as a fraction of the valid area's extent
IRLS_ITERATIONS = 8
TUKEY_C = 4.685
LOWER_BOUND_REL = 0.6      # extrapolated gains are limited to [LOWER · min, UPPER · max] of the valid-area gains
UPPER_BOUND_REL = 1.15
_MIN_PIXELS = 16
_MIN_CENTER_PIXELS = 50


def _light(image: Any, to_light: Optional[Callable[[np.ndarray], np.ndarray]]) -> np.ndarray:
    from studio.color.patches import temporal_mean

    img = temporal_mean(image)
    return np.asarray((to_light or srgb_to_linear)(img), dtype=np.float32)


def _linear_luminance(image: Any, to_light: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> np.ndarray:
    lin = _light(image, to_light)
    if lin.ndim == 3:
        return (lin @ _LUMA).astype(np.float32)
    return lin.astype(np.float32)


def _basis(xn: np.ndarray, yn: np.ndarray, degree: int) -> np.ndarray:
    """2D Legendre basis of total degree ≤ degree, columns (..., n_terms)."""
    v = legendre.legvander2d(xn, yn, [degree, degree])
    keep = [i * (degree + 1) + j for i in range(degree + 1) for j in range(degree + 1) if i + j <= degree]
    return v[..., keep]


def _normalised(xs: np.ndarray, ys: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixels -> about [-1, 1] over the whole image (same scale in x and y for an isotropic polynomial)."""
    half = max(width, height) / 2.0
    return (xs - (width - 1) / 2.0) / half, (ys - (height - 1) / 2.0) / half


def gain_map(flat_image: Any, valid_mask: np.ndarray, cfg: Config, *, degree: int = POLY_DEGREE,
             block_px: int = BLOCK_PX, center_fraction: float = CENTER_FRACTION,
             iterations: int = IRLS_ITERATIONS, per_channel: bool = False,
             to_light: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> np.ndarray:
    """float32 (H, W) multiplicative gain in linear light, = 1 (median) at the centre of the valid area
    ((H, W, 3), one fit per channel, with `per_channel`).

    flat_image: image (or list, averaged) of a filmed grey flat; valid_mask: (H, W), True = TV visible and not hidden.
    The map is bounded to [LOWER_BOUND_REL · min, UPPER_BOUND_REL · max] of the fitted gains over the valid area
    (a polynomial can diverge far from the data). An empty mask gives a map of ones.
    """
    del cfg   # no hardware value needed; kept for the public API
    if per_channel:
        light = _light(flat_image, to_light)
        if light.ndim == 3:
            return np.stack([_fit_gain(light[..., c], valid_mask, degree, block_px, center_fraction, iterations)
                             for c in range(light.shape[2])], axis=2)
        g = _fit_gain(light, valid_mask, degree, block_px, center_fraction, iterations)
        return np.repeat(g[..., None], 3, axis=2)
    return _fit_gain(_linear_luminance(flat_image, to_light), valid_mask, degree, block_px, center_fraction,
                     iterations)


def _fit_gain(Y: np.ndarray, valid_mask: np.ndarray, degree: int, block_px: int, center_fraction: float,
              iterations: int) -> np.ndarray:
    """Robust smooth fit of one gain channel (see `gain_map`)."""
    H, W = Y.shape
    m = np.asarray(valid_mask)
    m = (m > 0.5) if m.dtype != bool else m
    if m.shape != (H, W):
        raise ValueError("valid_mask must have the size of the image")
    m = m & np.isfinite(Y) & (Y > 0)
    if m.sum() < _MIN_PIXELS:
        return np.ones((H, W), dtype=np.float32)

    # Block reduction: mean of the valid pixels of each fully valid block.
    hb, wb = H // block_px, W // block_px
    Yc = Y[:hb * block_px, :wb * block_px].reshape(hb, block_px, wb, block_px)
    mc = m[:hb * block_px, :wb * block_px].reshape(hb, block_px, wb, block_px)
    n_block = mc.sum(axis=(1, 3))
    s_block = np.where(mc, Yc, 0).sum(axis=(1, 3))
    block_ok = n_block == block_px * block_px
    if block_ok.sum() < _MIN_PIXELS:
        block_ok = n_block > 0
    yb, xb = np.nonzero(block_ok)
    val = s_block[block_ok] / n_block[block_ok]
    cx = xb * block_px + (block_px - 1) / 2.0
    cy = yb * block_px + (block_px - 1) / 2.0

    # Reference: median of the valid pixels near the centroid of the valid area.
    ym, xm = np.nonzero(m)
    gx, gy = xm.mean(), ym.mean()
    rx = max((xm.max() - xm.min()) * center_fraction / 2, 2.0)
    ry = max((ym.max() - ym.min()) * center_fraction / 2, 2.0)
    center = (np.abs(xm - gx) <= rx) & (np.abs(ym - gy) <= ry)
    while center.sum() < _MIN_CENTER_PIXELS and rx < W:
        rx, ry = rx * 1.5, ry * 1.5
        center = (np.abs(xm - gx) <= rx) & (np.abs(ym - gy) <= ry)
    ref = float(np.median(Y[ym[center], xm[center]]))

    target = np.log(val / ref)
    xn, yn = _normalised(cx, cy, W, H)
    B = _basis(xn, yn, degree)
    weights = np.ones_like(target)
    coef = np.zeros(B.shape[1])
    for _ in range(max(int(iterations), 1)):
        sw = np.sqrt(weights)
        coef, *_ = np.linalg.lstsq(B * sw[:, None], target * sw, rcond=None)
        r = target - B @ coef
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6
        u = r / (TUKEY_C * mad)
        weights = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
        if weights.sum() < B.shape[1] * 2:
            break

    # Evaluate on a reduced grid then upsample bilinearly (fast); renormalise so that the centre is 1.
    step = max(block_px // 2, 1)
    ys_e = np.arange(0, H + step, step, dtype=np.float64)
    xs_e = np.arange(0, W + step, step, dtype=np.float64)
    XX, YY = np.meshgrid(xs_e, ys_e)
    xe, ye = _normalised(XX, YY, W, H)
    log_g = (_basis(xe, ye, degree) @ coef).astype(np.float32)
    map_x, map_y = np.meshgrid(np.arange(W, dtype=np.float32) / step, np.arange(H, dtype=np.float32) / step)
    G = np.exp(cv2.remap(log_g, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))

    G = G / float(np.median(G[ym[center], xm[center]]))
    g_valid = G[m]
    low = LOWER_BOUND_REL * float(g_valid.min())
    high = UPPER_BOUND_REL * float(g_valid.max())
    return np.clip(G, low, high).astype(np.float32)


def combine(maps: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """Weighted (geometric) mean of several gain maps (e.g. the 18 % and 50 % flats); each one is 1 at the centre."""
    if not maps:
        raise ValueError("no map")
    stack = np.stack([np.asarray(c, dtype=np.float64) for c in maps])
    w = np.ones(len(maps)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.exp(np.tensordot(w, np.log(np.clip(stack, 1e-6, None)), axes=1)).astype(np.float32)


def sample(gain: np.ndarray, points_px: np.ndarray) -> np.ndarray:
    """Values of the map (bilinear, OpenCV pixel convention) at points (N, 2) in raw camera pixels."""
    p = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
    if p.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    return cv2.remap(np.asarray(gain, dtype=np.float32), p[..., 0], p[..., 1], interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).reshape(-1)
