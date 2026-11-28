"""Colour model of the seam: input-domain uniformity gain, 3D LUT of the centre, seam correction (ARCHITECTURE §2).

What the camera records at pixel p of a TV signal x (encoded sRGB, the image sent to the TV) is modelled as

    camera(p, x) = LUT( S( enc( G_in(p) · dec(x) ) ) )

- dec / enc: sRGB decode / encode (the light the panel emits, up to its own transfer curve);
- G_in(p), per channel: the uniformity gain (lens vignetting, panel non-uniformity and tint) applied to the LIGHT,
  before the camera's non-linear curve (shoulder, matrix): a gain applied after the curve would be wrong in the
  highlights. It is measured on the filmed flats by inverting the centre response (`light_from_camera`);
- LUT: the 3D LUT of the reference centre (input: gain-corrected signal, output: camera-encoded RGB);
- S: the seam correction, per channel `enc(a · dec(x)^γ)`, fitted on the patches repeated along the top edge
  (`top_band`): the panel seen from the camera under a different vertical angle near its top edge has another
  gamma and tint than at its centre; the plate only matters at the seam, so it uses S. Pulled towards identity by
  `color.seam_correction_prior`.

Functions take the LUT application `apply_fn(image, lut)` as an argument (default `studio.color.lut.apply_lut`).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.optimize import least_squares

from studio.contracts import Config
from studio.image_io import linear_to_srgb, srgb_to_linear

ApplyFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
IDENTITY = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])   # seam correction rows: gain a, exponent γ (per channel)
GRAY_SAMPLES = 257
_MIN_LEVEL = 1e-4


def _apply(apply_fn: Optional[ApplyFn]) -> ApplyFn:
    if apply_fn is None:
        from studio.color.lut import apply_lut
        return apply_lut
    return apply_fn


def predict(lut: np.ndarray, x: np.ndarray, apply_fn: Optional[ApplyFn] = None) -> np.ndarray:
    """LUT applied to signals (N, 3) -> (N, 3) float64."""
    out = _apply(apply_fn)(np.asarray(x, np.float32).reshape(-1, 1, 3), lut)
    return np.asarray(out, np.float64).reshape(-1, 3)


def light_from_camera(lut: np.ndarray, apply_fn: Optional[ApplyFn] = None) -> Callable[[np.ndarray], np.ndarray]:
    """Inverse of the centre response on the grey axis, per channel: camera-encoded values (..., 3) -> the light
    dec(g) of the grey g that the centre would record so (monotone interpolation; clipped to the measured range)."""
    g = np.linspace(0.0, 1.0, GRAY_SAMPLES)
    resp = predict(lut, np.stack([g, g, g], axis=1), apply_fn)
    resp = np.maximum.accumulate(resp, axis=0)           # monotone
    light = srgb_to_linear(g.astype(np.float32)).astype(np.float64)

    def to_light(image: np.ndarray) -> np.ndarray:
        img = np.asarray(image, np.float64)
        out = np.empty(img.shape, np.float64)
        for c in range(3):
            r = resp[:, c] + np.arange(GRAY_SAMPLES) * 1e-9   # strictly increasing for np.interp
            out[..., c] = np.interp(img[..., c], r, light)
        return out.astype(np.float32)

    return to_light


def with_gain(x: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """enc(G · dec(x)) per channel, clipped to the LUT domain; `gain` (..., 3) or (...,) broadcast to `x`."""
    g = np.asarray(gain, np.float32)
    v = np.asarray(x, np.float32)
    if g.ndim == v.ndim - 1:
        g = g[..., None]
    g = np.where(np.isfinite(g) & (g > 0), g, np.float32(1.0))
    return np.clip(linear_to_srgb(np.clip(srgb_to_linear(v) * g, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)


def apply_seam_correction(x: np.ndarray, params: Optional[np.ndarray]) -> np.ndarray:
    """enc(a · dec(x)^γ) per channel (params (2, 3): a, γ); identity when `params` is None."""
    v = np.asarray(x, np.float32)
    if params is None:
        return v
    p = np.asarray(params, np.float64).reshape(2, 3)
    lin = np.maximum(srgb_to_linear(v).astype(np.float64), 0.0)
    out = p[0] * np.power(np.maximum(lin, _MIN_LEVEL), p[1])
    out = np.where(lin > 0, out, 0.0)
    return np.clip(linear_to_srgb(np.clip(out, 0.0, 1.0).astype(np.float32)), 0.0, 1.0).astype(np.float32)


def fit_seam_correction(x_in: np.ndarray, measured: np.ndarray, lut: np.ndarray, cfg: Config,
                        apply_fn: Optional[ApplyFn] = None) -> Optional[np.ndarray]:
    """Seam correction (2, 3) minimising the error of LUT(S(x_in)) against the top-band measurements, pulled
    towards identity by `color.seam_correction_prior` (relative to the number of patches). None without data."""
    x = np.asarray(x_in, np.float64).reshape(-1, 3)
    y = np.asarray(measured, np.float64).reshape(-1, 3)
    if len(x) < 6:
        return None
    prior = float(cfg.color.seam_correction_prior) * np.sqrt(len(x))

    def residuals(p: np.ndarray) -> np.ndarray:
        params = p.reshape(2, 3)
        pred = predict(lut, apply_seam_correction(x, params), apply_fn)
        return np.concatenate([(pred - y).ravel(), prior * (params - IDENTITY).ravel()])

    res = least_squares(residuals, IDENTITY.ravel(), bounds=([0.5] * 3 + [0.7] * 3, [1.5] * 3 + [1.4] * 3),
                        method="trf", x_scale=0.05)
    return res.x.reshape(2, 3)


def predict_camera(lut: np.ndarray, sent: np.ndarray, gains: np.ndarray, seam: Optional[np.ndarray] = None,
                   apply_fn: Optional[ApplyFn] = None) -> np.ndarray:
    """What the camera records of the signals `sent` (N, 3) at pixels of gain `gains` (N, 3), with or without the
    seam correction."""
    return predict(lut, apply_seam_correction(with_gain(sent, gains), seam), apply_fn)
