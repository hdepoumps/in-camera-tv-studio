"""CIEDE2000 colour difference between encoded sRGB colours (sRGB -> XYZ D65 -> Lab D65), via colour-science."""
from __future__ import annotations

import warnings

import numpy as np


def _as_float(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.uint8:
        return x.astype(np.float64) / 255.0
    if x.dtype == np.uint16:
        return x.astype(np.float64) / 65535.0
    return x.astype(np.float64)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Encoded sRGB in [0, 1] (..., 3) -> CIE Lab (D65, L* in 0..100). uint8 / uint16 accepted."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import colour

        d65 = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
        xyz = colour.sRGB_to_XYZ(_as_float(rgb), illuminant=d65, apply_cctf_decoding=True)
        return np.asarray(colour.XYZ_to_Lab(xyz, illuminant=d65), dtype=np.float64)


def delta_e_2000(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    """Element-wise CIEDE2000 between two encoded sRGB arrays (..., 3); returns float64 of shape (...)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import colour

        return np.asarray(colour.delta_E(srgb_to_lab(rgb_a), srgb_to_lab(rgb_b), method="CIE 2000"),
                          dtype=np.float64)


def stats(de: np.ndarray) -> dict[str, float]:
    """Statistics of a set of ΔE values: mean, max, p95 and count of finite values.

    Non-finite values are ignored; an empty set gives zeros with count 0 (no NaN: results are stored as JSON).
    """
    d = np.asarray(de, dtype=np.float64).reshape(-1)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"mean": 0.0, "max": 0.0, "p95": 0.0, "count": 0}
    return {"mean": float(d.mean()), "max": float(d.max()), "p95": float(np.percentile(d, 95)),
            "count": int(d.size)}
