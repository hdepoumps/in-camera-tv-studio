"""Closed-loop check of the real seam: the filmed backdrop against the extension plate, just below the seam.

The plate covers the whole camera image, including the TV area under the seam: there it is a direct prediction of
what the camera records of the filmed TV. Every model error (focus distance, panel blur, gain domain, colour
non-uniformity, TV-edge blur, overscan...) shows up as a difference between the two in a band of rows just below
the seam (`compositing.seam_check_band_px`, outside the feather and the presenter):

- colour: CIEDE2000 per pixel (mean, 95th percentile) and the mean Lab bias (filmed − plate);
- sharpness: ratio of the high-pass amplitudes (difference to a Gaussian blur of `HIGH_PASS_SIGMA_PX`) of the
  filmed TV and of the plate, the temporal noise of the filmed frames removed; not measured (None) when the
  backdrop has no detail there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from studio.contracts import Config, Seam

HIGH_PASS_SIGMA_PX = 2.0     # scale of the detail compared (camera pixels)
MIN_DETAIL_RATIO = 4.0       # the plate's detail must exceed the filmed noise this many times to be compared
MIN_PIXELS = 200
_LUMA = np.array([0.2126, 0.7152, 0.0722])


@dataclass
class SeamCheck:
    delta_e_mean: float
    delta_e_p95: float
    lab_bias: list[float] = field(default_factory=list)   # filmed − plate, mean L*, a*, b*
    sharpness_ratio: Optional[float] = None               # filmed / plate detail amplitude (None: not measured)
    pixels: int = 0


def band_mask(seam: Seam, shape: tuple[int, int], cfg: Config) -> np.ndarray:
    """bool (H, W): rows seam + band[0] .. seam + band[1] (below the seam) in every seam column."""
    h, w = shape
    lo, hi = cfg.compositing.seam_check_band_px
    pts = np.asarray(seam.points_px, np.float64)
    order = np.argsort(pts[:, 0])
    cols = np.arange(w)
    ys = np.interp(cols, pts[order, 0], pts[order, 1], left=np.nan, right=np.nan)
    rows = np.arange(h)[:, None]
    m = (rows >= ys[None, :] + lo) & (rows <= ys[None, :] + hi)
    return m & np.isfinite(ys)[None, :]


def _high_pass(lum: np.ndarray) -> np.ndarray:
    return lum - cv2.GaussianBlur(lum, (0, 0), HIGH_PASS_SIGMA_PX, borderType=cv2.BORDER_REPLICATE)


def _high_pass_noise_gain() -> float:
    """Σ k² of the high-pass kernel (variance gain on white noise)."""
    n = int(np.ceil(HIGH_PASS_SIGMA_PX * 8)) | 1
    delta = np.zeros((n, n), np.float64)
    delta[n // 2, n // 2] = 1.0
    return float(np.sum(_high_pass(delta) ** 2))


def check_seam(frames: Sequence[np.ndarray], plate_rgb: np.ndarray, seam: Seam, cfg: Config,
               exclude: Optional[np.ndarray] = None) -> Optional[SeamCheck]:
    """Compare the mean of the filmed frames (RGB uint8 or float) with the plate (float camera-encoded) in the band
    below the seam. `exclude`: (H, W) bool, True = not compared (probe, presenter). None when the band is empty."""
    from studio.color.delta_e import delta_e_2000, srgb_to_lab
    from studio.image_io import to_float

    stack = np.stack([to_float(np.asarray(f)).astype(np.float64) for f in frames])
    filmed = stack.mean(axis=0)
    plate = np.asarray(plate_rgb, np.float64)
    if plate.shape != filmed.shape:
        raise ValueError(f"plate {plate.shape} and frames {filmed.shape} differ")
    m = band_mask(seam, filmed.shape[:2], cfg)
    if exclude is not None:
        m &= ~np.asarray(exclude, bool)
    if m.sum() < MIN_PIXELS:
        return None
    a, b = filmed[m], plate[m]
    de = np.asarray(delta_e_2000(a, b), np.float64).reshape(-1)
    bias = (np.asarray(srgb_to_lab(a), np.float64).mean(axis=0) - np.asarray(srgb_to_lab(b), np.float64).mean(axis=0))

    ratio: Optional[float] = None
    lum_f, lum_p = filmed @ _LUMA, plate @ _LUMA
    e_film = float(np.mean(_high_pass(lum_f)[m] ** 2))
    e_plate = float(np.mean(_high_pass(lum_p)[m] ** 2))
    if len(stack) > 1:
        var_t = (stack @ _LUMA).var(axis=0, ddof=1) / len(stack)
        e_noise = float(np.mean(var_t[m])) * _high_pass_noise_gain()
    else:
        e_noise = 0.0
    if e_plate > MIN_DETAIL_RATIO * max(e_noise, 1e-9):
        ratio = float(np.sqrt(max(e_film - e_noise, 0.0) / e_plate))
    return SeamCheck(delta_e_mean=float(de.mean()), delta_e_p95=float(np.percentile(de, 95)),
                     lab_bias=[float(v) for v in bias], sharpness_ratio=ratio, pixels=int(m.sum()))


def seam_check_ok(result: SeamCheck, cfg: Config) -> bool:
    th = cfg.thresholds
    ok = result.delta_e_mean < th.delta_e_mean_max and result.delta_e_p95 < th.delta_e_max
    r = result.sharpness_ratio
    if r is not None:
        ok = ok and 1.0 / th.seam_sharpness_ratio_max < r < th.seam_sharpness_ratio_max
    return bool(ok)
