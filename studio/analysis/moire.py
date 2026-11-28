"""Moire measurement on the fine-line pattern (1-2 TV-pixel lines).

With enough optical blur on the panel the filmed pattern comes out uniform; otherwise aliasing (TV pixel grid
against the sensor grid) creates low-frequency beats. The pattern image is normalised by a flat of the same mean
level (removes vignetting and non-uniformity), in linear light; a band-pass is applied (light blur against noise,
division by a strongly smoothed trend); the score is the relative standard deviation of the result over the mask.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from studio.analysis._utils import bool_mask, erode, level, masked_blur, mean_image
from studio.contracts import Config, MoireResult
from studio.image_io import srgb_to_linear

# Presenter-facing messages (English keys, translated at display time by studio.i18n.tr).
MOIRE_VISIBLE = ("Moire is visible on the filmed TV: move away from the screen (bring the chair a few centimetres "
                 "towards the camera), keep the focus on yourself, then measure again.")
MOIRE_UNREADABLE = "The moire pattern cannot be read: check that the TV is fully visible, then measure again."

# Algorithm parameters (not hardware values).
NOISE_SIGMA_PX = 1.0          # light blur against sensor noise
TREND_SIGMA_FRACTION = 0.03   # trend blur, as a fraction of the smaller image side
_MIN_PIXELS = 100


def moire_map(pattern_image: Any, reference_image: Any, mask: Any, *, noise_sigma_px: float = NOISE_SIGMA_PX,
              trend_sigma_fraction: float = TREND_SIGMA_FRACTION) -> tuple[np.ndarray, np.ndarray]:
    """(relative band-pass map (H, W), usable mask (H, W)). Images: one image, a Frame or a list (averaged)."""
    pat = level(srgb_to_linear(mean_image(pattern_image)))
    ref = level(srgb_to_linear(mean_image(reference_image)))
    if pat.shape != ref.shape:
        raise ValueError("pattern_image and reference_image must have the same size")
    m = bool_mask(mask, pat.shape) & (ref > 1e-4) & np.isfinite(pat) & np.isfinite(ref)
    ratio = np.where(m, pat / np.maximum(ref, 1e-4), 0.0).astype(np.float32)
    trend_sigma = max(trend_sigma_fraction * min(pat.shape), 3 * noise_sigma_px + 1)
    fine = masked_blur(ratio, m, noise_sigma_px)
    trend = masked_blur(ratio, m, trend_sigma)
    bp = np.where(m & (trend > 1e-6), fine / np.maximum(trend, 1e-6) - 1.0, 0.0).astype(np.float32)
    # the mask border is left out: both normalised blurs are less reliable there
    usable = erode(m, int(np.ceil(2 * noise_sigma_px)) + 1)
    return bp, usable


def analyze(pattern_image: Any, reference_image: Any, mask: Any, cfg: Config) -> MoireResult:
    """Moire score (relative std); ok if < thresholds.moire_score_max, otherwise an English instruction."""
    bp, usable = moire_map(pattern_image, reference_image, mask)
    if usable.sum() < _MIN_PIXELS:
        return MoireResult(score=0.0, ok=False, instruction=MOIRE_UNREADABLE)
    score = float(np.std(bp[usable].astype(np.float64)))
    ok = score < float(cfg.thresholds.moire_score_max)
    return MoireResult(score=score, ok=bool(ok), instruction=None if ok else MOIRE_VISIBLE)
