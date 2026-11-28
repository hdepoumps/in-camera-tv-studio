"""Drift monitoring while shooting: camera moved, light changed.

- Camera: shift between the reference (calibration image) and the current frame by phase correlation
  (cv2.phaseCorrelate, Hann window) over the fixed area. Images are high-passed (edges) then weighted by a softened
  mask, so that the mask border (identical in both images) does not pull the shift towards zero.
- Light: CIEDE2000 of the median colour of the grey card (ROI) against the reference.
"""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from studio.analysis._utils import as_float, bool_mask, level, roi_mask
from studio.contracts import Config, DriftState

# Algorithm parameters (not hardware values).
HIGH_PASS_SIGMA_PX = 4.0
MASK_SOFTENING_PX = 8.0
REFINE_ITERATIONS = 6
REFINE_TOLERANCE_PX = 0.01


class DriftMonitor:
    """`reference`: calibration camera image; `fixed_mask`: (H, W) area with no person and no motion;
    `gray_card_roi`: (x, y, width, height) or (H, W) mask of the grey card, or None (no light check)."""

    def __init__(self, reference: Any, fixed_mask: Any, gray_card_roi: Optional[Any], cfg: Config, *,
                 high_pass_sigma_px: float = HIGH_PASS_SIGMA_PX, mask_softening_px: float = MASK_SOFTENING_PX,
                 iterations: int = REFINE_ITERATIONS, tolerance_px: float = REFINE_TOLERANCE_PX):
        self.cfg = cfg
        self._iterations = max(int(iterations), 1)
        self._tolerance_px = float(tolerance_px)
        ref = as_float(reference)
        self.shape = ref.shape[:2]
        m = bool_mask(fixed_mask, self.shape)
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            raise ValueError("fixed_mask is empty")
        margin = int(np.ceil(3 * mask_softening_px))
        H, W = self.shape
        self._box = (max(ys.min() - margin, 0), min(ys.max() + margin + 1, H),
                     max(xs.min() - margin, 0), min(xs.max() + margin + 1, W))
        y0, y1, x0, x1 = self._box
        mf = m[y0:y1, x0:x1].astype(np.float32)
        # softened mask, zero on its own border: no edge shared by both images
        mf = cv2.erode(mf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        self._weight = cv2.GaussianBlur(mf, (0, 0), mask_softening_px) * mf
        self._hp_sigma = float(high_pass_sigma_px)
        self._window = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_64F)
        self._ref = self._prepare(level(ref))
        self._card = None if gray_card_roi is None else roi_mask(gray_card_roi, self.shape)
        if self._card is not None and not self._card.any():
            self._card = None
        self._card_ref = None if self._card is None else self._card_color(ref)

    def _prepare(self, grey: np.ndarray) -> np.ndarray:
        y0, y1, x0, x1 = self._box
        g = grey[y0:y1, x0:x1].astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), self._hp_sigma)
        return (hp * self._weight).astype(np.float64)

    def _card_color(self, img: np.ndarray) -> np.ndarray:
        px = img[self._card].reshape(-1, img.shape[2] if img.ndim == 3 else 1)
        c = np.median(px, axis=0)
        return np.repeat(c, 3) if c.size == 1 else c

    def shift(self, image: Any) -> tuple[float, float, float]:
        """(dx, dy, response) of the frame relative to the reference, in camera pixels.

        phaseCorrelate's sub-pixel estimate is biased towards the nearest integer (and the fixed mask pulls towards
        zero): we refine by re-aligning the frame on the current estimate and measuring the residual again, whose
        fixed point (zero residual) is the true shift.
        """
        grey = level(as_float(image)).astype(np.float32)
        H, W = grey.shape
        ex = ey = 0.0
        response = 0.0
        for i in range(self._iterations):
            if i == 0:
                g = grey
            else:
                M = np.float32([[1, 0, -ex], [0, 1, -ey]])
                g = cv2.warpAffine(grey, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            (dx, dy), response = cv2.phaseCorrelate(self._ref, self._prepare(g), self._window)
            ex, ey = ex + dx, ey + dy
            if np.hypot(dx, dy) < self._tolerance_px:
                break
        return float(ex), float(ey), float(response)

    def check(self, image: Any) -> DriftState:
        """Compare a frame with the reference: camera shift (> thresholds.camera_drift_px) and grey-card ΔE2000
        (> thresholds.light_drift_delta_e)."""
        img = as_float(image)
        if img.shape[:2] != self.shape:
            raise ValueError("the frame does not have the size of the reference")
        dx, dy, _ = self.shift(img)
        d = float(np.hypot(dx, dy))
        moved = d > float(self.cfg.thresholds.camera_drift_px)
        de = None
        changed = False
        if self._card is not None:
            from studio.color.delta_e import delta_e_2000

            de = float(delta_e_2000(self._card_color(img)[None], self._card_ref[None])[0])
            changed = de > float(self.cfg.thresholds.light_drift_delta_e)
        return DriftState(camera_moved=bool(moved), shift_px=d, light_changed=bool(changed), gray_card_delta_e=de)
