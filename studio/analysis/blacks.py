""""Blacks and reflections" test: the TV shows black, ring light on.

If light reaches the screen, the filmed black rises (washed out) and/or localised blotches (reflections) appear.
Measurements are camera-encoded (0..1). With a reference image (the same black without the ring light, or the black
of the previous calibration), lift and blotches are measured on the difference, which removes the panel's own
non-uniformity.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from studio.analysis._utils import bool_mask, erode, level, masked_blur, mean_image
from studio.contracts import BlackResult, Config

# Presenter-facing messages (English keys, translated at display time by studio.i18n.tr).
BLACKS_LIFTED = ("Move the ring light: it is lighting the screen and the blacks are lifted. Place it more to the "
                 "side, aimed at you and not at the TV, switch off or cover other lights aimed at the panel, then "
                 "run the test again.")
REFLECTION_VISIBLE = ("A reflection is visible on the screen: move the ring light or the bright object reflected in "
                      "the panel, then run the test again.")
TV_NOT_FOUND = "The TV area cannot be found for the black test: restart the calibration."

# Algorithm parameters (not hardware values).
SMOOTHING_FRACTION = 0.02    # blotch smoothing sigma, as a fraction of the smaller image side
_MIN_SMOOTHING_PX = 2.0
_MIN_PIXELS = 100


def analyze(black_image: Any, mask: Any, cfg: Config, reference_image: Optional[Any] = None, *,
            smoothing_fraction: float = SMOOTHING_FRACTION) -> BlackResult:
    """Mean level of the filmed black, lift (vs reference, else vs 0) and blotches (smoothed local non-uniformity).

    Images: one image, a Frame or a list (averaged). A blotch is a smoothed local excess over the median of the
    area larger than thresholds.black_lift_max. When both problems are present the lift message is returned (moving
    the ring light usually fixes both).
    """
    img = level(mean_image(black_image))
    H, W = img.shape
    m = bool_mask(mask, (H, W)) & np.isfinite(img)
    if m.sum() < _MIN_PIXELS:
        return BlackResult(mean_level=0.0, lift=0.0, blotches=False, ok=False, instruction=TV_NOT_FOUND)
    mean_level = float(np.mean(img[m]))
    if reference_image is not None:
        ref = level(mean_image(reference_image))
        if ref.shape != img.shape:
            raise ValueError("reference_image must have the size of black_image")
        diff = img - ref
        lift = float(np.mean(diff[m]))
    else:
        diff = img
        lift = mean_level
    threshold = float(cfg.thresholds.black_lift_max)

    sigma = max(smoothing_fraction * min(H, W), _MIN_SMOOTHING_PX)
    smooth = masked_blur(diff.astype(np.float32), m, sigma)
    usable = erode(m, int(np.ceil(sigma)))
    if usable.sum() < _MIN_PIXELS:
        usable = m
    excess = smooth[usable] - float(np.median(smooth[usable]))
    blotches = float(excess.max()) > threshold

    lifted = lift > threshold
    instruction = BLACKS_LIFTED if lifted else (REFLECTION_VISIBLE if blotches else None)
    return BlackResult(mean_level=mean_level, lift=lift, blotches=bool(blotches), ok=not (lifted or blotches),
                       instruction=instruction)
