"""Exposure advice on the stream: clipping, face under- or over-exposure.

The camera settings stay fixed (1/50 shutter against flicker): we act on the ISO for the whole image and on the ring
light for the face. Instructions are English `Instruction`s with params (translated at display time), with a usual
ISO step when the current ISO is known.

Thresholds: `cfg.thresholds.exposure_*` when the shared model defines them (see DEFAULTS), else the defaults below.
The current ISO: the `current_iso` argument, else `cfg.hardware.camera.iso` when it exists.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from studio.analysis._utils import as_float, roi_mask
from studio.contracts import Config, Instruction
from studio.image_io import srgb_to_linear

# Usual ISO steps (third stops).
ISO_STEPS = (50, 64, 80, 100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000, 1250, 1600, 2000, 2500, 3200,
             4000, 5000, 6400, 8000, 10000, 12800)

# Fallback thresholds, used until they are added to ThresholdsConfig / config/studio.yaml.
DEFAULTS = {
    "exposure_clip_fraction_max": 0.002,        # tolerated fraction of clipped pixels in the image (face excluded)
    "exposure_face_clip_fraction_max": 0.001,   # tolerated fraction on the face
    "exposure_clip_level": 0.98,                # encoded value considered clipped
    "exposure_face_min": 0.42,                  # median encoded luma of the face (≈ L* 45)
    "exposure_face_max": 0.72,                  # (≈ L* 75)
    "exposure_face_target": 0.56,
    "exposure_image_min": 0.25,                 # median encoded luma of the whole image
    "exposure_image_max": 0.70,
}

STEP = "exposure"

# Presenter-facing messages (English keys, translated at display time by studio.i18n.tr).
CLIPPED_ISO = "The image is clipped ({pct} % of the pixels): lower the ISO to {iso}, then restart the calibration."
CLIPPED_EV = ("The image is clipped ({pct} % of the pixels): lower the ISO by about {ev} stops, then restart the "
              "calibration.")
OVER_ISO = "The image is overexposed: lower the ISO to {iso}, then restart the calibration."
OVER_EV = "The image is overexposed: lower the ISO by about {ev} stops, then restart the calibration."
UNDER_ISO = "The image is underexposed: raise the ISO to {iso}, then restart the calibration."
UNDER_EV = "The image is underexposed: raise the ISO by about {ev} stops, then restart the calibration."
FACE_CLIPPED = "Your face is clipped: dim the ring light by about {pct} % (or move it slightly away)."
FACE_OVER = "Your face is overexposed: dim the ring light by about {pct} % (or move it slightly away)."
FACE_UNDER = "Your face is underexposed: brighten the ring light by about {pct} %."
FACE_UNDER_FAR = "Your face is underexposed: brighten the ring light by about {pct} % (or move it closer)."
EXPOSURE_OK = "Exposure is correct."

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_MIN_CLIP_EV = -1.0 / 3.0       # clipping always asks for at least a third of a stop
_CLIP_TARGET_RATIO = 0.9        # the 99.5th percentile is brought to this fraction of the clip level
_MAX_DIM_FACTOR_CLIPPED = 0.8   # a clipped face asks for at least -20 %
_CLOSER_FACTOR = 2.0            # above this brightening factor, also suggest moving the light closer


def _threshold(cfg: Config, name: str) -> float:
    return float(getattr(cfg.thresholds, name, DEFAULTS[name]))


def iso_step(iso: float) -> int:
    """Nearest usual ISO step (on a log scale)."""
    p = np.asarray(ISO_STEPS, dtype=np.float64)
    return int(p[np.argmin(np.abs(np.log(p) - np.log(max(float(iso), 1e-3))))])


def _luma(img: np.ndarray) -> np.ndarray:
    return (img @ _LUMA) if img.ndim == 3 else img


def _ev(current_level: float, target_level: float) -> float:
    """Exposure difference (stops) to go from the current encoded level to the target level."""
    a = float(srgb_to_linear(np.float32(max(current_level, 1e-4))))
    c = float(srgb_to_linear(np.float32(target_level)))
    return float(np.log2(c / a))


def _target_iso(ev: float, current_iso: float) -> int:
    target = iso_step(current_iso * 2.0 ** ev)
    if target == iso_step(current_iso):   # always move by at least one step
        i = ISO_STEPS.index(target) + (-1 if ev < 0 else 1)
        target = ISO_STEPS[int(np.clip(i, 0, len(ISO_STEPS) - 1))]
    return int(target)


def _iso_instruction(ev: float, current_iso: Optional[float], with_iso: str, with_ev: str, level: str,
                     **params: Any) -> Instruction:
    if current_iso:
        return Instruction(text=with_iso, level=level, step=STEP,
                           params={**params, "iso": _target_iso(ev, current_iso)})
    return Instruction(text=with_ev, level=level, step=STEP, params={**params, "ev": round(abs(ev), 1)})


def exposure_advice(image: Any, roi: Optional[Any], cfg: Config, *,
                    current_iso: Optional[float] = None) -> list[Instruction]:
    """Exposure instructions for an image (H, W, 3); roi = the face: (x, y, width, height), an (H, W) mask or None.

    Always returns at least one Instruction (EXPOSURE_OK at level "info" when nothing is wrong).
    """
    img = as_float(image)
    H, W = img.shape[:2]
    if current_iso is None:
        current_iso = getattr(cfg.hardware.camera, "iso", None)
    Y = _luma(img)
    clip_level = _threshold(cfg, "exposure_clip_level")
    clipped = (img.max(axis=2) if img.ndim == 3 else img) >= clip_level
    out: list[Instruction] = []

    face = None if roi is None else roi_mask(roi, (H, W))
    if face is not None and not face.any():
        face = None
    outside = ~face if face is not None else np.ones((H, W), dtype=bool)
    clipped_outside = float(clipped[outside].mean()) if outside.any() else 0.0
    median_image = float(np.median(Y[outside])) if outside.any() else float(np.median(Y))

    # 1) whole image: clipping or global exposure -> ISO
    if clipped_outside > _threshold(cfg, "exposure_clip_fraction_max"):
        ev = min(_ev(float(np.percentile(Y, 99.5)), clip_level * _CLIP_TARGET_RATIO), _MIN_CLIP_EV)
        out.append(_iso_instruction(ev, current_iso, CLIPPED_ISO, CLIPPED_EV, "alert",
                                    pct=round(100.0 * clipped_outside, 1)))
    elif median_image > _threshold(cfg, "exposure_image_max"):
        ev = _ev(median_image, _threshold(cfg, "exposure_image_max"))
        out.append(_iso_instruction(ev, current_iso, OVER_ISO, OVER_EV, "action"))
    elif median_image < _threshold(cfg, "exposure_image_min"):
        ev = _ev(median_image, _threshold(cfg, "exposure_image_min"))
        out.append(_iso_instruction(ev, current_iso, UNDER_ISO, UNDER_EV, "action"))

    # 2) face: ring light (the TV does not change with the ring light, the face does)
    if face is not None:
        med = float(np.median(Y[face]))
        target = _threshold(cfg, "exposure_face_target")
        face_clipped = float(clipped[face].mean()) > _threshold(cfg, "exposure_face_clip_fraction_max")
        if face_clipped or med > _threshold(cfg, "exposure_face_max"):
            factor = 2.0 ** _ev(med, target)
            if face_clipped:
                factor = min(factor, _MAX_DIM_FACTOR_CLIPPED)
            out.append(Instruction(text=FACE_CLIPPED if face_clipped else FACE_OVER,
                                   level="alert" if face_clipped else "action", step=STEP,
                                   params={"pct": int(round(100 * (1 - factor)))}))
        elif med < _threshold(cfg, "exposure_face_min"):
            factor = 2.0 ** _ev(med, target)
            out.append(Instruction(text=FACE_UNDER_FAR if factor > _CLOSER_FACTOR else FACE_UNDER, level="action",
                                   step=STEP, params={"pct": int(round(100 * (factor - 1)))}))
    if not out:
        out.append(Instruction(text=EXPOSURE_OK, level="info", step=STEP))
    return out
