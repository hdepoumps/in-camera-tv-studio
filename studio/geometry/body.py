"""Presenter body analysis: top of the head relative to the seam, and whether the bottom of the TV is hidden.

Face detection, in order of preference:
1. MediaPipe (if importable): face detection; the top of the skull is extrapolated above the box.
2. OpenCV: Haar cascade `haarcascade_frontalface_default.xml` (shipped with opencv, `cv2.data.haarcascades`).

Head-top heuristic: a face box (Haar or MediaPipe) spans roughly from the eyebrows to the chin; the top of the skull
(hair included) is estimated `head_top_ratio` × box height above the top of the box (0.45 by default, a cautious
value: it is better to overestimate the head height). The largest face is kept.
Margin = head top − seam y at the face abscissa (pixels, y down): positive = the head is below the seam (good),
negative = it crosses it.

Bottom of the TV hidden:
- if the projected bottom edge of the active area is entirely outside the image: True (framing);
- otherwise, if `expected_tv_image` (expected camera image of the TV, same size) is given: normalised correlation
  between the image and the expectation in the band of `band_height_px` rows just above the bottom edge; a low
  correlation (< `correlation_threshold`) means something (the table) hides the bottom: True; else False
  (uniform band: None, the correlation is undefined);
- otherwise: None (unknown).
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from studio.contracts import BodyAnalysis, CameraModel, Config, Seam, TVPose
from studio.geometry.camera import to_gray
from studio.geometry.pose import project_tv_points
from studio.geometry.seam import seam_y_at

# Heuristic defaults (not hardware values; see the module docstring and the contract gaps).
HEAD_TOP_RATIO = 0.45
BAND_HEIGHT_PX = 40
CORRELATION_THRESHOLD = 0.5
MIN_FACE_FRACTION = 0.04

Box = tuple[float, float, float, float]   # x, y, width, height in pixels


def _faces_mediapipe(image: np.ndarray) -> Optional[list[Box]]:
    """Face boxes via MediaPipe, or None when MediaPipe is missing or unusable."""
    try:
        import mediapipe as mp  # type: ignore
        solutions = mp.solutions.face_detection
    except Exception:
        return None
    try:
        H, W = image.shape[:2]
        with solutions.FaceDetection(model_selection=1, min_detection_confidence=0.5) as det:
            res = det.process(np.ascontiguousarray(image[..., :3]))
        out = []
        for d in (res.detections or []):
            b = d.location_data.relative_bounding_box
            out.append((b.xmin * W, b.ymin * H, b.width * W, b.height * H))
        return out
    except Exception:
        return None


def _faces_opencv(image: np.ndarray) -> Optional[list[Box]]:
    """Face boxes via the OpenCV Haar cascade, or None when the cascade cannot be loaded."""
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        return None
    gray = cv2.equalizeHist(to_gray(image))
    min_side = max(24, int(min(gray.shape) * MIN_FACE_FRACTION))
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    return [tuple(float(v) for v in b) for b in (boxes if len(boxes) else [])]


def head_top_from_face(box: Box, head_top_ratio: float = HEAD_TOP_RATIO) -> tuple[float, float]:
    """(x of the centre, y of the head top) estimated from a face box (x, y, width, height)."""
    x, y, w, h = box
    return x + w / 2.0, y - head_top_ratio * h


def head_margin_px(x_px: float, head_top_px: float, seam: Seam) -> float:
    """Head top − seam y at x (pixels, y down): positive = head below the seam."""
    return head_top_px - float(seam_y_at(seam, x_px))


def _tv_bottom_hidden(image: np.ndarray, camera: CameraModel, pose: TVPose, cfg: Config,
                      expected_tv_image: Optional[np.ndarray], band_height_px: int,
                      correlation_threshold: float) -> Optional[bool]:
    w, h = cfg.hardware.tv.active_area_m
    X = np.linspace(-w / 2, w / 2, 256)
    bottom = project_tv_points(np.column_stack([X, np.full_like(X, -h / 2), np.zeros_like(X)]), camera, pose)
    inside = ((bottom[:, 0] >= -0.5) & (bottom[:, 0] <= camera.width - 0.5)
              & (bottom[:, 1] >= -0.5) & (bottom[:, 1] <= camera.height - 0.5))
    if not inside.any():
        return True
    if expected_tv_image is None:
        return None
    if expected_tv_image.shape[:2] != image.shape[:2]:
        raise ValueError("expected_tv_image must have the size of the camera image.")
    Hh, Ww = image.shape[:2]
    xs = np.arange(Ww)
    order = np.argsort(bottom[:, 0])
    y_bottom = np.interp(xs, bottom[order, 0], bottom[order, 1], left=np.nan, right=np.nan)
    ys = np.arange(Hh)[:, None]
    band = (ys <= y_bottom[None, :]) & (ys > y_bottom[None, :] - band_height_px)
    if band.sum() < 16:
        return None
    a = to_gray(image).astype(np.float64)[band]
    b = to_gray(expected_tv_image).astype(np.float64)[band]
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    if den < 1e-9:
        return None
    return bool((a * b).sum() / den < correlation_threshold)


def analyze_body(image: np.ndarray, seam: Seam, camera: CameraModel, pose: TVPose, cfg: Config,
                 expected_tv_image: Optional[np.ndarray] = None, head_top_ratio: float = HEAD_TOP_RATIO,
                 band_height_px: int = BAND_HEIGHT_PX,
                 correlation_threshold: float = CORRELATION_THRESHOLD) -> BodyAnalysis:
    """Analyse the RGB camera image: face, head top, margin below the seam, bottom of the TV hidden.

    See the module docstring for the heuristics. `method` is "mediapipe", "opencv_haar" or "none".
    """
    boxes = _faces_mediapipe(image)
    method = "mediapipe"
    if boxes is None:
        boxes = _faces_opencv(image)
        method = "opencv_haar"
    if boxes is None:
        boxes, method = [], "none"

    top = margin = None
    if boxes:
        box = max(boxes, key=lambda bb: bb[2] * bb[3])
        x, top = head_top_from_face(box, head_top_ratio)
        margin = head_margin_px(x, top, seam)
    hidden = _tv_bottom_hidden(image, camera, pose, cfg, expected_tv_image, band_height_px, correlation_threshold)
    return BodyAnalysis(method=method, head_top_px=None if top is None else float(top),
                        margin_px=None if margin is None else float(margin), tv_bottom_hidden=hidden,
                        person_detected=bool(boxes))
