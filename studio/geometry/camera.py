"""Camera model: initial estimate and ChArUco calibration (ARCHITECTURE.md §1)."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from studio.contracts import CameraModel, Config
from studio.geometry import GeometryError


class CalibrationError(GeometryError):
    """The ChArUco calibration does not have enough usable views."""


def estimated_camera(cfg: Config) -> CameraModel:
    """Camera before calibration: fx = fy = focal_px_estimate · height/1920, centred principal point, no distortion."""
    cam = cfg.hardware.camera
    width, height = cam.resolution_px
    f = cam.focal_px_estimate * height / 1920.0
    K = [[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]]
    return CameraModel(width=width, height=height, K=K, dist=[0.0] * 5, source="estimate")


def to_gray(image: np.ndarray) -> np.ndarray:
    """RGB (or already grey) image, uint8 or float in [0, 1] -> uint8 grey for the OpenCV detectors."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        scale = 255.0 if np.issubdtype(img.dtype, np.floating) else 255.0 / 65535.0
        img = np.clip(np.rint(img.astype(np.float32) * scale), 0, 255).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
    return np.ascontiguousarray(img)


def detect_charuco(image: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """ChArUco corners of one image: (object points (N, 3) in metres in the board frame, image points (N, 2))."""
    from studio.patterns.layout import charuco_board

    board = charuco_board(cfg).board
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(to_gray(image))
    if corners is None or ids is None or len(ids) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    obj, img = board.matchImagePoints(corners, ids)
    if obj is None or img is None:
        return np.zeros((0, 3)), np.zeros((0, 2))
    return np.asarray(obj, np.float64).reshape(-1, 3), np.asarray(img, np.float64).reshape(-1, 2)


def calibrate_charuco(images: Sequence[np.ndarray], cfg: Config, min_corners_per_view: int = 8,
                      min_views: int = 3, fix_k3: bool = True) -> tuple[CameraModel, float]:
    """Calibrate K and the distortion from RGB images of the ChArUco board filmed from several angles.

    Returns (CameraModel with source "charuco", RMS reprojection error in pixels). `fix_k3` avoids over-fitting
    k3 (long lens, little distortion). Raises CalibrationError when there are not enough usable views.
    """
    if not images:
        raise CalibrationError("No ChArUco image was provided.")
    h, w = np.asarray(images[0]).shape[:2]
    objects, points = [], []
    for img in images:
        if np.asarray(img).shape[:2] != (h, w):
            raise ValueError("All ChArUco images must have the same size.")
        obj, pts = detect_charuco(img, cfg)
        if len(obj) >= min_corners_per_view:
            objects.append(obj.astype(np.float32).reshape(-1, 1, 3))
            points.append(pts.astype(np.float32).reshape(-1, 1, 2))
    if len(objects) < min_views:
        raise CalibrationError("Only {usable} usable ChArUco view(s) out of {total} (minimum {minimum}): "
                               "film the board from more angles.",
                               usable=len(objects), total=len(images), minimum=min_views)
    # Initial guess: the estimated focal length, scaled to the actual image height.
    est = estimated_camera(cfg)
    f0 = est.K_np()[0, 0] * h / est.height
    K0 = np.array([[f0, 0, (w - 1) / 2.0], [0, f0, (h - 1) / 2.0], [0, 0, 1]], dtype=np.float64)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if fix_k3:
        flags |= cv2.CALIB_FIX_K3
    criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)
    rms, K, dist, _, _ = cv2.calibrateCamera(objects, points, (w, h), K0, np.zeros(5), flags=flags,
                                             criteria=criteria)
    dist = np.asarray(dist, np.float64).ravel()
    dist5 = np.zeros(5)
    dist5[:min(5, len(dist))] = dist[:5]
    model = CameraModel(width=w, height=h, K=np.asarray(K, np.float64).tolist(), dist=dist5.tolist(),
                        rms_px=float(rms), source="charuco")
    return model, float(rms)


def undistort_px(points_px: np.ndarray, camera: CameraModel) -> np.ndarray:
    """(N, 2) RAW camera pixels -> (N, 2) undistorted camera pixels (same K)."""
    p = np.asarray(points_px, np.float64).reshape(-1, 1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    if not np.any(camera.dist_np()):
        return p.reshape(-1, 2).copy()
    K = camera.K_np()
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-14)
    return cv2.undistortPoints(p, K, camera.dist_np(), P=K, criteria=crit).reshape(-1, 2)


def normalized_rays(points_px: np.ndarray, camera: CameraModel) -> np.ndarray:
    """(N, 2) RAW camera pixels -> (N, 2) normalised undistorted coordinates (x/z, y/z)."""
    und = undistort_px(points_px, camera)
    K = camera.K_np()
    return np.column_stack([(und[:, 0] - K[0, 2]) / K[0, 0], (und[:, 1] - K[1, 2]) / K[1, 1]])
