"""Extraction of the filmed colour patches ("patches" pattern) from the raw (distorted) camera image.

Each patch (TV pixels, OpenCV convention) is reduced to its inner square (`inner_fraction` of the side), mapped
TV pixels -> undistorted camera pixels by H, then distorted (K⁻¹ then cv2.projectPoints with dist), rasterised, and
averaged robustly (trimmed mean). Patch metadata follows ARCHITECTURE.md §4:
`pattern.meta["patches"] = [{"center_px": [u, v], "half_side_px": float, "rgb": [r, g, b], "index": int,
"top_band": bool}]`.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, Pattern

# Algorithm parameters (not hardware values): the spec asks for the inner 60 % square of each patch.
INNER_FRACTION = 0.6
TRIM_PROPORTION = 0.1      # fraction of values removed at each end, per channel
MIN_PIXELS = 4             # a patch covering fewer camera pixels is invalid
_SUBPIXEL_BITS = 4


def as_float(img: Any) -> np.ndarray:
    """float32 image in [0, 1] from uint8 / uint16 / float arrays; a `Frame` (has `.image`) is accepted."""
    im = np.asarray(getattr(img, "image", img))
    if im.dtype == np.uint8:
        return im.astype(np.float32) / 255.0
    if im.dtype == np.uint16:
        return im.astype(np.float32) / 65535.0
    return im.astype(np.float32)


def temporal_mean(images: Any) -> np.ndarray:
    """float32 (H, W[, 3]) image: one image or Frame, or the mean of a list of images / Frames."""
    if isinstance(images, (list, tuple)):
        if not images:
            raise ValueError("empty image list")
        acc = np.zeros_like(as_float(images[0]), dtype=np.float64)
        for im in images:
            acc += as_float(im)
        return (acc / len(images)).astype(np.float32)
    if isinstance(images, np.ndarray) and images.ndim == 4:
        return as_float(images).mean(axis=0).astype(np.float32)
    return as_float(images)


def _homography(H_or_pose: Any) -> np.ndarray:
    H = getattr(H_or_pose, "H_tv_to_cam", H_or_pose)   # a PoseResult is accepted
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError("H_tv_to_cam must be 3x3")
    return H


def patch_list(pattern: Pattern | dict | Sequence[dict]) -> list[dict]:
    """The patch dictionaries of a Pattern, of a meta dict, or a list given directly."""
    if isinstance(pattern, Pattern):
        return list(pattern.meta.get("patches", []))
    if isinstance(pattern, dict):
        return list(pattern.get("patches", []))
    return list(pattern)


def sent_colors(pattern: Any) -> np.ndarray:
    """(N, 3) encoded sRGB colours sent to the TV for each patch (same order as extract_patches)."""
    return np.asarray([p["rgb"] for p in patch_list(pattern)], dtype=np.float32).reshape(-1, 3)


def tv_to_raw_camera(points_tv_px: np.ndarray, camera: CameraModel, H_tv_to_cam: Any) -> np.ndarray:
    """(N, 2) TV pixels -> raw (distorted) camera pixels: H, then K⁻¹, then cv2.projectPoints with dist."""
    H = _homography(H_tv_to_cam)
    p = np.asarray(points_tv_px, dtype=np.float64).reshape(-1, 2)
    if p.shape[0] == 0:
        return np.zeros((0, 2))
    ph = np.c_[p, np.ones(len(p))] @ H.T
    und = ph[:, :2] / ph[:, 2:3]
    dist = camera.dist_np()
    if not np.any(dist):
        return und
    K = camera.K_np()
    rays = np.c_[und, np.ones(len(und))] @ np.linalg.inv(K).T
    rays = rays / rays[:, 2:3]
    proj, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    return proj.reshape(-1, 2)


def patch_quads(pattern: Any, camera: CameraModel, H_tv_to_cam: Any,
                inner_fraction: float = INNER_FRACTION) -> np.ndarray:
    """(N, 4, 2): corners of each patch's inner square in raw camera pixels (TL, TR, BR, BL)."""
    corners = []
    for p in patch_list(pattern):
        u, v = (float(c) for c in p["center_px"])
        d = float(p["half_side_px"]) * inner_fraction
        corners.append([[u - d, v - d], [u + d, v - d], [u + d, v + d], [u - d, v + d]])
    if not corners:
        return np.zeros((0, 4, 2))
    return tv_to_raw_camera(np.asarray(corners).reshape(-1, 2), camera, H_tv_to_cam).reshape(-1, 4, 2)


def patch_centers_camera(pattern: Any, camera: CameraModel, H_tv_to_cam: Any) -> np.ndarray:
    """(N, 2): centre of each patch in raw camera pixels (to sample the gain map at the right place)."""
    c = np.asarray([p["center_px"] for p in patch_list(pattern)], dtype=np.float64).reshape(-1, 2)
    return tv_to_raw_camera(c, camera, H_tv_to_cam)


def _trimmed_mean(pix: np.ndarray, proportion: float) -> np.ndarray:
    n = pix.shape[0]
    k = int(np.floor(n * proportion))
    if k == 0 or n - 2 * k < 1:
        return pix.mean(axis=0)
    return np.sort(pix, axis=0)[k:n - k].mean(axis=0)


def extract_patches(camera_images: Any, pattern: Any, camera: CameraModel, H_tv_to_cam: Any, cfg: Config,
                    exclusion_cam: Optional[np.ndarray] = None, *, inner_fraction: float = INNER_FRACTION,
                    trim_proportion: float = TRIM_PROPORTION,
                    min_pixels: int = MIN_PIXELS) -> tuple[np.ndarray, np.ndarray]:
    """Mean values (N, 3) float32 camera-encoded and validity (N,) bool of the patches of `pattern.meta["patches"]`.

    `camera_images`: one image (H, W, 3), a Frame, or a list (temporal mean first). `H_tv_to_cam`: 3x3 (TV pixels ->
    undistorted camera pixels) or a PoseResult. `exclusion_cam`: (H, W) mask (True / > 0.5 = excluded: probe,
    table...). A patch is invalid if its quad leaves the image, touches the excluded zone or covers fewer than
    `min_pixels` pixels. Invalid values are NaN (fit_lut ignores non-finite samples).
    """
    del cfg   # every needed value comes from the pattern, the camera and H; kept for the public API
    img = temporal_mean(camera_images)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    h_img, w_img = img.shape[:2]
    excl = None
    if exclusion_cam is not None:
        excl = np.asarray(exclusion_cam)
        excl = excl > 0.5 if excl.dtype != bool else excl
        if excl.shape != (h_img, w_img):
            raise ValueError("exclusion_cam must have the size of the image")
    quads = patch_quads(pattern, camera, H_tv_to_cam, inner_fraction)
    n = quads.shape[0]
    values = np.full((n, 3), np.nan, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    scale = 1 << _SUBPIXEL_BITS
    for i, q in enumerate(quads):
        if not np.all(np.isfinite(q)):
            continue
        if (q[:, 0].min() < -0.5 or q[:, 1].min() < -0.5
                or q[:, 0].max() > w_img - 0.5 or q[:, 1].max() > h_img - 0.5):
            continue
        x0 = max(int(np.floor(q[:, 0].min())), 0)
        y0 = max(int(np.floor(q[:, 1].min())), 0)
        x1 = min(int(np.ceil(q[:, 0].max())) + 1, w_img)
        y1 = min(int(np.ceil(q[:, 1].max())) + 1, h_img)
        local = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        pts = np.rint((q - [x0, y0]) * scale).astype(np.int32)
        cv2.fillConvexPoly(local, pts, 1, lineType=cv2.LINE_8, shift=_SUBPIXEL_BITS)
        sel = local.astype(bool)
        if sel.sum() < min_pixels:
            continue
        if excl is not None and np.any(excl[y0:y1, x0:x1][sel]):
            continue
        values[i] = _trimmed_mean(img[y0:y1, x0:x1][sel].astype(np.float64), trim_proportion)
        valid[i] = True
    return values, valid
