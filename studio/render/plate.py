"""TV image and extension plate (ARCHITECTURE.md §2).

TV image: TV-view render (sRGB, with a guard band of `margin_px` TV pixels on every side) → linear → ADDED blur
          σ_render(Z) = √(σ(Z)² − σ_panel²) in TV pixels → crop to the active area → sRGB → uint8. The guard band
          gives the blur near the TV edges the light of the scene beyond them (as the plate, rendered over the
          whole camera field, has it), instead of replicated border pixels.
Plate:    camera-view render (sRGB, pinhole) → linear → full blur σ(Z) → sRGB → distortion (remap to the raw camera
          geometry) → × input-domain gain G_in in linear light → seam correction → LUT. Grain is added per frame by
          the compositor.

Blender window renders do not use the plate's blur: `studio.render.loops.window_blur_chain` blurs the window before
the warp (one blur for both sides of the seam, no aliasing) and calls `build_extension_plate` with `depth_cam=None`.

The blurs come from a `studio.geometry.optics.BlurModel` (focus distance, panel blur and blur per CoC diameter
measured by the calibration); `blur_fn` overrides it (tests). The gain map and the mask are measured on the RAW
camera image, so G_in is applied after the distortion remap; the gain acts on the light before the camera curve,
so it is applied to the signal before the LUT (`studio.color.model`).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, Plate, TVPose
from studio.image_io import linear_to_srgb, srgb_to_linear, to_float, to_uint8
from studio.render.post import DIAMETER_TO_SIGMA, apply_depth_blur

# Stopping criterion of the iterative distortion inversion (cv2.undistortPoints): 30 iterations or 1e-9.
_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 30, 1e-9)
_map_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

BlurFn = Callable[[np.ndarray], np.ndarray]


def _model(cfg: Config, camera: Optional[CameraModel], pose: Optional[TVPose], blur_model: Any) -> Any:
    if blur_model is not None:
        return blur_model
    from studio.geometry.optics import blur_model as make
    return make(cfg, camera, pose)


def default_tv_blur_fn(cfg: Config, camera: CameraModel, pose: TVPose, blur_model: Any = None) -> BlurFn:
    """Added blur of the TV image, as the "diameter" `apply_depth_blur` expects (σ × DIAMETER_TO_SIGMA), from the
    blur model (default: `studio.geometry.optics.blur_model(cfg, camera, pose)`, lazy import)."""
    model = _model(cfg, camera, pose, blur_model)

    def fn(z: np.ndarray) -> np.ndarray:
        return np.asarray(model.tv_added_sigma_tv_px(z) * DIAMETER_TO_SIGMA, np.float32)
    return fn


def default_extension_blur_fn(cfg: Config, camera: CameraModel, blur_model: Any = None,
                              pose: Optional[TVPose] = None) -> BlurFn:
    """Full camera blur σ(Z) of the plate (as σ × DIAMETER_TO_SIGMA) from the blur model."""
    model = _model(cfg, camera, pose, blur_model)

    def fn(z: np.ndarray) -> np.ndarray:
        return np.asarray(model.camera_sigma_px(z) * DIAMETER_TO_SIGMA, np.float32)
    return fn


def build_tv_image(rgb_tv: np.ndarray, depth_tv: np.ndarray, cfg: Config, *, camera: Optional[CameraModel] = None,
                   pose: Optional[TVPose] = None, blur_fn: Optional[BlurFn] = None, blur_model: Any = None,
                   margin_px: int = 0) -> np.ndarray:
    """Image to show on the TV, RGB uint8 (render size minus the guard band, normally 3840 × 2160).

    `margin_px`: guard band of the render on every side (TV pixels), blurred with the image then cropped.
    `blur_fn(depth)`: ADDED blur "diameter" (σ × DIAMETER_TO_SIGMA) in TV pixels; default from `blur_model`
    (`studio.geometry.optics.BlurModel`, built from cfg when None: camera and pose are then required).
    """
    if blur_fn is None:
        if blur_model is None and (camera is None or pose is None):
            raise ValueError("build_tv_image: camera and pose are required for the default blur")
        blur_fn = default_tv_blur_fn(cfg, camera, pose, blur_model)
    blurred = apply_depth_blur(rgb_tv, depth_tv, blur_fn, cfg)
    m = int(margin_px)
    if m > 0:
        blurred = blurred[m:-m, m:-m]
    return to_uint8(np.clip(blurred, 0, 1))


def distortion_maps(camera: CameraModel) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Maps (map_x, map_y) float32 (H, W): for each RAW (distorted) pixel, its position in the pinhole image with
    the same K. None when the distortion is zero."""
    dist = camera.dist_np()
    if not np.any(dist):
        return None
    key = (camera.width, camera.height, tuple(np.ravel(camera.K)), tuple(dist))
    if key in _map_cache:
        return _map_cache[key]
    K = camera.K_np()
    xs, ys = np.meshgrid(np.arange(camera.width, dtype=np.float64), np.arange(camera.height, dtype=np.float64))
    pts = np.stack([xs, ys], axis=-1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, dist, R=None, P=K, criteria=_UNDISTORT_CRITERIA)
    und = und.reshape(camera.height, camera.width, 2).astype(np.float32)
    maps = (np.ascontiguousarray(und[..., 0]), np.ascontiguousarray(und[..., 1]))
    _map_cache.clear()
    _map_cache[key] = maps
    return maps


def apply_distortion(img: np.ndarray, camera: CameraModel) -> np.ndarray:
    """Pinhole image (same K) → raw camera geometry (replicated borders outside the pinhole field)."""
    maps = distortion_maps(camera)
    if maps is None:
        return img.copy()
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def apply_lut_trilinear(image: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Local fallback (when `studio.color.lut` is missing): 3D LUT (N, N, N, 3) indexed [r, g, b], trilinear."""
    img = np.clip(np.asarray(image, dtype=np.float32), 0, 1)
    n = lut.shape[0]
    p = img * (n - 1)
    i0 = np.clip(np.floor(p).astype(np.int32), 0, n - 2)
    f = p - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    lut = np.asarray(lut, dtype=np.float32)
    out = np.zeros(img.shape, dtype=np.float32)
    for dr, wr in ((0, 1 - fr), (1, fr)):
        for dg, wg in ((0, 1 - fg), (1, fg)):
            for db, wb in ((0, 1 - fb), (1, fb)):
                out += lut[r0 + dr, g0 + dg, b0 + db] * (wr * wg * wb)
    return out


def build_extension_plate(rgb_cam: np.ndarray, depth_cam: Optional[np.ndarray], cfg: Config, *, camera: CameraModel,
                          lut: Optional[np.ndarray] = None, gain: Optional[np.ndarray] = None,
                          mask: Optional[np.ndarray] = None, blur_fn: Optional[BlurFn] = None,
                          apply_lut_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
                          blur_model: Any = None, pose: Optional[TVPose] = None,
                          seam_correction: Optional[np.ndarray] = None) -> Plate:
    """Extension plate (float32 camera-encoded, raw camera geometry), computed once per calibration.

    `blur_fn(depth)`: full blur "diameter" (σ × DIAMETER_TO_SIGMA) in camera pixels; default from `blur_model`.
    `gain`: (H, W) or (H, W, 3) INPUT-domain gain map over the raw camera image (`studio.color.model`), applied to
    the light of the signal before the LUT. `seam_correction` (2, 3): see `studio.color.model`.
    `apply_lut_fn(image, lut)`: default `studio.color.lut.apply_lut` (local trilinear fallback if missing).
    `mask`: float (0..1) or uint8 (0..255), copied into `Plate.mask` (zeros when absent).
    """
    from studio.color.model import apply_seam_correction, with_gain

    if blur_fn is None:
        blur_fn = default_extension_blur_fn(cfg, camera, blur_model, pose)
    if depth_cam is None:   # already blurred (window path, studio.render.loops.window_blur_chain)
        img = np.clip(np.asarray(rgb_cam, dtype=np.float32), 0, 1)
    else:
        img = np.clip(apply_depth_blur(rgb_cam, depth_cam, blur_fn, cfg), 0, 1)
    if img.shape[:2] != (camera.height, camera.width):
        raise ValueError(f"Render {img.shape[1]}x{img.shape[0]} != camera {camera.width}x{camera.height}")
    img = apply_distortion(img, camera)
    if gain is not None:
        img = with_gain(img, gain)
    if seam_correction is not None:
        img = apply_seam_correction(img, seam_correction)
    if lut is not None:
        if apply_lut_fn is None:
            try:
                from studio.color.lut import apply_lut as apply_lut_fn
            except ImportError:
                apply_lut_fn = apply_lut_trilinear
        img = np.clip(np.asarray(apply_lut_fn(img, np.asarray(lut)), dtype=np.float32), 0, 1)
    if mask is None:
        m = np.zeros((camera.height, camera.width), dtype=np.float32)
    else:
        m = to_float(np.asarray(mask))
        if m.ndim == 3:
            m = m[..., 0]
        m = np.ascontiguousarray(m, dtype=np.float32)
    return Plate(rgb=img.astype(np.float32, copy=False), mask=m)
