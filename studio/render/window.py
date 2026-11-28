"""Extended window of the TV plane: one render per frame for both views (ARCHITECTURE.md §11).

Blender renders, from the camera centre C, an off-axis view through a rectangle of the panel plane Z = 0 sampled at
the TV pixel pitch (`WindowGeometry`): window pixel (i, j) is the TV pixel (u, v) = (i + u0, j + v0) (OpenCV
convention). A window IMAGE may be rendered at another size (preset `scale`): its pixel (i', j') covers the same
rectangle [-0.5, W - 0.5] × [-0.5, H - 0.5], i.e. i = (i' + 0.5)·W / w_img - 0.5 (the scale is read from the image
shape). From the window image:

- TV image = crop to the active area plus `margin_px` on every side (exact slice at scale 1, bilinear otherwise);
- camera view = the window warped by H_tv_to_cam (`homography_from_pose`): camera pixel -> TV pixel -> window pixel
  (offset (u0, v0)) -> image pixel, bilinear in LINEAR light; optionally with the camera distortion (raw geometry).
  Exact, because every ray from C crosses the plane Z = 0 (objects in front of the plane included);
- depth = camera z of the Position pass: TV point = (x, z, -y) of the Blender world position, z = (R·X_tv + t)_z;
  an empty pass (0, 0, 0) or a non-finite value is background (`render.infinite_depth_m`). Depth maps are resampled
  with the nearest sample by default (no blend of foreground and background depths).

Pure-Python reference (no Blender): `window_camera` is the pinhole camera equivalent to the window (axes of the TV
frame, K from the pitch and C), and `render_planar_window` renders a planar scene directly into the window with
`studio.render.planar`, returning the same outputs as Blender (sRGB colour + world position in Blender axes).
"""
from __future__ import annotations

import math
from typing import Literal, Optional

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, TVPose, WindowGeometry
from studio.image_io import linear_to_srgb, srgb_to_linear, to_float

Interpolation = Literal["linear", "nearest"]

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 30, 1e-9)
_BORDER_SAMPLES = 64      # samples per edge of the raw image border (footprint of a distorted camera)
_BILINEAR_PAD_PX = 1      # extra window pixels beyond the footprint (bilinear neighbours)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def tv_to_blender(points: np.ndarray) -> np.ndarray:
    """(..., 3) TV-frame points -> Blender world (x, y, z) = (X, -Z, Y)."""
    p = np.asarray(points, dtype=np.float64)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


def blender_to_tv(points: np.ndarray) -> np.ndarray:
    """(..., 3) Blender world points -> TV frame (X, Y, Z) = (x, z, -y)."""
    p = np.asarray(points)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def _homography(camera: CameraModel, pose: TVPose, cfg: Config) -> np.ndarray:
    from studio.geometry.pose import homography_from_pose
    return homography_from_pose(camera, pose, cfg)


def _camera_rays_tv(points_px: np.ndarray, camera: CameraModel, pose: TVPose) -> np.ndarray:
    """(N, 2) undistorted camera pixels -> (N, 3) ray directions in the TV frame."""
    p = np.asarray(points_px, np.float64).reshape(-1, 2)
    h = np.column_stack([p, np.ones(len(p))])
    return (pose.R().T @ np.linalg.inv(camera.K_np()) @ h.T).T


def camera_footprint_tv_px(camera: CameraModel, pose: TVPose, cfg: Config) -> np.ndarray:
    """(N, 2) TV pixels where the border of the camera field meets the plane Z = 0: the pinhole rectangle
    [-0.5, W - 0.5] × [-0.5, H - 0.5] and, with distortion, the undistorted raw border. Raises ValueError when a
    border ray does not reach the plane in front of the camera (the camera sees above the plane's horizon)."""
    W, H = camera.width, camera.height
    t = np.linspace(0.0, 1.0, _BORDER_SAMPLES)
    xs, ys = -0.5 + t * W, -0.5 + t * H
    border = np.concatenate([np.column_stack([xs, np.full_like(xs, -0.5)]),
                             np.column_stack([xs, np.full_like(xs, H - 0.5)]),
                             np.column_stack([np.full_like(ys, -0.5), ys]),
                             np.column_stack([np.full_like(ys, W - 0.5), ys])])
    pts = border
    if np.any(camera.dist_np()):
        und = cv2.undistortPoints(border.reshape(-1, 1, 2), camera.K_np(), camera.dist_np(), R=None,
                                  P=camera.K_np(), criteria=_UNDISTORT_CRITERIA).reshape(-1, 2)
        pts = np.concatenate([border, und])
    d = _camera_rays_tv(pts, camera, pose)
    C = pose.camera_center_tv()
    if C[2] <= 0:
        raise ValueError("The camera must be in front of the panel (Z > 0)")
    if np.any(d[:, 2] >= -1e-9):
        raise ValueError("Part of the camera field does not reach the TV plane: the window cannot cover it")
    s = -C[2] / d[:, 2]
    P = C[None, :] + s[:, None] * d
    from studio.geometry.frames import points_m_to_tv_px
    return points_m_to_tv_px(P, cfg)


def window_geometry(camera: CameraModel, pose: TVPose, cfg: Config, margin_px: int = 0) -> WindowGeometry:
    """Bounding box (TV pixels) of the active area ∪ the camera footprint on Z = 0 (+ 1 px for bilinear
    sampling), plus `margin_px` on every side. v0 < 0 when the window extends above the panel."""
    Wtv, Htv = cfg.hardware.tv.resolution_px
    uv = camera_footprint_tv_px(camera, pose, cfg)
    m = int(margin_px)
    lo_u = min(0, int(math.floor(uv[:, 0].min())) - _BILINEAR_PAD_PX)
    hi_u = max(Wtv - 1, int(math.ceil(uv[:, 0].max())) + _BILINEAR_PAD_PX)
    lo_v = min(0, int(math.floor(uv[:, 1].min())) - _BILINEAR_PAD_PX)
    hi_v = max(Htv - 1, int(math.ceil(uv[:, 1].max())) + _BILINEAR_PAD_PX)
    return WindowGeometry(u0=lo_u - m, v0=lo_v - m, width=hi_u - lo_u + 1 + 2 * m, height=hi_v - lo_v + 1 + 2 * m)


def render_size(geometry: WindowGeometry, scale: float = 1.0) -> tuple[int, int]:
    """Size (width, height) of a window render at `scale` (at least 1 × 1)."""
    s = float(scale)
    return max(1, int(round(geometry.width * s))), max(1, int(round(geometry.height * s)))


def window_camera(geometry: WindowGeometry, pose: TVPose, cfg: Config,
                  size: Optional[tuple[int, int]] = None) -> tuple[CameraModel, TVPose]:
    """Pinhole camera equivalent to the window: centre C, axes of the TV frame (R = diag(1, -1, -1)), K such that
    image pixel (i', j') sees the panel point of window pixel (i, j) (the Blender camera of `vs_blender.camera`).
    `size`: image size (default: window size)."""
    tv = cfg.hardware.tv
    Wtv, Htv = tv.resolution_px
    px, py = tv.pixel_pitch_m
    C = pose.camera_center_tv()
    w, h = size if size is not None else (geometry.width, geometry.height)
    sx, sy = w / geometry.width, h / geometry.height
    fx, fy = C[2] / px, C[2] / py
    cx = C[0] / px - geometry.u0 + (Wtv - 1) / 2.0
    cy = (Htv - 1) / 2.0 - geometry.v0 - C[1] / py
    K = [[fx * sx, 0.0, (cx + 0.5) * sx - 0.5], [0.0, fy * sy, (cy + 0.5) * sy - 0.5], [0.0, 0.0, 1.0]]
    Rw = np.diag([1.0, -1.0, -1.0])
    from studio.geometry.pose import pose_from_rt
    return CameraModel(width=int(w), height=int(h), K=K, source="estimate"), pose_from_rt(Rw, -Rw @ C)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def _image_scale(shape: tuple[int, ...], geometry: WindowGeometry) -> tuple[float, float]:
    return shape[1] / geometry.width, shape[0] / geometry.height


def _window_to_image(i: np.ndarray, j: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    return (i + 0.5) * sx - 0.5, (j + 0.5) * sy - 0.5


def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray, interpolation: Interpolation) -> np.ndarray:
    """Sample `img` (H, W[, C]) at float pixel coordinates (x, y) (same shape), replicated borders. Bilinear
    weights are computed in float64 coordinates (no fixed-point quantisation as in cv2.remap)."""
    H, W = img.shape[:2]
    if interpolation == "nearest":
        xi = np.clip(np.rint(x), 0, W - 1).astype(np.intp)
        yi = np.clip(np.rint(y), 0, H - 1).astype(np.intp)
        return img[yi, xi]
    x = np.clip(x, 0, W - 1)
    y = np.clip(y, 0, H - 1)
    x0 = np.minimum(np.floor(x).astype(np.intp), max(W - 2, 0))
    y0 = np.minimum(np.floor(y).astype(np.intp), max(H - 2, 0))
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def _sample_color(window_rgb: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(to_float(np.asarray(window_rgb)))
    return linear_to_srgb(_sample(lin, x, y, "linear"))


def _tv_grid(geometry: WindowGeometry, cfg: Config, margin_px: int, shape: tuple[int, ...]):
    Wtv, Htv = cfg.hardware.tv.resolution_px
    m = int(margin_px)
    i0, j0 = -m - geometry.u0, -m - geometry.v0
    i1, j1 = Wtv - 1 + m - geometry.u0, Htv - 1 + m - geometry.v0
    if i0 < 0 or j0 < 0 or i1 >= geometry.width or j1 >= geometry.height:
        raise ValueError(f"The window {geometry} does not contain the active area with a {m} px margin")
    return i0, j0, i1, j1


def tv_image_from_window(window_rgb: np.ndarray, geometry: WindowGeometry, cfg: Config,
                         margin_px: int = 0) -> np.ndarray:
    """TV image (float32 sRGB, (H_tv + 2m, W_tv + 2m, 3)): the window cropped to the active area plus `margin_px`
    on every side (output pixel (u, v) = TV pixel (u - m, v - m), as `render_planar_scene(view="tv", margin_px)`)."""
    img = np.asarray(window_rgb)
    i0, j0, i1, j1 = _tv_grid(geometry, cfg, margin_px, img.shape)
    sx, sy = _image_scale(img.shape, geometry)
    if sx == 1.0 and sy == 1.0:
        return to_float(img[j0:j1 + 1, i0:i1 + 1]).astype(np.float32, copy=True)
    x, y = _window_to_image(np.arange(i0, i1 + 1, dtype=np.float64), np.arange(j0, j1 + 1, dtype=np.float64),
                            sx, sy)
    X, Y = np.meshgrid(x, y)
    return _sample_color(img, X, Y)


def tv_depth_from_window(window_depth: np.ndarray, geometry: WindowGeometry, cfg: Config, margin_px: int = 0,
                         interpolation: Interpolation = "nearest") -> np.ndarray:
    """Depth (camera z) of the TV image: same crop as `tv_image_from_window`."""
    d = np.asarray(window_depth, dtype=np.float32)
    i0, j0, i1, j1 = _tv_grid(geometry, cfg, margin_px, d.shape)
    sx, sy = _image_scale(d.shape, geometry)
    if sx == 1.0 and sy == 1.0:
        return d[j0:j1 + 1, i0:i1 + 1].copy()
    x, y = _window_to_image(np.arange(i0, i1 + 1, dtype=np.float64), np.arange(j0, j1 + 1, dtype=np.float64),
                            sx, sy)
    X, Y = np.meshgrid(x, y)
    return _sample(d, X, Y, interpolation)


def camera_to_window_maps(geometry: WindowGeometry, camera: CameraModel, pose: TVPose, cfg: Config,
                          image_shape: Optional[tuple[int, ...]] = None,
                          distort: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """For each camera pixel (pinhole, or RAW when `distort`), its position (x, y) in the window image
    (float64 (H, W) each). `image_shape`: shape of the window image (default: window size)."""
    W, H = camera.width, camera.height
    if distort and np.any(camera.dist_np()):
        from studio.render.plate import distortion_maps
        mx, my = distortion_maps(camera)
        xu, yu = mx.astype(np.float64), my.astype(np.float64)
    else:
        xu, yu = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    Hinv = np.linalg.inv(_homography(camera, pose, cfg))
    w = Hinv[2, 0] * xu + Hinv[2, 1] * yu + Hinv[2, 2]
    u = (Hinv[0, 0] * xu + Hinv[0, 1] * yu + Hinv[0, 2]) / w
    v = (Hinv[1, 0] * xu + Hinv[1, 1] * yu + Hinv[1, 2]) / w
    shape = image_shape if image_shape is not None else (geometry.height, geometry.width)
    sx, sy = _image_scale(shape, geometry)
    return _window_to_image(u - geometry.u0, v - geometry.v0, sx, sy)


def camera_view_from_window(window_rgb: np.ndarray, geometry: WindowGeometry, camera: CameraModel, pose: TVPose,
                            cfg: Config, distort: bool = False) -> np.ndarray:
    """Camera-sized view (float32 sRGB (H, W, 3)) warped from the window, bilinear in linear light: pinhole
    (undistorted, same K) by default, raw camera geometry with `distort`."""
    img = np.asarray(window_rgb)
    x, y = camera_to_window_maps(geometry, camera, pose, cfg, img.shape, distort)
    return _sample_color(img, x, y)


def camera_depth_from_window(window_depth: np.ndarray, geometry: WindowGeometry, camera: CameraModel,
                             pose: TVPose, cfg: Config, distort: bool = False,
                             interpolation: Interpolation = "nearest") -> np.ndarray:
    """Camera-sized depth (camera z, float32) warped from a window depth map (see `depth_from_position`)."""
    d = np.asarray(window_depth, dtype=np.float32)
    x, y = camera_to_window_maps(geometry, camera, pose, cfg, d.shape, distort)
    return _sample(d, x, y, interpolation)


def background_mask(position_world_blender: np.ndarray) -> np.ndarray:
    """True where the Position pass is empty (exactly (0, 0, 0)) or not finite: background / sky."""
    p = np.asarray(position_world_blender)
    return ~np.all(np.isfinite(p), axis=-1) | np.all(p == 0, axis=-1)


def depth_from_position(position_world_blender: np.ndarray, pose: TVPose, cfg: Optional[Config] = None, *,
                        infinite_depth_m: Optional[float] = None) -> np.ndarray:
    """Camera z (metres, float32 (H, W)) of a Position pass (H, W, 3) in Blender world axes:
    X_tv = (x, z, -y), z = (R·X_tv + t)_z; background (empty pass) = `render.infinite_depth_m`."""
    inf = float(infinite_depth_m if infinite_depth_m is not None
                else (cfg.render.infinite_depth_m if cfg is not None else Config().render.infinite_depth_m))
    p = np.asarray(position_world_blender, dtype=np.float64)
    r = pose.R()[2]
    t = pose.t()[2]
    z = r[0] * p[..., 0] + r[1] * p[..., 2] - r[2] * p[..., 1] + t
    bg = background_mask(position_world_blender)
    z = np.where(bg | ~np.isfinite(z), inf, z)
    return z.astype(np.float32)


# ---------------------------------------------------------------------------
# Pure-Python reference (planar scenes)
# ---------------------------------------------------------------------------

def render_planar_window(scene: dict, pose: TVPose, geometry: WindowGeometry, cfg: Config, *,
                         folder=None, size: Optional[tuple[int, int]] = None) -> tuple[np.ndarray, np.ndarray]:
    """Render a planar scene (`studio.render.planar`) directly into the window, from the camera centre of `pose`:
    the ray of window pixel (i, j) goes from C through the panel point of TV pixel (i + u0, j + v0).

    Returns what a Blender render gives: (rgb float32 sRGB (h, w, 3), position float32 (h, w, 3) in Blender world
    axes, zeros for the background). `size`: image size (default: window size)."""
    from studio.render.planar import render_planar_scene

    cam_w, pose_w = window_camera(geometry, pose, cfg, size)
    rgb, z_w = render_planar_scene(scene, cam_w, pose_w, "camera", cfg, folder=folder)
    K = cam_w.K_np()
    h, w = z_w.shape
    ii, jj = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = z_w.astype(np.float64)
    C = pose.camera_center_tv()
    X = C[0] + (ii - K[0, 2]) / K[0, 0] * z
    Y = C[1] - (jj - K[1, 2]) / K[1, 1] * z
    Z = C[2] - z
    pos = tv_to_blender(np.stack([X, Y, Z], axis=-1)).astype(np.float32)
    pos[z_w >= cfg.render.infinite_depth_m] = 0.0
    return rgb, pos
