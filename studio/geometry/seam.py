"""Seam: the top edge of the active area as seen by the camera, and the extension mask.

The seam is the projection (with distortion) of the line Y = +h/2, Z = 0 of the TV frame. It spans the full image
width: when the TV is narrower than the field of view, the edge line is extended beyond the panel (the extension then
also replaces the sides above that line) and `side_edges_visible` is True.
"""
from __future__ import annotations

import numpy as np

from studio.contracts import CameraModel, Config, Seam, TVPose
from studio.geometry import GeometryError
from studio.geometry.camera import normalized_rays
from studio.geometry.frames import active_area_corners_m
from studio.geometry.pose import project_tv_points


def _normalized_x_range(camera: CameraModel, margin_px: float) -> tuple[float, float]:
    """Range of normalised (undistorted) x covered by the image, left/right borders widened by `margin_px`."""
    ys = np.linspace(-0.5, camera.height - 0.5, 64)
    left = np.column_stack([np.full_like(ys, -0.5 - margin_px), ys])
    right = np.column_stack([np.full_like(ys, camera.width - 0.5 + margin_px), ys])
    n = normalized_rays(np.vstack([left, right]), camera)
    return float(n[: len(ys), 0].min()), float(n[len(ys):, 0].max())


def _edge_x_range(camera: CameraModel, pose: TVPose, edge_y: float, margin_px: float) -> tuple[float, float]:
    """Range of X (TV frame) of the top-edge line whose projection covers the image width."""
    R, t = pose.R(), pose.t()
    b = R @ np.array([0.0, edge_y, 0.0]) + t   # point X = 0 of the line, camera frame
    d = R[:, 0]                                 # line direction (TV X axis), camera frame
    x_left, x_right = _normalized_x_range(camera, margin_px)
    Xs = []
    for xn in (x_left, x_right):
        den = d[0] - xn * d[2]
        if abs(den) < 1e-12:
            raise GeometryError("The top edge of the TV is parallel to the camera rays: degenerate geometry.")
        Xs.append((xn * b[2] - b[0]) / den)
    return min(Xs), max(Xs)


def _inside(p: np.ndarray, camera: CameraModel) -> np.ndarray:
    return ((p[:, 0] >= -0.5) & (p[:, 0] <= camera.width - 0.5)
            & (p[:, 1] >= -0.5) & (p[:, 1] <= camera.height - 0.5))


def compute_seam(camera: CameraModel, pose: TVPose, cfg: Config, step_px: float = 1.0) -> Seam:
    """Seam in RAW camera pixels, from left (x = -0.5) to right (x = width - 0.5).

    The edge is densely sampled (about 4 samples per image pixel), projected with distortion, then resampled every
    `step_px` image pixels. `mean_y_px`: mean of y along x; `tilt_deg`: slope of the fitted line (positive when the
    seam goes down towards the image right).
    """
    w, h = cfg.hardware.tv.active_area_m
    margin = max(4.0 * step_px, 0.02 * camera.width)   # overshoots the image, cut afterwards
    X0, X1 = _edge_x_range(camera, pose, h / 2.0, margin)
    n = int(np.ceil(camera.width / step_px)) + 1
    n_dense = 4 * (int(np.ceil((camera.width + 2 * margin) / step_px)) + 1)
    Xs = np.linspace(X0, X1, max(n_dense, 16))
    pts3 = np.column_stack([Xs, np.full_like(Xs, h / 2.0), np.zeros_like(Xs)])
    p = project_tv_points(pts3, camera, pose)
    order = np.argsort(p[:, 0])
    p = p[order]
    xs = np.linspace(-0.5, camera.width - 0.5, max(n, 2))
    ys = np.interp(xs, p[:, 0], p[:, 1])
    points = np.column_stack([xs, ys])

    # Do the side edges of the panel enter the image?
    corners = active_area_corners_m(cfg)
    s = np.linspace(0.0, 1.0, 128)[:, None]
    sides = [corners[i0] * (1 - s) + corners[i1] * s for i0, i1 in ((0, 3), (1, 2))]   # left (TL-BL), right (TR-BR)
    sides_px = project_tv_points(np.vstack(sides), camera, pose)
    side_visible = bool(_inside(sides_px, camera).any())

    mean_y = float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))
    slope = np.polyfit(xs, ys, 1)[0]
    return Seam(points_px=points.tolist(), mean_y_px=mean_y, tilt_deg=float(np.degrees(np.arctan(slope))),
                side_edges_visible=side_visible)


def seam_y_at(seam: Seam, x: float | np.ndarray) -> float | np.ndarray:
    """y (camera pixels) of the seam at abscissa x (linear interpolation, constant extrapolation)."""
    p = np.asarray(seam.points_px, np.float64)
    y = np.interp(np.asarray(x, np.float64), p[:, 0], p[:, 1])
    return float(y) if np.isscalar(x) else y


def smoothstep(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def extension_mask(seam: Seam, camera: CameraModel, cfg: Config) -> np.ndarray:
    """float32 mask (height, width): 1 = extension (above the edge), 0 = filmed TV.

    Boundary = seam + `compositing.seam_inset_px` (the mask goes below the edge to hide the bezel); smoothstep
    feather of width `compositing.seam_feather_px` centred on the boundary (value 0.5 on the boundary).
    A feather of 0 gives a hard 0/1 mask (pixel centres strictly above the boundary are 1).
    """
    comp = cfg.compositing
    xs = np.arange(camera.width, dtype=np.float64)
    boundary = np.asarray(seam_y_at(seam, xs)) + comp.seam_inset_px      # (width,)
    ys = np.arange(camera.height, dtype=np.float64)[:, None]             # (height, 1)
    f = float(comp.seam_feather_px)
    if f <= 0:
        m = (ys < boundary[None, :]).astype(np.float32)
    else:
        s = (ys - (boundary[None, :] - f / 2.0)) / f
        m = (1.0 - smoothstep(s)).astype(np.float32)
    return np.ascontiguousarray(m, dtype=np.float32)
