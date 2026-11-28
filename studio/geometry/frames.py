"""TV frame: TV pixels <-> metres on the panel (OpenCV pixel convention, see ARCHITECTURE.md §1).

X = (u - (W-1)/2) · pitch_x,  Y = ((H-1)/2 - v) · pitch_y,  Z = 0 on the panel.
Pixel k covers [k - 0.5, k + 0.5]: the top edge of the active area is at v = -0.5 (Y = +h/2).
"""
from __future__ import annotations

from typing import Union

import numpy as np

from studio.contracts import Config

Number = Union[float, np.ndarray]


def _out(x: np.ndarray, scalar: bool) -> Number:
    return float(x) if scalar else x


def tv_px_to_m(u: Number, v: Number, cfg: Config) -> tuple[Number, Number]:
    """TV pixels (u, v) -> metres (X, Y) on the panel plane. Vectorised (broadcastable shapes)."""
    W, H = cfg.hardware.tv.resolution_px
    pitch_x, pitch_y = cfg.hardware.tv.pixel_pitch_m
    scalar = np.isscalar(u) and np.isscalar(v)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    X = (u - (W - 1) / 2.0) * pitch_x
    Y = ((H - 1) / 2.0 - v) * pitch_y
    return _out(X, scalar), _out(Y, scalar)


def tv_m_to_px(X: Number, Y: Number, cfg: Config) -> tuple[Number, Number]:
    """Metres (X, Y) on the panel plane -> TV pixels (u, v). Exact inverse of `tv_px_to_m`."""
    W, H = cfg.hardware.tv.resolution_px
    pitch_x, pitch_y = cfg.hardware.tv.pixel_pitch_m
    scalar = np.isscalar(X) and np.isscalar(Y)
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    u = X / pitch_x + (W - 1) / 2.0
    v = (H - 1) / 2.0 - Y / pitch_y
    return _out(u, scalar), _out(v, scalar)


def tv_px_to_points_m(points_px: np.ndarray, cfg: Config) -> np.ndarray:
    """(N, 2) TV pixels -> (N, 3) points of the TV frame (Z = 0)."""
    p = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    X, Y = tv_px_to_m(p[:, 0], p[:, 1], cfg)
    return np.column_stack([X, Y, np.zeros(len(p))])


def points_m_to_tv_px(points_m: np.ndarray, cfg: Config) -> np.ndarray:
    """(N, 2) or (N, 3) points of the plane Z = 0 (metres) -> (N, 2) TV pixels (Z ignored)."""
    p = np.asarray(points_m, dtype=np.float64)
    p = p.reshape(-1, p.shape[-1])
    u, v = tv_m_to_px(p[:, 0], p[:, 1], cfg)
    return np.column_stack([u, v])


def _rectangle(half_w: float, half_h: float) -> np.ndarray:
    # ArUco order: TL, TR, BR, BL (seen from the camera, Y up).
    return np.array([[-half_w, half_h, 0.0], [half_w, half_h, 0.0],
                     [half_w, -half_h, 0.0], [-half_w, -half_h, 0.0]], dtype=np.float64)


def active_area_corners_m(cfg: Config) -> np.ndarray:
    """(4, 3) corners of the active area (exact edges ±w/2, ±h/2), order TL, TR, BR, BL."""
    w, h = cfg.hardware.tv.active_area_m
    return _rectangle(w / 2.0, h / 2.0)


def bezel_corners_m(cfg: Config) -> np.ndarray:
    """(4, 3) outer corners of the bezel (active area + `bezel_m` on each side), order TL, TR, BR, BL."""
    w, h = cfg.hardware.tv.active_area_m
    b = cfg.hardware.tv.bezel_m
    return _rectangle(w / 2.0 + b, h / 2.0 + b)


def floor_y_m(cfg: Config) -> float:
    """Y of the floor in the TV frame: -(active_bottom_height + h/2)."""
    tv = cfg.hardware.tv
    return -(tv.active_bottom_height_m + tv.active_area_m[1] / 2.0)


def height_to_tv_y(height_m: Number, cfg: Config) -> Number:
    """Height above the floor -> Y in the TV frame."""
    if np.isscalar(height_m):
        return float(height_m) + floor_y_m(cfg)
    return np.asarray(height_m, dtype=np.float64) + floor_y_m(cfg)
