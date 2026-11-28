"""Optical blur of the panel, measured on the filmed geometry pattern (edge-spread function of the markers).

Every geometry marker is a black square on a white quiet zone; its four OUTER edges are straight, sharp on the TV
and at positions known to a fraction of a pixel once the pose is known. Around the middle of each edge, every camera
pixel within `PROFILE_HALF_PX` of the edge line is a sample (signed distance to the projected edge, value in linear
light): the slanted-edge principle, without interpolation. A Gaussian edge
    v(d) = a + b · Φ((d − d0) / σ)
is fitted to these samples; σ is the Gaussian blur of the panel as the camera records it (lens, photosite,
demosaicing, compression), in camera pixels. The median over the edges is robust to markers partly hidden by the
probe or the table (only edges whose band lies inside `valid_mask` are used).

ARCHITECTURE.md §2 (blur): this σ is subtracted in quadrature from the blur of the TV image, and it calibrates the
blur per circle-of-confusion diameter of `studio.geometry.optics.BlurModel`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

from studio.contracts import CameraModel, Config, TVMarker, TVPose

# Algorithm parameters (not hardware values).
PROFILE_HALF_PX = 6.0        # samples within this distance of the edge line (camera pixels)
EDGE_FRACTION = 0.6          # middle part of each edge used (corners excluded)
MIN_SAMPLES = 40
MIN_CONTRAST = 0.05          # linear-light step of a usable edge
MAX_RESIDUAL = 0.12          # rms residual / contrast of a usable fit
SIGMA_RANGE = (0.15, 6.0)    # plausible fitted sigmas (camera pixels)
MIN_EDGES = 6


@dataclass
class PanelBlur:
    sigma_px: float          # median Gaussian sigma of the edges, camera pixels
    spread_px: float         # median absolute deviation of the edge sigmas
    edges: int               # edges used
    depth_m: float           # median camera z of the edges used


def _tv_px_to_m(uv: np.ndarray, cfg: Config) -> np.ndarray:
    W, H = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    return np.stack([(uv[:, 0] - (W - 1) / 2) * px, ((H - 1) / 2 - uv[:, 1]) * py, np.zeros(len(uv))], axis=1)


def _fit_edge(d: np.ndarray, v: np.ndarray) -> Optional[tuple[float, float, float]]:
    """(sigma, contrast, relative rms) of a Gaussian edge fitted to the samples (signed distance d, value v)."""
    lo, hi = np.percentile(v, 10), np.percentile(v, 90)
    if hi - lo < MIN_CONTRAST * 0.5:
        return None
    rising = np.mean(v[d > 0]) > np.mean(v[d < 0])
    sign = 1.0 if rising else -1.0

    def model(p: np.ndarray) -> np.ndarray:
        a, b, d0, s = p
        return a + b * 0.5 * (1.0 + erf(sign * (d - d0) / (np.sqrt(2.0) * max(s, 1e-3))))

    p0 = np.array([lo, hi - lo, 0.0, 1.0])
    try:
        res = least_squares(lambda p: model(p) - v, p0, bounds=([-1, 0, -3, 0.05], [2, 2, 3, 10]), method="trf")
    except (ValueError, RuntimeError):
        return None
    a, b, d0, s = res.x
    rms = float(np.sqrt(np.mean(res.fun ** 2)))
    return float(s), float(b), rms / max(float(b), 1e-6)


def measure_panel_blur(image: np.ndarray, markers: Sequence[TVMarker], camera: CameraModel, pose: TVPose,
                       cfg: Config, valid_mask: Optional[np.ndarray] = None,
                       to_light: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Optional[PanelBlur]:
    """Gaussian blur of the panel (camera pixels) from the filmed geometry pattern, or None when too few edges.

    image: camera image (float 0..1 or uint8, RAW geometry, averaged frames); markers: the TVMarker list of the
    geometry pattern (`meta["markers"]`); valid_mask: (H, W) camera mask of the usable panel (codes, probe and
    hidden bottom removed); to_light: camera-encoded (..., 3) -> linear light (default: sRGB decode).
    """
    import cv2

    from studio.image_io import srgb_to_linear, to_float

    img = to_float(np.asarray(image))
    lin = (to_light or srgb_to_linear)(img)
    lum = np.asarray(lin, np.float64).mean(axis=2) if lin.ndim == 3 else np.asarray(lin, np.float64)
    h, w = lum.shape
    mask = np.ones((h, w), bool) if valid_mask is None else np.asarray(valid_mask) > 0.5
    K, dist = camera.K_np(), camera.dist_np()
    rvec, tvec = np.asarray(pose.rvec, np.float64), np.asarray(pose.tvec, np.float64)
    R, t = pose.R(), pose.t()
    sigmas: list[float] = []
    depths: list[float] = []
    for m in markers:
        c = np.asarray(m.corners_px, np.float64)
        for k in range(4):
            a_tv, b_tv = c[k], c[(k + 1) % 4]
            f0, f1 = 0.5 - EDGE_FRACTION / 2, 0.5 + EDGE_FRACTION / 2
            ends_tv = np.stack([a_tv + (b_tv - a_tv) * f0, a_tv + (b_tv - a_tv) * f1])
            mid_tv = (a_tv + b_tv) / 2
            centre_tv = c.mean(axis=0)
            pts_m = _tv_px_to_m(np.vstack([ends_tv, mid_tv, centre_tv]), cfg)
            proj, _ = cv2.projectPoints(pts_m, rvec, tvec, K, dist)
            p0, p1, pm, pc = proj.reshape(-1, 2)
            seg = p1 - p0
            length = float(np.linalg.norm(seg))
            if length < 4:
                continue
            u = seg / length
            n = np.array([-u[1], u[0]])
            if np.dot(pc - pm, n) > 0:      # normal pointing out of the marker (towards the white quiet zone)
                n = -n
            x0 = int(np.floor(min(p0[0], p1[0]) - PROFILE_HALF_PX - 1))
            x1 = int(np.ceil(max(p0[0], p1[0]) + PROFILE_HALF_PX + 1))
            y0 = int(np.floor(min(p0[1], p1[1]) - PROFILE_HALF_PX - 1))
            y1 = int(np.ceil(max(p0[1], p1[1]) + PROFILE_HALF_PX + 1))
            if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
                continue
            yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            rel = np.stack([xx - pm[0], yy - pm[1]], axis=-1)
            along = rel @ u
            dist_n = rel @ n
            sel = (np.abs(along) <= length / 2) & (np.abs(dist_n) <= PROFILE_HALF_PX)
            if sel.sum() < MIN_SAMPLES or not mask[yy[sel], xx[sel]].all():
                continue
            fit = _fit_edge(dist_n[sel], lum[yy[sel], xx[sel]])
            if fit is None:
                continue
            s, contrast, rel_rms = fit
            if contrast < MIN_CONTRAST or rel_rms > MAX_RESIDUAL or not SIGMA_RANGE[0] < s < SIGMA_RANGE[1]:
                continue
            sigmas.append(s)
            depths.append(float((R @ pts_m[2] + t)[2]))
    if len(sigmas) < MIN_EDGES:
        return None
    sig = np.asarray(sigmas)
    med = float(np.median(sig))
    return PanelBlur(sigma_px=med, spread_px=float(np.median(np.abs(sig - med))), edges=len(sigmas),
                     depth_m=float(np.median(depths)))
