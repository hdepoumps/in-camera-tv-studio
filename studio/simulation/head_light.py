"""Light at the head position: equirectangular HDRI synthesised by the virtual studio (ARCHITECTURE.md §13).

Independent from `studio.lighting` (ARCHITECTURE.md §9): own directions, own ray casting, own photometry.

Equirect convention: the one of a standard 360 export (Insta360), which `studio.lighting.analysis` reads with its
default `lighting.mirror` = True: pixel (i, j) has its centre at (u, v) = (i + 0.5, j + 0.5); longitude
φ = (u / width − 0.5)·2π grows towards the viewer's right, elevation θ = (0.5 − v / height)·π; direction (TV frame,
FROM the head TO the seen point) d = (−sin φ cos θ, sin θ, cos φ cos θ): the image centre looks at the camera (+Z),
whose right as seen from the head is −X. The TV, behind the head (−Z), straddles the left/right wrap (φ = ±π).
height = width / 2.

Content (linear RGB, radiance relative to the TV full-white emission):
- room box (back wall with the picture, side walls, wall behind the camera, floor, ceiling, skirting), radiance =
  reflectance × `room_illuminance` × `outdoor_light` (same as the camera view of the room), plus, if `tv_bounce`,
  the first bounce of the TV light (Lambertian: ρ/π × irradiance from a coarse grid of TV patches);
- the table (box), the matte-black bezel;
- the ring light (disc facing the head), the ceiling light (disc on the ceiling), an optional window (× outdoor_light);
- the TV active area as an area light: the displayed image through the TV display transform (`tv_emission`: power-law
  EOTF, tinted white, `tv_max_luminance`), × panel non-uniformity and tint, × the ABL factor, + the room light it
  reflects (`panel_ambient`).
Each output pixel averages `supersample`² sub-rays spread uniformly over its footprint; the TV image is area-filtered
to about the sub-ray footprint first, so Σ pixel·dΩ over the panel converges to the panel integral Σ L·dA·cosθ / r².
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from studio.simulation import truth as T
from studio.simulation.truth import GroundTruth

_TV_MAP_DIVISOR = 4         # the TV radiance map is the displayed image area-averaged by this factor
_BOUNCE_DIVISOR = 4         # the TV bounce is computed on an equirect this many times smaller, then upsampled
_APL_STRIDE = 4             # mean picture level for ABL: every 4th pixel in both directions

# Room surface ids
_BACK, _FRONT, _LEFT, _RIGHT, _FLOOR, _CEILING = range(6)


def equirect_directions(width: int, height: int, supersample: int = 1) -> np.ndarray:
    """Unit directions (height·s, width·s, 3), float64, of the sub-pixel centres of an equirect (convention above)."""
    s = int(supersample)
    u = (np.arange(width * s, dtype=np.float64) + 0.5) / s
    v = (np.arange(height * s, dtype=np.float64) + 0.5) / s
    phi = (u / width - 0.5) * 2.0 * np.pi
    theta = (0.5 - v / height) * np.pi
    ct = np.cos(theta)[:, None]
    return np.stack([-np.sin(phi)[None, :] * ct, np.broadcast_to(np.sin(theta)[:, None], (height * s, width * s)),
                     np.cos(phi)[None, :] * ct], axis=-1)


def solid_angles(width: int, height: int) -> np.ndarray:
    """Solid angle (height, width) of each equirect pixel: (2π / W)(π / H)·cos θ."""
    v = np.arange(height, dtype=np.float64) + 0.5
    ct = np.cos((0.5 - v / height) * np.pi)
    return np.repeat(((2 * np.pi / width) * (np.pi / height) * ct)[:, None], width, axis=1)


def _box_down(img: np.ndarray, s: int) -> np.ndarray:
    if s == 1:
        return img
    h, w = img.shape[0] // s, img.shape[1] // s
    return img.reshape(h, s, w, s, *img.shape[2:]).mean(axis=(1, 3))


def picture_level(truth: GroundTruth, tv_image: np.ndarray) -> float:
    """Mean linear luminance of a displayed uint8 picture, relative to full white (ABL input)."""
    sub = np.ascontiguousarray(tv_image[::_APL_STRIDE, ::_APL_STRIDE])
    codes = (np.arange(256, dtype=np.float64) / 255.0)[:, None] * np.ones(3)
    lut = T.tv_emission(truth, codes)
    white = float(T.luminance(lut[-1]))
    lum = cv2.LUT(sub, lut.astype(np.float32).reshape(1, 256, 3)) @ T._LUMA.astype(np.float32)
    return float(lum.mean()) / max(white, 1e-12)


def emission_lut(truth: GroundTruth) -> np.ndarray:
    """(1, 256, 3) float32 table: TV code -> linear emission (no viewing-angle shift)."""
    codes = (np.arange(256, dtype=np.float64) / 255.0)[:, None] * np.ones(3)
    return T.tv_emission(truth, codes).astype(np.float32).reshape(1, 256, 3)


def tv_radiance_map(truth: GroundTruth, tv_image: np.ndarray, divisor: int = _TV_MAP_DIVISOR) -> np.ndarray:
    """Emitted radiance of the panel, (H_tv / divisor, W_tv / divisor, 3) float32: area-averaged emission × panel
    non-uniformity and tint × ABL factor (without the reflected room light)."""
    W, H = truth.tv_resolution
    em = cv2.LUT(np.ascontiguousarray(tv_image), emission_lut(truth))
    w, h = max(1, W // divisor), max(1, H // divisor)
    small = cv2.resize(em, (w, h), interpolation=cv2.INTER_AREA)
    # Centres of the small pixels in TV pixels: (i + 0.5)·(W / w) − 0.5.
    us = (np.arange(w) + 0.5) * (W / w) - 0.5
    vs = (np.arange(h) + 0.5) * (H / h) - 0.5
    X, Y = T.tv_px_to_m(truth, us[None, :], vs[:, None])
    X, Y = np.broadcast_arrays(X, Y)
    gain = T.panel_gain(truth, X, Y)[..., None] * T.panel_tint(truth, Y)
    f = T.abl_factor(truth, picture_level(truth, tv_image))
    return (small * gain * f).astype(np.float32)


def _lin(rgb: tuple[float, float, float], e: float) -> np.ndarray:
    return T.linear_color(rgb, e).astype(np.float32)


@dataclass
class HeadGeometry:
    """Everything of the head HDRI that does not depend on the displayed image (cached per truth version)."""
    width: int
    height: int
    supersample: int
    position: np.ndarray
    tv_maps: tuple[np.ndarray, np.ndarray]     # remap maps (fine grid) into the TV radiance map
    tv_cov: np.ndarray                         # (H, W) fraction of each pixel covered by the active area
    tv_fine: np.ndarray                        # (Hs, Ws) float32 1 where a sub-ray hits the active area
    static: np.ndarray                         # (H, W, 3) room, lights, bezel, reflected room light on the panel
    bounce_matrix: Optional[np.ndarray]        # (n_low, n_patches) irradiance per unit patch radiance
    bounce_low_shape: tuple[int, int]
    bounce_refl: Optional[np.ndarray]          # (H, W, 3) ρ / π × room-surface coverage


def _room_hit(truth: GroundTruth, P: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest room surface hit by the rays P + t·D: (t, surface id, hit points (..., 3))."""
    hw = truth.room_half_width_m
    ceiling_y = truth.floor_y_m + truth.ceiling_height_m
    planes = [(2, truth.wall_z_m, _BACK), (2, truth.room_front_z_m, _FRONT), (0, -hw, _LEFT), (0, hw, _RIGHT),
              (1, truth.floor_y_m, _FLOOR), (1, ceiling_y, _CEILING)]
    t_best = np.full(D.shape[:-1], np.inf)
    sid = np.full(D.shape[:-1], -1, np.int8)
    for axis, value, ident in planes:
        d = D[..., axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (value - P[axis]) / d
        t = np.where(np.isfinite(t) & (t > 1e-9), t, np.inf)
        better = t < t_best
        t_best = np.where(better, t, t_best)
        sid = np.where(better, ident, sid).astype(np.int8)
    return t_best, sid, P + t_best[..., None] * D


def _room_radiance(truth: GroundTruth, sid: np.ndarray, X: np.ndarray, *, reflectance: bool = False) -> np.ndarray:
    """Radiance (or linear reflectance) of the room surfaces at the hit points X (..., 3)."""
    e = 1.0 if reflectance else truth.room_illuminance * truth.outdoor_light
    out = np.empty(sid.shape + (3,), np.float32)
    out[:] = _lin(truth.wall_color, e)
    walls = (sid == _BACK) | (sid == _FRONT) | (sid == _LEFT) | (sid == _RIGHT)
    x, y = X[..., 0], X[..., 1]
    back = sid == _BACK
    x0, y0, x1, y1 = truth.picture_rect_m
    fw = truth.picture_frame_width_m
    in_frame = back & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    out[in_frame] = _lin(truth.frame_wood_color, e)
    in_picture = back & (x >= x0 + fw) & (x <= x1 - fw) & (y >= y0 + fw) & (y <= y1 - fw)
    k = np.clip((y - (y0 + fw)) / max(y1 - y0 - 2 * fw, 1e-6), 0, 1)[..., None]
    top = _lin(truth.picture_top_color, e)
    bottom = _lin(truth.picture_bottom_color, e)
    picture = (bottom * (1 - k) + top * k).astype(np.float32)
    out[in_picture] = picture[in_picture]
    out[walls & (y <= truth.floor_y_m + truth.skirting_height_m)] = _lin(truth.skirting_color, e)
    out[sid == _FLOOR] = _lin(truth.floor_color, e)
    out[sid == _CEILING] = _lin(truth.ceiling_color, e)
    return out


def _surface_normals(sid: np.ndarray) -> np.ndarray:
    n = np.zeros(sid.shape + (3,), np.float64)
    n[sid == _BACK] = (0, 0, 1)
    n[sid == _FRONT] = (0, 0, -1)
    n[sid == _LEFT] = (1, 0, 0)
    n[sid == _RIGHT] = (-1, 0, 0)
    n[sid == _FLOOR] = (0, 1, 0)
    n[sid == _CEILING] = (0, -1, 0)
    return n


def _table_hit(truth: GroundTruth, P: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ray / table box (slab test): (t (inf if missed), top-face flag)."""
    lo = np.array([-truth.table_half_width_m, truth.floor_y_m, truth.table_back_z_m])
    hi = np.array([truth.table_half_width_m, truth.table_top_y_m, truth.table_front_z_m])
    tmin = np.full(D.shape[:-1], -np.inf)
    tmax = np.full(D.shape[:-1], np.inf)
    face = np.zeros(D.shape[:-1], np.int8)
    for k in range(3):
        d = D[..., k]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo[k] - P[k]) / d
            t2 = (hi[k] - P[k]) / d
        near = np.fmin(t1, t2)
        far = np.fmax(t1, t2)
        inside = bool(lo[k] <= P[k] <= hi[k])
        near = np.where(d == 0, -np.inf if inside else np.inf, near)
        far = np.where(d == 0, np.inf if inside else -np.inf, far)
        face = np.where(near > tmin, k, face).astype(np.int8)
        tmin = np.maximum(tmin, near)
        tmax = np.minimum(tmax, far)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 1e-9)
    return np.where(hit, tmin, np.inf), face == 1


def ring_source_center(truth: GroundTruth, position: np.ndarray) -> np.ndarray:
    """Centre of the ring light disc (TV frame)."""
    az, el = np.radians(truth.ring_source_azimuth_deg), np.radians(truth.ring_source_elevation_deg)
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    return np.asarray(position, dtype=np.float64) + truth.ring_source_distance_m * d


def build_geometry(truth: GroundTruth, position: np.ndarray, width: int, supersample: int = 3,
                   table: bool = True) -> HeadGeometry:
    """Ray-cast the equirect from `position` (TV frame) once: hits, static radiance, TV sampling maps, bounce."""
    width = int(width)
    if width < 8 or width % 2:
        raise ValueError(f"The equirect width must be even and >= 8, got {width}")
    height = width // 2
    s = max(1, int(supersample))
    P = np.asarray(position, dtype=np.float64).reshape(3)
    D = equirect_directions(width, height, s)

    # Room, table, panel plane.
    t_room, sid, X = _room_hit(truth, P, D)
    radiance = _room_radiance(truth, sid, X)
    t_near = t_room.copy()
    room_fine = np.ones(sid.shape, np.float32)
    if table:
        t_tab, top = _table_hit(truth, P, D)
        hit = t_tab < t_near
        radiance[hit & top] = _lin(truth.table_top_color, truth.room_illuminance * truth.outdoor_light)
        radiance[hit & ~top] = _lin(truth.table_front_color, truth.room_illuminance * truth.outdoor_light)
        t_near = np.where(hit, t_tab, t_near)
        room_fine[hit] = 0.0

    # Lights painted on the room surfaces.
    if truth.ceiling_light_on:
        cx, cz = truth.ceiling_light_xz_m
        on = (sid == _CEILING) & ((X[..., 0] - cx) ** 2 + (X[..., 2] - cz) ** 2 <= truth.ceiling_light_radius_m ** 2)
        on &= t_room <= t_near
        color = truth.ceiling_light_luminance * T.cct_to_linear_rgb(truth.ceiling_light_cct_k)
        radiance[on] = color.astype(np.float32)
        room_fine[on] = 0.0
    if truth.window_on:
        z0, y0, z1, y1 = truth.window_rect_m
        on = (sid == _RIGHT) & (X[..., 2] >= z0) & (X[..., 2] <= z1) & (X[..., 1] >= y0) & (X[..., 1] <= y1)
        on &= t_room <= t_near
        radiance[on] = (truth.window_luminance * truth.outdoor_light
                        * T.cct_to_linear_rgb(truth.window_cct_k)).astype(np.float32)
        room_fine[on] = 0.0

    # Panel plane: active area (TV light) and bezel.
    w, h = truth.active_area_m
    b = truth.bezel_m
    with np.errstate(divide="ignore", invalid="ignore"):
        t_tv = np.where(D[..., 2] < 0, -P[2] / D[..., 2], np.inf)
    Xp = P[0] + t_tv * D[..., 0]
    Yp = P[1] + t_tv * D[..., 1]
    body = np.isfinite(t_tv) & (np.abs(Xp) <= w / 2 + b) & (np.abs(Yp) <= h / 2 + b) & (t_tv < t_near)
    active = body & (np.abs(Xp) <= w / 2) & (np.abs(Yp) <= h / 2)
    radiance[body] = np.float32(truth.bezel_reflectance * truth.room_illuminance * truth.outdoor_light)
    radiance[active] = T.panel_ambient(truth).astype(np.float32)
    t_near = np.where(body, t_tv, t_near)
    room_fine[body] = 0.0

    # Ring light (disc facing the head = a cone of half-angle atan(r / distance)), in front of anything farther.
    if truth.ring_source_on:
        Rc = ring_source_center(truth, P)
        dist = float(np.linalg.norm(Rc - P))
        axis = (Rc - P) / dist
        cos_a = np.cos(np.arctan2(truth.ring_source_radius_m, dist))
        on = (D @ axis >= cos_a) & (dist < t_near)
        radiance[on] = (truth.ring_source_luminance * T.cct_to_linear_rgb(truth.ring_source_cct_k)).astype(np.float32)
        active &= ~on
        room_fine[on] = 0.0

    # Sampling maps of the TV radiance map (small-map pixel coordinates; -10 = outside -> border value 0).
    W_tv, H_tv = truth.tv_resolution
    u_tv, v_tv = T.tv_m_to_px(truth, Xp, Yp)
    sw, sh = max(1, W_tv // _TV_MAP_DIVISOR), max(1, H_tv // _TV_MAP_DIVISOR)
    mu = np.where(active, (u_tv + 0.5) * (sw / W_tv) - 0.5, -10).astype(np.float32)
    mv = np.where(active, (v_tv + 0.5) * (sh / H_tv) - 0.5, -10).astype(np.float32)
    # Sub-rays at the very edge of the active area sample within half a small pixel of it: clamp inside.
    mu = np.where(active, np.clip(mu, 0, sw - 1), mu).astype(np.float32)
    mv = np.where(active, np.clip(mv, 0, sh - 1), mv).astype(np.float32)
    tv_fine = active.astype(np.float32)

    geometry = HeadGeometry(width=width, height=height, supersample=s, position=P, tv_maps=(mu, mv),
                            tv_cov=_box_down(tv_fine, s), tv_fine=tv_fine, static=_box_down(radiance, s),
                            bounce_matrix=None, bounce_low_shape=(0, 0), bounce_refl=None)
    if truth.tv_bounce:
        refl = _room_radiance(truth, sid, X, reflectance=True) / np.float32(np.pi)
        refl *= room_fine[..., None]
        geometry.bounce_refl = _box_down(refl, s).astype(np.float32)
        geometry.bounce_matrix, geometry.bounce_low_shape = _bounce_matrix(truth, P, width, height)
    return geometry


def _patch_grid(truth: GroundTruth) -> tuple[np.ndarray, float]:
    """Centres (n, 3) of the bounce patches (row-major, top row first) and the area of one patch."""
    gx, gy = truth.tv_bounce_grid
    w, h = truth.active_area_m
    xs = (np.arange(gx) + 0.5) / gx * w - w / 2
    ys = h / 2 - (np.arange(gy) + 0.5) / gy * h
    Xc, Yc = np.meshgrid(xs, ys)
    centres = np.stack([Xc.ravel(), Yc.ravel(), np.zeros(Xc.size)], axis=1)
    return centres, (w / gx) * (h / gy)


def _bounce_matrix(truth: GroundTruth, P: np.ndarray, width: int, height: int
                   ) -> tuple[np.ndarray, tuple[int, int]]:
    """Irradiance on the room surface seen by each low-resolution pixel, per unit radiance of each TV patch."""
    wl, hl = max(2, width // _BOUNCE_DIVISOR), max(1, height // _BOUNCE_DIVISOR)
    D = equirect_directions(wl, hl, 1).reshape(-1, 3)
    _, sid, X = _room_hit(truth, P, D)
    n = _surface_normals(sid)
    centres, area = _patch_grid(truth)
    v = centres[None, :, :] - X[:, None, :]                 # surface point -> patch
    r2 = np.maximum(np.einsum("ijk,ijk->ij", v, v), 1e-6)
    r = np.sqrt(r2)
    cos_emit = np.clip(X[:, None, 2] / r, 0.0, None)        # patch normal +Z: (X - c)·ẑ / r = X_z / r
    cos_recv = np.clip(np.einsum("ik,ijk->ij", n, v) / r, 0.0, None)
    return (area * cos_emit * cos_recv / r2).astype(np.float32), (hl, wl)


def render_hdr(truth: GroundTruth, geometry: HeadGeometry, tv_image: np.ndarray) -> np.ndarray:
    """Head-position HDRI (height, width, 3) float32 for a displayed uint8 TV image."""
    tv_map = tv_radiance_map(truth, tv_image)
    mu, mv = geometry.tv_maps
    s = geometry.supersample
    tv = cv2.remap(tv_map, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    tv *= geometry.tv_fine[..., None]
    hdr = geometry.static + _box_down(tv, s)
    if geometry.bounce_matrix is not None:
        gx, gy = truth.tv_bounce_grid
        patches = cv2.resize(tv_map, (gx, gy), interpolation=cv2.INTER_AREA).reshape(-1, 3)
        E = (geometry.bounce_matrix @ patches).reshape(*geometry.bounce_low_shape, 3)
        E = cv2.resize(E.astype(np.float32), (geometry.width, geometry.height), interpolation=cv2.INTER_LINEAR)
        hdr = hdr + geometry.bounce_refl * E
    return np.ascontiguousarray(hdr, dtype=np.float32)


def srgb_encode(x: np.ndarray) -> np.ndarray:
    """Linear [0, 1] -> sRGB-encoded (own formula: the probe's JPEG curve)."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def bracket(truth: GroundTruth, hdr: np.ndarray, time_s: float, rng: Optional[np.random.Generator] = None
            ) -> np.ndarray:
    """One LDR exposure of the probe: sensor = HDR × time × sensitivity, clipped, sRGB-encoded, noise, uint8."""
    enc = srgb_encode(np.asarray(hdr, dtype=np.float64) * float(time_s) * truth.probe_sensitivity)
    if rng is not None and truth.probe_noise_sigma > 0:
        enc = enc + rng.standard_normal(enc.shape) * truth.probe_noise_sigma
    return np.clip(np.rint(enc * 255.0), 0, 255).astype(np.uint8)


__all__ = ["equirect_directions", "solid_angles", "picture_level", "tv_radiance_map", "HeadGeometry",
           "build_geometry", "render_hdr", "bracket", "srgb_encode", "ring_source_center", "emission_lut"]
