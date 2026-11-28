"""Virtual studio: the TV, the room, the camera and its defects, rendered through precomputed remap maps.

Independent from the estimators (ARCHITECTURE.md §9): projection, optics and colour come from `truth.py`.

Physical order of a frame:
  TV image uint8 -> linear emission (TV EOTF, exponent shifted with the vertical viewing angle) -> prefilter in the
  TV grid (optical blur of the panel + photosite area, in TV pixels) -> remap to the distorted camera pixels ->
  × panel non-uniformity (luminance and per-channel tint) × pixel grid (moire) × active-area coverage -> + ambient reflection, ring light, matte-black bezel, room (blurred in camera pixels at
  their depth) -> objects (presenter, probe, table) -> × vignetting -> exposure + crosstalk -> filmic curve + OETF
  -> noise sigma² = a + b·level -> uint8.
Everything that depends neither on the noise nor on the flicker is computed once per displayed image (or per
property change); `capture()` only adds the flicker, the noise and the quantisation.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Optional, Sequence, Union

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, Frame, TVPose
from studio.image_io import srgb_to_linear, to_uint8
from studio.patterns.layout import dictionary
from studio.simulation import head_light as HL
from studio.simulation import truth as T
from studio.simulation.truth import GroundTruth, default_truth

_CURVE_SIZE = 16384    # size of the camera-curve table (indexed by square root)
_CURVE_MAX = 4.0       # largest tabulated linear value (beyond: saturated shoulder)
_FRAME_EPS = 1e-6      # a time within this fraction of a loop frame before a boundary counts as the next frame


@dataclass
class _Layer:
    alpha: np.ndarray        # (H, W) float32, antialiased coverage
    premult: np.ndarray      # (H, W, 3) float32, linear radiance × coverage
    z: float                 # mean camera depth (sorting)


@dataclass
class _Shown:
    pattern_id: Optional[int]
    image: np.ndarray                          # displayed TV image uint8 (copy)
    tv_cam: np.ndarray                         # TV emission brought to camera pixels (before gains), (H, W, 3)
    version: int = -1
    lin_tv: Optional[np.ndarray] = None        # TV part, camera linear (after matrix and gains)
    enc: Optional[np.ndarray] = None           # noiseless encoded frame (when there is no flicker)
    sigma: Optional[np.ndarray] = None
    display_time: float = 0.0                  # studio time from which the TV shows it
    curve_index: Optional[np.ndarray] = None   # compact form of enc / sigma (loop frames): uint16 curve index


FramesOrProvider = Union[Sequence[np.ndarray], np.ndarray, Callable[[int], np.ndarray]]


@dataclass
class _Loop:
    """A looping sequence played by the TV (ARCHITECTURE.md §12)."""
    pattern_id: int
    frames: Any                                # sequence of TV images, or callable index -> TV image
    n_frames: int
    fps: float
    start_time: float                          # studio time at which loop frame 0 is displayed
    display_time: float = 0.0                  # = start_time
    cache: "OrderedDict[int, _Shown]" = field(default_factory=OrderedDict)

    def image(self, index: int) -> np.ndarray:
        if callable(self.frames):
            return self.frames(int(index))
        return self.frames[int(index)]

    def absolute_frame(self, truth: GroundTruth, t: float) -> Optional[int]:
        """Frames presented since the start at studio time t (None before the start)."""
        if t < self.start_time - _FRAME_EPS / self.fps:
            return None
        elapsed_page = (t - self.start_time) * truth.page_clock_rate
        return max(0, int(math.floor(elapsed_page * self.fps + _FRAME_EPS)))


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-3:
        return img
    return cv2.GaussianBlur(img, (0, 0), float(sigma), borderType=cv2.BORDER_REPLICATE)


def _layered_blur(rgb: np.ndarray, sigma: np.ndarray, n_layers: int) -> np.ndarray:
    """Spatially varying blur (sigma per pixel) by interpolated Gaussian layers (triangle weights between levels)."""
    smin, smax = float(sigma.min()), float(sigma.max())
    if smax - smin < 0.05 or n_layers < 2:
        return _blur(rgb, 0.5 * (smin + smax))
    levels = np.linspace(smin, smax, n_layers)
    step = levels[1] - levels[0]
    total = np.zeros_like(rgb)
    weight_total = np.zeros(rgb.shape[:2], np.float32)
    for s in levels:
        w = np.clip(1.0 - np.abs(sigma - s) / step, 0.0, 1.0).astype(np.float32)
        if not w.any():
            continue
        total += _blur(rgb * w[..., None], s)
        weight_total += _blur(w, s)
    return total / np.maximum(weight_total, 1e-6)[..., None]


class VirtualStudio:
    """Simulated TV + room + camera. `show()` puts an image on the TV, `capture()` renders the next frame.

    Optional elements (properties): `probe_present`, `probe_position`, `presenter_present`, `table_present`
    (alias `table`); options: `noise_enabled`, `flicker`, `moire`, `ring_light`, `outdoor_light`, `latency_frames`.
    After editing `self.truth` directly, call `refresh()`.

    Clocks (animated loops, ARCHITECTURE.md §12). Everything runs on the STUDIO clock = the frame clock: frame k is
    captured at t_k = k / fps (`Frame.t`), so the simulation is deterministic; `studio_time` is the time of the next
    frame. The TV page has its own clock: page_time = `truth.page_clock_offset_s` + `truth.page_clock_rate` × t
    (`page_time_ms()`). A loop started by `play_loop(..., start_time=S)` (studio time at which loop frame 0 is
    displayed) shows at studio time t the loop frame floor((page(t) − page(S))·fps + 1e-6) mod N. The camera
    frame captured at t_k shows the TV as it was at t_k − latency_frames / fps (the same latency model as `show()`).
    `tv_loop_frame()` / `tv_ping()` / `tv_pong()` build the /ws/tv messages of the real page (and the server's
    answer) from this ground truth.

    Light at the head (ARCHITECTURE.md §13): `capture_hdr_at_head()` synthesises the equirect HDRI the 360° probe
    would record (room lights, walls, the TV as an area light showing the currently displayed image),
    `capture_brackets()` its bracketed LDR exposures.
    """

    def __init__(self, cfg: Config, truth: Optional[GroundTruth] = None, seed: int = 0):
        self.cfg = cfg
        self.truth = truth if truth is not None else default_truth(cfg, seed)
        self.seed = seed
        self._rng = np.random.default_rng([seed, 7919])
        self._reference_rng = np.random.default_rng([seed, 104729])
        self._index = 0
        self._fps = float(cfg.hardware.camera.fps)
        self._probe = False
        self._presenter = False
        self._table = True
        self._noise = True
        self._version = 0
        self._layer_cache: dict[str, _Layer] = {}
        self._static_key: Optional[tuple] = None
        self._static_value: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.loop_cache_frames = 25          # prepared loop frames kept (about 12 MB each)
        self._last_loop_index: Optional[int] = None
        self._probe_rng = np.random.default_rng([seed, 15485863])
        self._head_cache: Optional[tuple[tuple, HL.HeadGeometry]] = None
        self._prepare_geometry()
        gray = to_uint8(np.broadcast_to(np.asarray(cfg.patterns.neutral_background, np.float32),
                                        (self._H_tv, self._W_tv, 3)))
        self._current: Union[_Shown, _Loop] = _Shown(pattern_id=None, image=gray, tv_cam=self._to_camera(gray))
        self._queue: list[tuple[int, Union[_Shown, _Loop]]] = []

    # ------------------------------------------------------------------
    # Preparation (once per truth)
    # ------------------------------------------------------------------
    def refresh(self) -> None:
        """Call after editing `self.truth` directly (recomputes the maps and caches)."""
        self._layer_cache.clear()
        self._prepare_geometry()
        for shown in [self._current] + [s for _, s in self._queue]:
            if isinstance(shown, _Loop):
                shown.cache.clear()
                continue
            shown.tv_cam = self._to_camera(shown.image)
            shown.version = -1
        self._head_cache = None
        self._version += 1

    def _prepare_geometry(self) -> None:
        tr = self.truth
        cfg = self.cfg
        self._H, self._W = tr.height, tr.width
        self._W_tv, self._H_tv = tr.tv_resolution
        H, W = self._H, self._W
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        xn, yn = T.undistort_pixels(tr, xx, yy)
        dX, dY, dZ = T.rays_tv(tr, xn, yn)
        self._d = (dX, dY, dZ)
        C = tr.center()
        self._C = C

        # Panel plane Z = 0 (ray parameter = camera z).
        with np.errstate(divide="ignore", invalid="ignore"):
            s0 = np.where(dZ < 0, -C[2] / dZ, np.inf)
        X0 = C[0] + s0 * dX
        Y0 = C[1] + s0 * dY
        self._X0, self._Y0, self._s0 = X0, Y0, s0
        # HDMI overscan: the picture is zoomed about the centre, the lit area (coverage below) does not change.
        zoom = 1.0 + float(tr.overscan)
        u_tv, v_tv = T.tv_m_to_px(tr, X0 / zoom, Y0 / zoom)
        u_tv = np.where(np.isfinite(u_tv), u_tv, -1e4)
        v_tv = np.where(np.isfinite(v_tv), v_tv, -1e4)
        self._u_tv, self._v_tv = u_tv, v_tv

        w, h = tr.active_area_m
        panel_z = float(np.median(s0[np.isfinite(s0)]))
        self._panel_z = panel_z
        mpp = T.metres_per_camera_px(tr, np.where(np.isfinite(s0), s0, panel_z))
        sigma_panel_cam = float(T.blur_sigma_px(tr, panel_z))
        self._sigma_panel_cam = sigma_panel_cam

        def rect_coverage(half_w: float, half_h: float) -> np.ndarray:
            d = np.minimum(half_w - np.abs(X0), half_h - np.abs(Y0)) / mpp
            return np.clip(0.5 + np.nan_to_num(d, nan=-1e3), 0.0, 1.0).astype(np.float32)

        self._cov_active = _blur(rect_coverage(w / 2, h / 2), sigma_panel_cam)
        b = tr.bezel_m
        self._cov_body = np.maximum(_blur(rect_coverage(w / 2 + b, h / 2 + b), sigma_panel_cam), self._cov_active)

        # Prefilter of the TV image in TV pixels: optical blur of the panel + photosite area.
        tv_per_cam = float(T.metres_per_camera_px(tr, panel_z) / tr.tv_pitch_m()[0])
        self._tv_per_cam_px = tv_per_cam
        s_opt_tv = tr.sigma_per_coc_diameter * T.panel_blur_tv_px(tr, panel_z)
        self._sigma_tv_px = float(np.sqrt(s_opt_tv ** 2 + (tr.pixel_sigma_px * tv_per_cam) ** 2))

        # Region of the TV image actually seen (crop: the prefilter only runs there).
        margin = int(np.ceil(4 * self._sigma_tv_px)) + 3
        seen = (u_tv > -1) & (u_tv < self._W_tv) & (v_tv > -1) & (v_tv < self._H_tv)
        if seen.any():
            u0 = max(0, int(np.floor(u_tv[seen].min())) - margin)
            u1 = min(self._W_tv, int(np.ceil(u_tv[seen].max())) + margin + 1)
            v0 = max(0, int(np.floor(v_tv[seen].min())) - margin)
            v1 = min(self._H_tv, int(np.ceil(v_tv[seen].max())) + margin + 1)
        else:
            u0, v0, u1, v1 = 0, 0, min(self._W_tv, 8), min(self._H_tv, 8)
        self._crop = (u0, v0, u1, v1)
        mu = np.clip(u_tv - u0, -64, u1 - u0 + 64).astype(np.float32)
        mv = np.clip(v_tv - v0, -64, v1 - v0 + 64).astype(np.float32)
        self._tv_map = cv2.convertMaps(mu, mv, cv2.CV_16SC2)

        # TV pixel grid (moire): modulation point-sampled at the photosite centres, attenuated at 1 cycle / TV pixel
        # by the MTF of the optical blur exp(−2π²σ²f²) and by that of the photosite area (box of tv_per_cam TV
        # pixels: |sinc|).
        mtf = float(np.exp(-2 * np.pi ** 2 * s_opt_tv ** 2) * abs(np.sinc(tv_per_cam)))
        self._grid_raw = (0.5 * (np.cos(2 * np.pi * u_tv) + np.cos(2 * np.pi * v_tv))).astype(np.float32)
        self._grid_mtf = mtf
        self._panel_gain = np.nan_to_num(T.panel_gain(tr, X0, Y0), nan=1.0).astype(np.float32)
        self._panel_tint = np.nan_to_num(T.panel_tint(tr, Y0), nan=1.0).astype(np.float32)

        # Vignetting, matrix, curve.
        self._vign = T.vignetting(tr)
        self._M = T.camera_matrix(tr).astype(np.float32)
        idx = np.arange(_CURVE_SIZE, dtype=np.float64) / (_CURVE_SIZE - 1)
        lin = idx * idx * _CURVE_MAX
        self._curve_enc = T.camera_curve(tr, lin).astype(np.float32)
        self._curve_sigma = T.noise_sigma(tr, self._curve_enc).astype(np.float32)

        # Room (wall, picture frame, skirting board, ceiling, floor), blurred at the wall depth.
        room, room_z = self._render_room()
        self._room = _blur(room, float(T.blur_sigma_px(tr, room_z)))
        self._bezel = np.float32(tr.bezel_reflectance * tr.room_illuminance)

        # "Camera view" reference (undistorted pinhole grid): rays, panel, distortion maps.
        K = tr.K
        self._dist_map = cv2.convertMaps((K[0, 0] * xn + K[0, 2]).astype(np.float32),
                                         (K[1, 1] * yn + K[1, 2]).astype(np.float32), cv2.CV_16SC2)
        xu = (xx - K[0, 2]) / K[0, 0]
        yu = (yy - K[1, 2]) / K[1, 1]
        uX, uY, uZ = T.rays_tv(tr, xu, yu)
        with np.errstate(divide="ignore", invalid="ignore"):
            su = np.where(uZ < 0, -C[2] / uZ, cfg.render.infinite_depth_m)
        self._panel_depth_ref = su.astype(np.float32)
        Xr, Yr = C[0] + su * uX, C[1] + su * uY
        self._panel_gain_ref = T.panel_gain(tr, Xr, Yr).astype(np.float32)
        self._panel_tint_ref = T.panel_tint(tr, Yr).astype(np.float32)
        self._gamma_shift_ref = T.viewing_gamma_shift(tr, Xr, Yr).astype(np.float32)

    def _intersect_plane(self, point: np.ndarray, normal: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Intersection of every camera ray with a plane: (X, Y, Z, s) with s = camera depth (inf if missed)."""
        dX, dY, dZ = self._d
        C = self._C
        n = np.asarray(normal, dtype=np.float64)
        denom = n[0] * dX + n[1] * dY + n[2] * dZ
        num = float(n @ (np.asarray(point, dtype=np.float64) - C))
        with np.errstate(divide="ignore", invalid="ignore"):
            s = num / denom
        s = np.where(np.isfinite(s) & (s > 0), s, np.inf)
        return C[0] + s * dX, C[1] + s * dY, C[2] + s * dZ, s

    def _intersect_z(self, z0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X, Y, _, s = self._intersect_plane(np.array([0.0, 0.0, z0]), np.array([0.0, 0.0, 1.0]))
        return X, Y, s

    def _render_room(self) -> tuple[np.ndarray, float]:
        tr = self.truth
        dX, dY, dZ = self._d
        C = self._C
        X, Y, s_wall = self._intersect_z(tr.wall_z_m)
        ceiling_y = tr.floor_y_m + tr.ceiling_height_m
        with np.errstate(divide="ignore", invalid="ignore"):
            s_ceiling = np.where(dY > 0, (ceiling_y - C[1]) / dY, np.inf)
            s_floor = np.where(dY < 0, (tr.floor_y_m - C[1]) / dY, np.inf)
        s = np.minimum(np.minimum(s_wall, s_ceiling), s_floor)
        img = np.empty(X.shape + (3,), np.float32)
        e = tr.room_illuminance
        img[:] = T.linear_color(tr.wall_color, e)
        x0, y0, x1, y1 = tr.picture_rect_m
        fw = tr.picture_frame_width_m
        in_frame = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        img[in_frame] = T.linear_color(tr.frame_wood_color, e)
        in_picture = (X >= x0 + fw) & (X <= x1 - fw) & (Y >= y0 + fw) & (Y <= y1 - fw)
        k = np.clip((Y - (y0 + fw)) / max(y1 - y0 - 2 * fw, 1e-6), 0, 1)[..., None]
        top = srgb_to_linear(np.asarray(tr.picture_top_color, np.float32))
        bottom = srgb_to_linear(np.asarray(tr.picture_bottom_color, np.float32))
        picture = (bottom * (1 - k) + top * k) * e
        img[in_picture] = picture[in_picture]
        img[Y <= tr.floor_y_m + tr.skirting_height_m] = T.linear_color(tr.skirting_color, e)
        img[(s == s_ceiling) & np.isfinite(s)] = T.linear_color(tr.ceiling_color, e)
        img[(s == s_floor) & np.isfinite(s)] = T.linear_color(tr.floor_color, e)
        z = float(np.median(s_wall[np.isfinite(s_wall)]))
        return img, z

    # ------------------------------------------------------------------
    # Object layers (presenter, probe, table)
    # ------------------------------------------------------------------
    def _make_layer(self, mask: np.ndarray, color: np.ndarray, z: float) -> _Layer:
        """Antialiased, depth-blurred layer (premultiplied: colour and coverage blurred by the same kernel)."""
        s = max(float(T.blur_sigma_px(self.truth, z)), 0.5)
        m = mask.astype(np.float32)
        alpha = _blur(m, s)
        premult = _blur((color * m[..., None]).astype(np.float32), s)
        return _Layer(alpha=alpha, premult=premult, z=z)

    def _presenter_layer(self) -> _Layer:
        tr = self.truth
        X, Y, s = self._intersect_z(tr.presenter_z_m)
        a, b = tr.head_semi_axes_m
        yc = tr.head_top_y_m - b
        head = ((X / a) ** 2 + ((Y - yc) / b) ** 2) <= 1.0
        hair = head & (Y > yc + 0.35 * b)
        shoulder_y = yc - b - 0.05
        half = tr.shoulder_width_m / 2
        torso_h = 0.12
        neck = (np.abs(X) <= 0.45 * a) & (Y <= yc - 0.6 * b) & (Y >= shoulder_y - torso_h)
        shoulders = ((((X / half) ** 2 + ((Y - (shoulder_y - torso_h)) / torso_h) ** 2) <= 1.0)
                     & (Y >= shoulder_y - torso_h))
        chest = (np.abs(X) <= half) & (Y < shoulder_y - torso_h) & (Y >= tr.floor_y_m)
        body = shoulders | chest
        mask = (head | neck | body) & np.isfinite(s)
        color = np.zeros(X.shape + (3,), np.float32)
        e = tr.subject_illuminance
        color[body] = T.linear_color(tr.shirt_color, e)
        color[neck | head] = T.linear_color(tr.skin_color, e)
        color[hair] = T.linear_color(tr.hair_color, e)
        z = float(np.median(s[mask])) if mask.any() else float(self._panel_z)
        return self._make_layer(mask, color, z)

    def _probe_layer(self) -> _Layer:
        tr = self.truth
        P = T.true_probe_position(tr)
        right, up, n = T.probe_card_basis(tr)
        r = tr.probe_radius_m
        # Cylinder (vertical silhouette, shaded) behind the card.
        n_h = np.array([n[0], 0.0, n[2]])
        n_h /= max(np.linalg.norm(n_h), 1e-9)
        Pc = P - r * n_h
        Xc, Yc, Zc, sc = self._intersect_plane(Pc, n)
        ac = (Xc - Pc[0]) * right[0] + (Yc - Pc[1]) * right[1] + (Zc - Pc[2]) * right[2]
        bc = (Xc - Pc[0]) * up[0] + (Yc - Pc[1]) * up[1] + (Zc - Pc[2]) * up[2]
        body = (np.abs(ac) <= r) & (bc >= -0.09) & (bc <= 0.07)
        pole = (np.abs(ac) <= 0.35 * r) & (Yc >= tr.floor_y_m) & (bc < -0.09)
        cylinder = (body | pole) & np.isfinite(sc)
        shading = np.sqrt(np.clip(1.0 - (np.nan_to_num(ac) / r) ** 2, 0.0, 1.0)) * 0.6 + 0.4
        gray = T.linear_color(tr.probe_color, tr.subject_illuminance).astype(np.float32)
        color = (shading[..., None] * gray).astype(np.float32) * cylinder[..., None]
        # White card + marker, in the plane through P facing the camera.
        X, Y, Z, s = self._intersect_plane(P, n)
        a = (X - P[0]) * right[0] + (Y - P[1]) * right[1] + (Z - P[2]) * right[2]
        b = (X - P[0]) * up[0] + (Y - P[1]) * up[1] + (Z - P[2]) * up[2]
        size = tr.probe_marker_size_m
        half_card = size / 2 * (1 + 2 * tr.probe_card_margin)
        card = (np.abs(a) <= half_card) & (np.abs(b) <= half_card) & np.isfinite(s)
        z_card = float(np.median(s[card])) if card.any() else float(self._panel_z)
        marker_px = size / float(T.metres_per_camera_px(tr, z_card))
        tex_side = int(max(64, 2 * np.ceil(marker_px)))
        marker = cv2.aruco.generateImageMarker(dictionary(tr.probe_marker_dictionary), int(tr.probe_marker_id),
                                               tex_side, borderBits=1)
        tex_margin = int(round(tex_side * tr.probe_card_margin))
        tex = np.full((tex_side + 2 * tex_margin,) * 2, 255, np.uint8)
        tex[tex_margin:tex_margin + tex_side, tex_margin:tex_margin + tex_side] = marker
        n_tex = tex.shape[0]
        tex_f = _blur(tex.astype(np.float32) / 255.0, 0.5 * tex_side / max(marker_px, 1.0))
        mu = ((a + half_card) / (2 * half_card) * n_tex - 0.5)
        mv = ((half_card - b) / (2 * half_card) * n_tex - 0.5)
        mu = np.where(np.isfinite(mu), mu, -10).astype(np.float32)
        mv = np.where(np.isfinite(mv), mv, -10).astype(np.float32)
        refl = cv2.remap(tex_f, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ink, paper = 0.03, 0.85
        refl = (ink + (paper - ink) * refl) * tr.subject_illuminance
        color[card] = refl[card][:, None] * np.ones(3, np.float32)
        return self._make_layer(cylinder | card, color, z_card)

    def _table_layer(self) -> _Layer:
        tr = self.truth
        d = self._d
        C = self._C
        lo = np.array([-tr.table_half_width_m, tr.floor_y_m, tr.table_back_z_m])
        hi = np.array([tr.table_half_width_m, tr.table_top_y_m, tr.table_front_z_m])
        tmin = np.full(d[0].shape, -np.inf)
        tmax = np.full(d[0].shape, np.inf)
        face = np.zeros(d[0].shape, np.int8)
        for k in range(3):
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo[k] - C[k]) / d[k]
                t2 = (hi[k] - C[k]) / d[k]
            near = np.fmin(t1, t2)
            far = np.fmax(t1, t2)
            inside = bool(lo[k] <= C[k] <= hi[k])
            near = np.where(d[k] == 0, -np.inf if inside else np.inf, near)
            far = np.where(d[k] == 0, np.inf if inside else -np.inf, far)
            face = np.where(near > tmin, k, face).astype(np.int8)
            tmin = np.maximum(tmin, near)
            tmax = np.minimum(tmax, far)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0)
        e = tr.room_illuminance * tr.outdoor_light
        color = np.zeros(d[0].shape + (3,), np.float32)
        color[hit & (face == 1)] = T.linear_color(tr.table_top_color, e)
        color[hit & (face != 1)] = T.linear_color(tr.table_front_color, e)
        z = float(np.median(tmin[hit])) if hit.any() else float(self._panel_z)
        return self._make_layer(hit, color, z)

    def _layer(self, name: str) -> _Layer:
        key = name
        if name == "probe":
            key = f"probe:{tuple(np.round(T.true_probe_position(self.truth), 6))}"
        elif name == "table":
            key = f"table:{self.truth.outdoor_light}"
        if key not in self._layer_cache:
            self._layer_cache[key] = {"presenter": self._presenter_layer, "probe": self._probe_layer,
                                      "table": self._table_layer}[name]()
        return self._layer_cache[key]

    # ------------------------------------------------------------------
    # Static composite (depends on the properties, not on the displayed image)
    # ------------------------------------------------------------------
    def _static(self) -> tuple[np.ndarray, np.ndarray]:
        """(A_tv (H, W): gain applied to the TV light, B (H, W, 3): everything else), camera linear."""
        key = ("static", self._version)
        if self._static_key == key and self._static_value is not None:
            return self._static_value
        tr = self.truth
        f = np.float32(tr.outdoor_light)
        ca = self._cov_active[..., None]
        cb = self._cov_body[..., None]
        base = self._bezel * f * (cb - ca) + self._room * f * (1.0 - cb)
        panel_add = T.panel_ambient(tr).astype(np.float32)[None, None, :] * np.ones_like(ca)
        if tr.ring_light:
            xr, yr = tr.ring_spot_center_m
            d2 = (self._X0 - xr) ** 2 + (self._Y0 - yr) ** 2
            spot = tr.ring_black_lift + tr.ring_spot_amplitude * np.exp(-d2 / (2 * tr.ring_spot_radius_m ** 2))
            spot = np.nan_to_num(spot, nan=0.0)
            panel_add = panel_add + (spot[..., None] * np.asarray(tr.ring_color)[None, None, :]).astype(np.float32)
        base = base + panel_add * ca
        transmission = np.ones(ca.shape[:2], np.float32)
        layers = []
        if self._presenter:
            layers.append(self._layer("presenter"))
        if self._probe:
            layers.append(self._layer("probe"))
        if self._table:
            layers.append(self._layer("table"))
        for layer in sorted(layers, key=lambda c: -c.z):      # farthest to nearest
            a = layer.alpha[..., None]
            base = base * (1.0 - a) + layer.premult
            transmission *= 1.0 - layer.alpha
        gain_tv = self._panel_gain.copy()
        if tr.moire:
            gain_tv *= 1.0 + tr.grid_contrast * self._grid_mtf * self._grid_raw
        A_tv = (gain_tv * self._cov_active * transmission * self._vign).astype(np.float32)
        B = cv2.transform((base * self._vign[..., None]).astype(np.float32), self._M)
        self._static_key = key
        self._static_value = (A_tv, B)
        return A_tv, B

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    def _invalidate(self) -> None:
        self._version += 1

    @property
    def probe_present(self) -> bool:
        return self._probe

    @probe_present.setter
    def probe_present(self, value: bool) -> None:
        self._probe = bool(value)
        self._invalidate()

    @property
    def probe_position(self) -> np.ndarray:
        """Centre of the probe marker (TV frame, metres)."""
        return T.true_probe_position(self.truth)

    @probe_position.setter
    def probe_position(self, p) -> None:
        self.truth.probe_position_m = np.asarray(p, dtype=np.float64).reshape(3).copy()
        self._invalidate()

    @property
    def presenter_present(self) -> bool:
        return self._presenter

    @presenter_present.setter
    def presenter_present(self, value: bool) -> None:
        self._presenter = bool(value)
        self._invalidate()

    @property
    def table_present(self) -> bool:
        return self._table

    @table_present.setter
    def table_present(self, value: bool) -> None:
        self._table = bool(value)
        self._invalidate()

    # Short alias.
    table = table_present

    @property
    def noise_enabled(self) -> bool:
        return self._noise

    @noise_enabled.setter
    def noise_enabled(self, value: bool) -> None:
        self._noise = bool(value)

    @property
    def flicker(self) -> bool:
        return self.truth.flicker

    @flicker.setter
    def flicker(self, value: bool) -> None:
        self.truth.flicker = bool(value)
        self._invalidate()

    @property
    def moire(self) -> bool:
        return self.truth.moire

    @moire.setter
    def moire(self, value: bool) -> None:
        self.truth.moire = bool(value)
        self._invalidate()

    @property
    def ring_light(self) -> bool:
        return self.truth.ring_light

    @ring_light.setter
    def ring_light(self, value: bool) -> None:
        self.truth.ring_light = bool(value)
        self._invalidate()

    @property
    def outdoor_light(self) -> float:
        return self.truth.outdoor_light

    @outdoor_light.setter
    def outdoor_light(self, value: float) -> None:
        self.truth.outdoor_light = float(value)
        self._invalidate()

    @property
    def latency_frames(self) -> int:
        return self.truth.latency_frames

    @latency_frames.setter
    def latency_frames(self, value: int) -> None:
        self.truth.latency_frames = int(value)

    @property
    def index(self) -> int:
        """Index of the next captured frame."""
        return self._index

    @property
    def visible_pattern_id(self) -> Optional[int]:
        """Id of the pattern shown by the next frame (latency included)."""
        self._apply_queue()
        return self._current.pattern_id

    @property
    def panel_coverage(self) -> np.ndarray:
        """(H, W) float32: fraction of each camera pixel covered by the active area (before occluders)."""
        return self._cov_active

    def occluder_alpha(self) -> np.ndarray:
        """(H, W) float32: coverage of the enabled objects (presenter, probe, table) over the scene."""
        transmission = np.ones((self._H, self._W), np.float32)
        for name, on in (("presenter", self._presenter), ("probe", self._probe), ("table", self._table)):
            if on:
                transmission *= 1.0 - self._layer(name).alpha
        return 1.0 - transmission

    # ------------------------------------------------------------------
    # Display and capture
    # ------------------------------------------------------------------
    def _to_camera(self, tv_image: np.ndarray) -> np.ndarray:
        tr = self.truth
        u0, v0, u1, v1 = self._crop
        codes = (np.arange(256, dtype=np.float64) / 255.0)[:, None] * np.ones(3)
        lut = T.tv_emission(tr, codes)
        crop = np.ascontiguousarray(tv_image[v0:v1, u0:u1])
        emission = cv2.LUT(crop, lut.astype(np.float32).reshape(1, 256, 3))
        if tr.abl:   # automatic brightness limiting: one factor from the mean level of the WHOLE picture
            emission *= np.float32(T.abl_factor(tr, HL.picture_level(tr, tv_image)))
        if tr.gamma_per_deg:
            # x^(γ + dγ) = x^γ · exp(dγ · ln x), dγ per TV row (vertical viewing angle of the displayed pixel)
            ln = np.log(np.maximum(codes, 0.5 / 255.0)).astype(np.float32).reshape(1, 256, 3)
            log_x = cv2.LUT(crop, ln)
            rows = np.arange(v0, v1, dtype=np.float64)
            zoom = 1.0 + float(tr.overscan)
            _, Y = T.tv_px_to_m(tr, np.zeros_like(rows), rows)
            dg = T.viewing_gamma_shift(tr, np.zeros_like(rows), Y * zoom).astype(np.float32)
            emission = emission * np.exp(log_x * dg[:, None, None])
        emission = _blur(emission, self._sigma_tv_px)
        m1, m2 = self._tv_map
        return cv2.remap(emission, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _as_tv_image(self, tv_image: np.ndarray, copy: bool = True) -> np.ndarray:
        img = np.asarray(tv_image)
        if img.dtype != np.uint8:
            img = to_uint8(img)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        if img.ndim != 3 or img.shape[:2] != (self._H_tv, self._W_tv) or img.shape[2] != 3:
            raise ValueError(f"Expected a {self._W_tv}x{self._H_tv} RGB TV image, got {img.shape}")
        return np.array(img, copy=True, order="C") if copy else np.ascontiguousarray(img)

    def show(self, tv_image: np.ndarray, pattern_id: Optional[int] = None) -> None:
        """Show an RGB uint8 (H_tv, W_tv, 3) image. The next `latency_frames` frames still show the previous one.

        Also stops a playing loop (with the same latency)."""
        img = self._as_tv_image(tv_image)
        shown = _Shown(pattern_id=pattern_id, image=img, tv_cam=self._to_camera(img), display_time=self.studio_time)
        self._prepare_shown(shown)   # eager, so that capture() stays fast after a switch
        self._queue.append((self._index + max(0, int(self.truth.latency_frames)), shown))
        self._queue.sort(key=lambda e: e[0])

    def play_loop(self, frames_or_provider: FramesOrProvider, fps: float, start_time: Optional[float] = None, *,
                  pattern_id: int = -1, n_frames: Optional[int] = None, prepare: bool = True) -> None:
        """Play a seamless loop on the TV (the simulated `tv.play_loop`, ARCHITECTURE.md §12).

        `frames_or_provider`: a sequence of N TV images (list, (N, H, W, 3) array or memmap), or a callable
        index -> TV image together with `n_frames`. `fps`: loop frame rate. `start_time`: studio time (seconds, the
        frame clock) of loop frame 0 (the phase origin); None = now (`studio_time`). A past start time only sets the
        phase: the TV switches to the loop now, at loop frame floor((now − start)·fps) mod N.
        `pattern_id`: the `id` of the play_loop message (−1 = backdrop), reported by `visible_pattern_id` and
        `tv.loop_frame`.
        The camera sees the loop `latency_frames` frames after it starts (like `show()`). `prepare`: precompute the
        first loop frames the camera will see (up to `loop_cache_frames`), so that `capture()` stays fast; a frame
        not in the cache costs about one `show()` when first captured.
        """
        fps = float(fps)
        if not fps > 0:
            raise ValueError(f"The loop frame rate must be positive, got {fps}")
        if callable(frames_or_provider):
            if n_frames is None:
                raise ValueError("A frame provider needs n_frames")
            n = int(n_frames)
        else:
            n = len(frames_or_provider) if n_frames is None else int(n_frames)
        if n < 1:
            raise ValueError("A loop needs at least one frame")
        now = self.studio_time
        start = now if start_time is None else float(start_time)
        # A start in the past only sets the phase: the TV switches to the loop now (after what was shown before).
        loop = _Loop(pattern_id=int(pattern_id), frames=frames_or_provider, n_frames=n, fps=fps, start_time=start,
                     display_time=max(start, now))
        latency = max(0, int(self.truth.latency_frames))
        # First camera frame k with (k - latency) / fps_camera >= display time.
        activation = int(math.ceil(loop.display_time * self._fps - 1e-6)) + latency
        self._queue.append((activation, loop))
        self._queue.sort(key=lambda e: e[0])
        if prepare:
            wanted = min(n, max(1, int(self.loop_cache_frames)))
            seen: list[int] = []
            k = max(activation, self._index)
            last = k + 2 * wanted * (1 + int(math.ceil(self._fps / fps)))
            while len(seen) < wanted and k < last:
                idx = self._loop_index_seen(loop, k)
                if idx not in seen:
                    seen.append(idx)
                    self._loop_shown(loop, idx)
                k += 1

    def _apply_queue(self) -> None:
        while self._queue and self._queue[0][0] <= self._index:
            self._current = self._queue.pop(0)[1]

    def _curve_index(self, lin: np.ndarray) -> np.ndarray:
        x = np.multiply(lin, np.float32(1.0 / _CURVE_MAX))
        np.clip(x, 0.0, 1.0, out=x)
        cv2.sqrt(x, x)
        x *= np.float32(_CURVE_SIZE - 1)
        x += np.float32(0.5)
        return x.astype(np.uint16)

    def _curve(self, lin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = self._curve_index(lin)
        return self._curve_enc[idx], self._curve_sigma[idx]

    def _prepare_shown(self, shown: _Shown) -> None:
        if shown.version == self._version:
            return
        A_tv, B = self._static()
        shown.lin_tv = cv2.transform(shown.tv_cam * self._panel_tint, self._M) * A_tv[..., None]
        if self.truth.flicker:
            shown.enc, shown.sigma = None, None
        else:
            shown.enc, shown.sigma = self._curve(shown.lin_tv + B)
        shown.version = self._version

    # ------------------------------------------------------------------
    # Loops
    # ------------------------------------------------------------------
    def _loop_index_seen(self, loop: _Loop, frame_index: int) -> int:
        """Loop frame recorded by camera frame `frame_index` (display state at t_k − latency)."""
        t_seen = (frame_index - max(0, int(self.truth.latency_frames))) / self._fps
        n = loop.absolute_frame(self.truth, t_seen)
        return 0 if n is None else n % loop.n_frames

    def _loop_shown(self, loop: _Loop, idx: int) -> _Shown:
        """Prepared loop frame (compact: curve index, or TV linear light under flicker), LRU-cached."""
        entry = loop.cache.get(idx)
        if entry is not None and entry.version == self._version:
            loop.cache.move_to_end(idx)
            return entry
        img = self._as_tv_image(loop.image(idx), copy=False)
        shown = _Shown(pattern_id=loop.pattern_id, image=img, tv_cam=self._to_camera(img),
                       display_time=loop.display_time)
        A_tv, B = self._static()
        lin_tv = cv2.transform(shown.tv_cam * self._panel_tint, self._M) * A_tv[..., None]
        shown.tv_cam = None
        shown.image = None
        if self.truth.flicker:
            shown.lin_tv = lin_tv
        else:
            shown.curve_index = self._curve_index(lin_tv + B)
        shown.version = self._version
        loop.cache[idx] = shown
        loop.cache.move_to_end(idx)
        while len(loop.cache) > max(1, int(self.loop_cache_frames)):
            loop.cache.popitem(last=False)
        return shown

    def capture(self, noise: Optional[bool] = None) -> Frame:
        """Render the next frame (RGB uint8 portrait); t = index / fps, then index += 1."""
        self._apply_queue()
        tr = self.truth
        t = self._index / self._fps
        current = self._current
        if isinstance(current, _Loop):
            loop_idx = self._loop_index_seen(current, self._index)
            shown = self._loop_shown(current, loop_idx)
            self._last_loop_index = loop_idx
        else:
            shown = current
            self._prepare_shown(shown)
            self._last_loop_index = None
        if tr.flicker:
            _, B = self._static()
            rows = np.arange(self._H, dtype=np.float32) / self._H
            g = 1.0 + tr.flicker_amplitude * np.sin(2 * np.pi * (tr.flicker_cycles_per_frame * rows
                                                                 - tr.flicker_cycles_per_second * t))
            enc, sigma = self._curve(shown.lin_tv * g.astype(np.float32)[:, None, None] + B)
        elif shown.curve_index is not None:
            enc, sigma = self._curve_enc[shown.curve_index], self._curve_sigma[shown.curve_index]
        else:
            enc, sigma = shown.enc, shown.sigma
        with_noise = self._noise if noise is None else bool(noise)
        if with_noise:
            x = self._rng.standard_normal(enc.shape, dtype=np.float32)
            x *= sigma
            x += enc
        else:
            x = enc.copy()
        x *= np.float32(255.0)
        x += np.float32(0.5)
        np.clip(x, 0.0, 255.0, out=x)
        frame = Frame(image=x.astype(np.uint8), t=t, index=self._index)
        self._index += 1
        return frame

    # ------------------------------------------------------------------
    # Clocks and TV-page messages (ARCHITECTURE.md §12)
    # ------------------------------------------------------------------
    @property
    def studio_time(self) -> float:
        """Studio (frame clock) time of the next captured frame, seconds."""
        return self._index / self._fps

    @property
    def last_loop_index(self) -> Optional[int]:
        """Loop frame recorded by the last captured frame (None if it showed a static image)."""
        return self._last_loop_index

    def page_time_ms(self, t: Optional[float] = None) -> float:
        """TV page clock (`performance.now()`, ms) at studio time t (default: `studio_time`)."""
        return 1000.0 * T.page_time_s(self.truth, self.studio_time if t is None else float(t))

    def studio_time_from_page_ms(self, page_time_ms: float) -> float:
        """Studio time of a TV page time (ground truth of the clock model the server must estimate)."""
        return T.studio_time_from_page_s(self.truth, float(page_time_ms) / 1000.0)

    def _displayed_at(self, t: float) -> Union[_Shown, _Loop]:
        """What the TV itself shows at studio time t (no camera latency)."""
        best = None
        for entry in [self._current] + [e for _, e in self._queue]:
            if entry.display_time <= t + 1e-9 and (best is None or entry.display_time >= best.display_time):
                best = entry
        return best if best is not None else self._current

    def displayed_loop_index(self, t: Optional[float] = None) -> Optional[int]:
        """Loop frame the TV displays at studio time t (default `studio_time`); None if no loop is displayed."""
        t = self.studio_time if t is None else float(t)
        entry = self._displayed_at(t)
        if not isinstance(entry, _Loop):
            return None
        n = entry.absolute_frame(self.truth, t)
        return None if n is None else n % entry.n_frames

    def loop_index_for_frame(self, frame_index: int) -> Optional[int]:
        """Loop frame recorded by camera frame `frame_index` (display state at t_k − latency_frames / fps)."""
        t_seen = (int(frame_index) - max(0, int(self.truth.latency_frames))) / self._fps
        return self.displayed_loop_index(t_seen)

    def tv_loop_frame(self, t: Optional[float] = None) -> Optional[dict[str, Any]]:
        """`tv.loop_frame` message for the loop frame presented at studio time t (None if no loop is displayed).

        `page_time_ms` is the page-clock PRESENTATION time of that frame (rVFC `expectedDisplayTime`),
        `media_time` its time in the looping video (index / fps)."""
        t = self.studio_time if t is None else float(t)
        entry = self._displayed_at(t)
        if not isinstance(entry, _Loop):
            return None
        n = entry.absolute_frame(self.truth, t)
        if n is None:
            return None
        index = n % entry.n_frames
        page_ms = 1000.0 * (T.page_time_s(self.truth, entry.start_time) + n / entry.fps)
        return {"type": "tv.loop_frame", "id": entry.pattern_id, "index": int(index),
                "media_time": index / entry.fps, "page_time_ms": page_ms}

    def tv_loop_frame_messages(self, t_start: float, t_end: float, period_s: float = 0.5
                               ) -> list[tuple[float, dict[str, Any]]]:
        """The `tv.loop_frame` messages the page sends between two studio times (one every `period_s`), each with
        its arrival time at the server (studio clock: presentation + `truth.tv_message_delay_s`)."""
        out = []
        for t in np.arange(float(t_start), float(t_end), float(period_s)):
            msg = self.tv_loop_frame(float(t))
            if msg is not None:
                out.append((self.studio_time_from_page_ms(msg["page_time_ms"]) + self.truth.tv_message_delay_s, msg))
        return out

    def tv_ping(self, t: Optional[float] = None) -> dict[str, Any]:
        """`tv.ping` the page sends at studio time t (default `studio_time`)."""
        return {"type": "tv.ping", "page_time_ms": self.page_time_ms(t)}

    def tv_pong(self, ping: dict[str, Any], server_time: Optional[float] = None) -> dict[str, Any]:
        """`tv.pong` (server -> TV) answering `ping`; `server_time` defaults to the studio time at which the ping
        reaches the server (sent + `truth.tv_message_delay_s`)."""
        if server_time is None:
            server_time = self.studio_time_from_page_ms(ping["page_time_ms"]) + self.truth.tv_message_delay_s
        return {"type": "tv.pong", "page_time_ms": float(ping["page_time_ms"]), "server_time": float(server_time)}

    def ping_exchange(self, t: Optional[float] = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """(tv.ping sent at studio time t, the tv.pong a server on the studio clock answers)."""
        ping = self.tv_ping(t)
        return ping, self.tv_pong(ping)

    # ------------------------------------------------------------------
    # Light at the head position (ARCHITECTURE.md §13)
    # ------------------------------------------------------------------
    def displayed_tv_image(self, t: Optional[float] = None) -> np.ndarray:
        """The uint8 TV image displayed at studio time t (default `studio_time`; loop frame resolved)."""
        t = self.studio_time if t is None else float(t)
        entry = self._displayed_at(t)
        if isinstance(entry, _Loop):
            n = entry.absolute_frame(self.truth, t)
            return self._as_tv_image(entry.image(0 if n is None else n % entry.n_frames), copy=False)
        return entry.image

    def head_position(self) -> np.ndarray:
        """Where the head HDRI is taken: the probe position (by default the centre of the presenter's head)."""
        return T.true_probe_position(self.truth)

    def _head_geometry(self, width: int, position: np.ndarray, supersample: int) -> HL.HeadGeometry:
        key = (_truth_key(self.truth), int(width), tuple(np.round(position, 9)), int(supersample), self._table)
        if self._head_cache is None or self._head_cache[0] != key:
            geometry = HL.build_geometry(self.truth, position, width, supersample, table=self._table)
            self._head_cache = (key, geometry)
        return self._head_cache[1]

    def capture_hdr_at_head(self, width: int = 512, *, position: Optional[np.ndarray] = None,
                            tv_image: Optional[np.ndarray] = None, supersample: int = 3) -> np.ndarray:
        """Linear equirect HDRI (width / 2, width, 3) float32 at the head position (`head_position()`).

        Radiance relative to the TV full-white emission; convention in `studio.simulation.head_light` (centre = +Z
        towards the camera, TV behind at φ = ±π). The TV shows `tv_image` or else the image displayed now
        (`displayed_tv_image()`). The geometry is cached; edit `truth` then call again (no refresh needed)."""
        P = self.head_position() if position is None else np.asarray(position, dtype=np.float64).reshape(3)
        geometry = self._head_geometry(width, P, supersample)
        img = self.displayed_tv_image() if tv_image is None else self._as_tv_image(tv_image, copy=False)
        return HL.render_hdr(self.truth, geometry, img)

    def capture_brackets(self, times: Optional[Sequence[float]] = None, *, width: int = 512,
                         position: Optional[np.ndarray] = None, hdr: Optional[np.ndarray] = None,
                         noise: bool = True) -> list[np.ndarray]:
        """Bracketed LDR exposures (uint8 equirects) of the head HDRI, one per exposure time (seconds, default
        `truth.probe_bracket_times_s`): sensor = HDR × time × `truth.probe_sensitivity`, clipped at 1, sRGB curve,
        noise, 8 bits."""
        times = list(self.truth.probe_bracket_times_s if times is None else times)
        if any(not float(x) > 0 for x in times):
            raise ValueError(f"Exposure times must be positive: {times}")
        hdr = self.capture_hdr_at_head(width, position=position) if hdr is None else np.asarray(hdr, np.float32)
        rng = self._probe_rng if noise else None
        return [HL.bracket(self.truth, hdr, float(x), rng) for x in times]

    def tv_abl_factor(self, tv_image: Optional[np.ndarray] = None) -> float:
        """Automatic brightness limiting factor of the panel for an image (default: the one displayed now)."""
        img = self.displayed_tv_image() if tv_image is None else self._as_tv_image(tv_image, copy=False)
        return T.abl_factor(self.truth, HL.picture_level(self.truth, img))

    # ------------------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------------------
    def true_pose(self) -> TVPose:
        return T.true_pose(self.truth)

    def true_camera(self) -> CameraModel:
        return T.true_camera(self.truth)

    def true_seam(self) -> tuple[np.ndarray, float]:
        """Top edge of the active area in RAW camera pixels: (points (N, 2) at integer columns, mean y)."""
        return T.true_seam(self.truth)

    def true_probe_position(self) -> np.ndarray:
        """Centre of the probe marker, TV frame (metres)."""
        return T.true_probe_position(self.truth)

    def probe_marker_corners_px(self) -> np.ndarray:
        """Projected corners (4, 2) of the probe marker, raw camera pixels, ArUco order."""
        return T.project(self.truth, T.probe_marker_corners_tv(self.truth))

    def color_chain(self, rgb_srgb: np.ndarray) -> np.ndarray:
        """Encoded sRGB sent to the TV -> camera-encoded RGB (TV then camera, no spatial effect, no noise)."""
        return T.color_chain(self.truth, rgb_srgb)

    def vignetting(self) -> np.ndarray:
        """Linear lens gain map (H, W) float32."""
        return self._vign.copy()

    def panel_blur_tv_px(self) -> float:
        """Diameter of the optical blur of the panel in TV pixels (truth)."""
        return T.panel_blur_tv_px(self.truth, self._panel_z)

    def project(self, points_tv: np.ndarray) -> np.ndarray:
        """Points (N, 3) in the TV frame -> raw camera pixels (N, 2)."""
        return T.project(self.truth, points_tv)

    def tv_px_to_camera_px(self, uv_tv: np.ndarray) -> np.ndarray:
        """TV pixels (N, 2) -> raw camera pixels (N, 2)."""
        uv = np.asarray(uv_tv, dtype=np.float64).reshape(-1, 2)
        X, Y = T.tv_px_to_m(self.truth, uv[:, 0], uv[:, 1])
        return T.project(self.truth, np.stack([X, Y, np.zeros_like(X)], axis=1))

    def visible_tv_rect_px(self, margin_px: float = 0.0, step_px: int = 16) -> tuple[float, float, float, float]:
        """Rectangle (u0, v0, u1, v1) in TV pixels fully seen by the camera (not hidden by enabled objects),
        shrunk by `margin_px`.

        Samples the panel every `step_px` TV pixels, then trims the worst side while a sample of the rectangle
        is not visible.
        """
        vis = (self._cov_active > 0.999) & (self.occluder_alpha() < 1e-3)
        us = np.arange(0, self._W_tv, step_px, dtype=np.float64)
        vs = np.arange(0, self._H_tv, step_px, dtype=np.float64)
        U, V = np.meshgrid(us, vs)
        uv = self.tv_px_to_camera_px(np.stack([U.ravel(), V.ravel()], axis=1))
        c = np.rint(uv[:, 0]).astype(int)
        r = np.rint(uv[:, 1]).astype(int)
        inside = (c >= 0) & (c < self._W) & (r >= 0) & (r < self._H)
        ok = np.zeros(c.shape, bool)
        ok[inside] = vis[r[inside], c[inside]]
        ok = ok.reshape(U.shape)
        if not ok.any():
            raise ValueError("No part of the panel is visible")
        rows = np.where(ok.any(axis=1))[0]
        cols = np.where(ok.any(axis=0))[0]
        i0, i1, j0, j1 = rows[0], rows[-1], cols[0], cols[-1]
        while i0 <= i1 and j0 <= j1:
            sub = ok[i0:i1 + 1, j0:j1 + 1]
            if sub.all():
                break
            faults = {"top": (~sub[0]).sum(), "bottom": (~sub[-1]).sum(),
                      "left": (~sub[:, 0]).sum(), "right": (~sub[:, -1]).sum()}
            side = max(faults, key=faults.get)
            if side == "top":
                i0 += 1
            elif side == "bottom":
                i1 -= 1
            elif side == "left":
                j0 += 1
            else:
                j1 -= 1
        return (float(us[j0] + margin_px), float(vs[i0] + margin_px), float(us[j1] - margin_px),
                float(vs[i1] - margin_px))

    def expected_camera_view(self, rgb_camera_view: np.ndarray, depth: Optional[np.ndarray] = None,
                             noise: bool = False) -> np.ndarray:
        """What the camera would record if the backdrop seen from it were shown on a TV covering the whole field.

        `rgb_camera_view`: UNDISTORTED pinhole render (H, W, 3), encoded sRGB float (or uint8), with the true camera.
        `depth`: camera z (m) per pixel; None = the whole image at the panel plane.
        Chain: TV EOTF (with the viewing-angle gamma shift, extended) -> depth blur (thin lens) -> × panel
        non-uniformity and tint (extended) -> + ambient reflection ->
        distortion -> × vignetting -> exposure, crosstalk -> curve -> (noise) -> uint8.
        """
        tr = self.truth
        rgb = np.asarray(rgb_camera_view)
        rgb = rgb.astype(np.float32) / 255.0 if rgb.dtype == np.uint8 else rgb.astype(np.float32)
        if rgb.shape[:2] != (self._H, self._W):
            raise ValueError(f"Expected a {self._W}x{self._H} camera view, got {rgb.shape}")
        E = T.tv_emission(tr, rgb, self._gamma_shift_ref).astype(np.float32)
        z = self._panel_depth_ref if depth is None else np.asarray(depth, dtype=np.float32)
        sigma = T.blur_sigma_px(tr, z).astype(np.float32)
        E = _layered_blur(E, sigma, int(self.cfg.render.blur_layers))
        E = (E * self._panel_gain_ref[..., None] * self._panel_tint_ref
             + T.panel_ambient(tr).astype(np.float32)[None, None, :])
        Ed = cv2.remap(E, self._dist_map[0], self._dist_map[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lin = cv2.transform((Ed * self._vign[..., None]).astype(np.float32), self._M)
        enc = T.camera_curve(tr, lin).astype(np.float32)
        if noise:
            enc = enc + (self._reference_rng.standard_normal(enc.shape, dtype=np.float32)
                         * T.noise_sigma(tr, enc).astype(np.float32))
        return to_uint8(enc)


def _truth_key(truth: GroundTruth) -> tuple:
    """Hashable snapshot of every truth field (cache key of the head geometry)."""
    out = []
    for f in fields(truth):
        v = getattr(truth, f.name)
        out.append((f.name, np.asarray(v).tobytes() if isinstance(v, np.ndarray) else repr(v)))
    return tuple(out)


# ---------------------------------------------------------------------------
# Adapters (FrameSource and Display protocols)
# ---------------------------------------------------------------------------

class SimulatedSource:
    """Frame source (`FrameSource` protocol) reading the virtual studio."""

    def __init__(self, studio: VirtualStudio):
        self.studio = studio
        self._open = False

    def open(self) -> None:
        self._open = True

    def read(self) -> Optional[Frame]:
        if not self._open:
            return None
        return self.studio.capture()

    def close(self) -> None:
        self._open = False


class SimulatedDisplay:
    """Display (`Display` protocol): shows the image on the virtual TV and returns immediately."""

    def __init__(self, studio: VirtualStudio):
        self.studio = studio

    async def show(self, image: np.ndarray, pattern_id: Optional[int] = None) -> None:
        self.studio.show(image, pattern_id)

    async def play_loop(self, frames_or_provider: FramesOrProvider, fps: float, *, pattern_id: int = -1,
                        start_time: Optional[float] = None, n_frames: Optional[int] = None) -> None:
        """Simulated `tv.play_loop`: the loop starts now (or at `start_time`, studio clock)."""
        self.studio.play_loop(frames_or_provider, fps, start_time, pattern_id=pattern_id, n_frames=n_frames)


__all__ = ["VirtualStudio", "SimulatedSource", "SimulatedDisplay"]
