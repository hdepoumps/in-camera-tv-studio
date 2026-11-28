"""Optical formulas: panel blur, circle of confusion, blur to add in the renders.

Notation: f = equivalent focal length (`hardware.camera.focal_mm_equiv`), N = equivalent f-number
(`hardware.camera.aperture_equiv`), p_TV = TV pixel pitch, d_s = camera -> presenter distance (= focus distance),
g = presenter -> screen gap, D = d_s + g = camera -> screen distance.

- Panel blur in TV pixels: b_TV = f·g / (N·(d_s − f)·p_TV).
- Circle of confusion of a point at camera depth Z with focus S: c = f²·|Z − S| / (N·Z·(S − f)) on the equivalent
  sensor, converted to camera pixels with fx / f.
- Blur to ADD in the TV image for a virtual object at depth Z: b_render = √(b(Z)² − b_TV,cam²) (0 if negative),
  where b_TV,cam = b(D) is the blur the lens already applies to the panel.
- On the extension plate, the full b(Z) is applied.
- `BlurModel` is the calibrated version used by the renders: Gaussian sigmas (not diameters), focus distance and
  panel blur MEASURED during the calibration (probe marker depth, edges of the geometry markers).

All functions accept scalars or numpy arrays (and then return an array of the same shape).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

import numpy as np

from studio.contracts import CameraModel, Config

Number = Union[float, np.ndarray]


def _out(x: np.ndarray, scalar: bool) -> Number:
    return float(x) if scalar else x


def tv_pitch_m(cfg: Config) -> float:
    """TV pixel pitch (geometric mean of the horizontal and vertical pitches, nearly equal)."""
    px, py = cfg.hardware.tv.pixel_pitch_m
    return float(np.sqrt(px * py))


def _f_N(cfg: Config) -> tuple[float, float]:
    cam = cfg.hardware.camera
    return cam.focal_mm_equiv / 1000.0, cam.aperture_equiv


def _fx(cfg: Config, camera: Optional[CameraModel]) -> float:
    if camera is None:
        from studio.geometry.camera import estimated_camera
        camera = estimated_camera(cfg)
    return float(camera.K_np()[0, 0])


def _default_focus(cfg: Config, focus_m: Optional[float]) -> float:
    return cfg.setup_assumptions.camera_to_presenter_m if focus_m is None else float(focus_m)


def _default_tv_distance(cfg: Config, tv_distance_m: Optional[float]) -> float:
    a = cfg.setup_assumptions
    return a.camera_to_presenter_m + a.presenter_to_screen_m if tv_distance_m is None else float(tv_distance_m)


def tv_blur_px(gap_m: Number, cfg: Config, camera_to_presenter_m: Optional[float] = None) -> Number:
    """Optical blur of the panel in TV pixels: b_TV = f·g / (N·(d_s − f)·p_TV).

    `camera_to_presenter_m` (d_s, focus distance) defaults to `setup_assumptions.camera_to_presenter_m`.
    """
    scalar = np.isscalar(gap_m)
    f, N = _f_N(cfg)
    d_s = _default_focus(cfg, camera_to_presenter_m)
    g = np.asarray(gap_m, np.float64)
    b = f * g / (N * (d_s - f) * tv_pitch_m(cfg))
    return _out(b, scalar)


def gap_for_tv_blur(blur_px: Number, cfg: Config, camera_to_presenter_m: Optional[float] = None) -> Number:
    """Presenter -> screen gap giving `blur_px` TV pixels at a fixed camera -> presenter distance (inverse of
    `tv_blur_px`). Used for the minimum gaps of the calculator."""
    scalar = np.isscalar(blur_px)
    f, N = _f_N(cfg)
    d_s = _default_focus(cfg, camera_to_presenter_m)
    g = np.asarray(blur_px, np.float64) * N * (d_s - f) * tv_pitch_m(cfg) / f
    return _out(g, scalar)


def gap_for_tv_blur_fixed_tv(blur_px: Number, cfg: Config, camera_to_tv_m: float) -> Number:
    """Presenter -> screen gap giving `blur_px` when camera and TV are fixed (D constant, d_s = D − g): the chair moves.

    b = f·g / (N·(D − g − f)·p)  =>  g = b·N·p·(D − f) / (f + b·N·p).
    """
    scalar = np.isscalar(blur_px)
    f, N = _f_N(cfg)
    bNp = np.asarray(blur_px, np.float64) * N * tv_pitch_m(cfg)
    g = bNp * (float(camera_to_tv_m) - f) / (f + bNp)
    return _out(g, scalar)


def coc_camera_px(distance_m: Number, focus_m: float, cfg: Config, camera: Optional[CameraModel] = None) -> Number:
    """Circle-of-confusion diameter, in camera pixels, of a point at camera depth `distance_m` (z in the camera frame).

    c = f²·|Z − S| / (N·Z·(S − f)) on the equivalent sensor (metres), × fx / f to get pixels.
    `camera` provides fx (estimated camera by default). Z = inf gives f² / (N·(S − f)).
    """
    scalar = np.isscalar(distance_m)
    f, N = _f_N(cfg)
    S = float(focus_m)
    Z = np.asarray(distance_m, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        c_m = f * f * np.abs(Z - S) / (N * Z * (S - f))
        c_m = np.where(np.isinf(Z), f * f / (N * (S - f)), c_m)
    px = c_m * _fx(cfg, camera) / f
    return _out(np.asarray(px, np.float64), scalar)


def extension_blur_camera_px(Z: Number, cfg: Config, camera: Optional[CameraModel] = None,
                             focus_m: Optional[float] = None) -> Number:
    """Full blur b(Z), in camera pixels, to apply on the extension plate (camera view) at camera depth Z."""
    return coc_camera_px(Z, _default_focus(cfg, focus_m), cfg, camera)


def render_blur_tv_px(Z: Number, cfg: Config, camera: Optional[CameraModel] = None,
                      tv_distance_m: Optional[float] = None, focus_m: Optional[float] = None) -> Number:
    """Blur to ADD in the TV image for a virtual object at camera depth Z, in TV pixels.

    b_render = √(b(Z)² − b_TV²) in camera pixels (0 if negative), where b_TV = b(D) is the optical blur the camera
    already applies to the panel; conversion to TV pixels: × (D / fx) / p_TV (TV pixels per camera pixel at the TV
    plane). Defaults: D = d_s + g and S = d_s from `setup_assumptions`, estimated camera.
    """
    scalar = np.isscalar(Z)
    D = _default_tv_distance(cfg, tv_distance_m)
    S = _default_focus(cfg, focus_m)
    b = np.asarray(coc_camera_px(Z, S, cfg, camera), np.float64)
    b_tv = float(coc_camera_px(D, S, cfg, camera))
    b_cam = np.sqrt(np.clip(b * b - b_tv * b_tv, 0.0, None))
    tv_px_per_cam_px = (D / _fx(cfg, camera)) / tv_pitch_m(cfg)
    return _out(b_cam * tv_px_per_cam_px, scalar)


def render_blur_function(cfg: Config, camera: Optional[CameraModel] = None, tv_distance_m: Optional[float] = None,
                         focus_m: Optional[float] = None) -> Callable[[np.ndarray], np.ndarray]:
    """Depth (m) -> blur to add (TV pixels), e.g. for `studio.render.post.apply_depth_blur` on the TV view."""
    return lambda Z: np.asarray(render_blur_tv_px(np.asarray(Z, np.float64), cfg, camera, tv_distance_m, focus_m))


def extension_blur_function(cfg: Config, camera: Optional[CameraModel] = None,
                            focus_m: Optional[float] = None) -> Callable[[np.ndarray], np.ndarray]:
    """Depth (m) -> full blur b(Z) (camera pixels), for the extension plate."""
    return lambda Z: np.asarray(extension_blur_camera_px(np.asarray(Z, np.float64), cfg, camera, focus_m))


# ---------------------------------------------------------------------------
# Calibrated blur model (one sigma convention end to end)
# ---------------------------------------------------------------------------

def panel_depth_at_seam(pose: Any, cfg: Config) -> float:
    """Camera z (metres) of the middle of the top edge of the active area: the panel depth at the seam."""
    h = cfg.hardware.tv.active_area_m[1]
    p = pose.R() @ np.array([0.0, h / 2.0, 0.0]) + pose.t()
    return float(p[2])


@dataclass
class BlurModel:
    """Gaussian blur of the camera, in camera pixels, for an object at camera depth Z:

        σ(Z) = √((k · c(Z))² + σ_pix²)

    with c(Z) the thin-lens circle of confusion (`coc_camera_px`, configured focal length and f-number), focus S,
    k = `sigma_per_coc` (Gaussian sigma per CoC diameter: d/4 for a uniform disc, MEASURED on the panel during the
    calibration, which also absorbs an f-number different from the configured one) and σ_pix the photosite and
    demosaicing blur. The panel (camera z D at the seam) is blurred by the lens with `panel_sigma_px` = σ(D), measured
    when available. The extension plate gets σ(Z); the TV image gets the blur the lens does not add itself,
    √(σ(Z)² − σ_panel²), converted to TV pixels.
    """
    focus_m: float
    tv_distance_m: float
    sigma_per_coc: float
    pixel_sigma_px: float
    panel_sigma_px: Optional[float] = None
    camera: Optional[CameraModel] = None
    cfg: Optional[Config] = None

    def coc_px(self, Z: Number) -> np.ndarray:
        return np.asarray(coc_camera_px(np.asarray(Z, np.float64), self.focus_m, self.cfg, self.camera), np.float64)

    def camera_sigma_px(self, Z: Number) -> np.ndarray:
        """σ(Z), camera pixels (what the camera would record of a real object at depth Z)."""
        c = self.coc_px(Z)
        return np.sqrt((self.sigma_per_coc * c) ** 2 + self.pixel_sigma_px ** 2)

    def panel_sigma(self) -> float:
        if self.panel_sigma_px is not None:
            return float(self.panel_sigma_px)
        return float(self.camera_sigma_px(self.tv_distance_m))

    def tv_px_per_camera_px(self) -> float:
        return float((self.tv_distance_m / _fx(self.cfg, self.camera)) / tv_pitch_m(self.cfg))

    def tv_added_sigma_tv_px(self, Z: Number) -> np.ndarray:
        """Blur to ADD in the TV image (TV pixels): √(σ(Z)² − σ_panel²) × TV pixels per camera pixel."""
        s = self.camera_sigma_px(Z)
        add = np.sqrt(np.clip(s * s - self.panel_sigma() ** 2, 0.0, None))
        return add * self.tv_px_per_camera_px()

    def tv_margin_px(self) -> int:
        """Guard band of the TV view (TV pixels on every side): `render.tv_guard_sigmas` × the largest added blur
        (the backdrop is behind the panel, focus in front of it: the blur grows with depth up to the background)."""
        sigma_max = float(self.tv_added_sigma_tv_px(self.cfg.render.infinite_depth_m))
        return int(np.ceil(self.cfg.render.tv_guard_sigmas * sigma_max))

    def to_dict(self) -> dict[str, Any]:
        return {"focus_m": self.focus_m, "tv_distance_m": self.tv_distance_m, "sigma_per_coc": self.sigma_per_coc,
                "pixel_sigma_px": self.pixel_sigma_px, "panel_sigma_px": self.panel_sigma_px}


def blur_model(cfg: Config, camera: Optional[CameraModel] = None, pose: Any = None,
               optics: Optional[dict[str, Any]] = None) -> BlurModel:
    """Blur model from a calibration's measurements (`Calibration.optics`), else from the configuration.

    Defaults: focus = `setup_assumptions.camera_to_presenter_m`, panel depth = camera z of the seam (pose) or
    camera -> presenter + gap, k = `render.blur_sigma_per_coc`, σ_pix = `render.pixel_sigma_px`.
    """
    o = dict(optics or {})
    if o.get("tv_distance_m") is not None:
        D = float(o["tv_distance_m"])
    elif pose is not None:
        D = panel_depth_at_seam(pose, cfg)
    else:
        D = _default_tv_distance(cfg, None)
    focus = o.get("focus_m")
    k = o.get("sigma_per_coc")
    return BlurModel(focus_m=_default_focus(cfg, focus), tv_distance_m=D,
                     sigma_per_coc=float(cfg.render.blur_sigma_per_coc if k is None else k),
                     pixel_sigma_px=float(o.get("pixel_sigma_px", cfg.render.pixel_sigma_px)),
                     panel_sigma_px=o.get("panel_sigma_px"), camera=camera, cfg=cfg)


def sigma_per_coc_from_panel(panel_sigma_px: float, panel_depth_m: Number, focus_m: float, cfg: Config,
                             camera: Optional[CameraModel] = None) -> Optional[float]:
    """k = √(σ_panel² − σ_pix²) / c(D) from a measured panel blur; None when c(D) is too small to tell."""
    c = float(np.median(np.atleast_1d(coc_camera_px(np.asarray(panel_depth_m, np.float64), focus_m, cfg, camera))))
    if c <= 0.25:
        return None
    opt2 = float(panel_sigma_px) ** 2 - float(cfg.render.pixel_sigma_px) ** 2
    return float(np.sqrt(opt2) / c) if opt2 > 0 else 0.0
