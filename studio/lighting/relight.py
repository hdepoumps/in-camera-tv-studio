"""Relighting (room → backdrop): the backdrop's key light follows the light measured on the presenter
(ARCHITECTURE.md §13).

`solve(room_hdr, transport, scene, cfg, render_tv_preview)` returns the `RelightParams` applied inside Blender
(`blender/vs_blender/relight.py`, through the scene's `KEY_LIGHT` object and world):

1. **Direction**: the dominant direction of the ROOM light (ring light + room, TV black), from `analyze_hdri` on the
   room capture, clamped to the scene's `blender.relight.azimuth_range_deg` / `elevation_range_deg`
   (azimuth = atan2(d_x, d_z): 0 towards the camera, + towards +X; elevation = asin(d_y)). A missing range does not
   constrain that angle. The azimuth is clamped to the nearest bound on the circle.
2. **Colour temperature**: the CCT of the room light (whole sphere), clamped to `color_temperature_range_k` when the
   scene gives it (else kept).
3. **Ambient colour**: the room's diffuse colour (`ambient_rgb_lin`) normalised to unit luminance, when the scene
   allows the world to be changed (`blender.relight.world`, default true); else white.
4. **Intensity** (heuristic, fixed-point iterations): the backdrop shown on the TV lights the presenter from behind.
   Let `E_key` be the room irradiance on a surface facing the measured key direction (what the ring light gives the
   lit side of the face) and `E_tv` the predicted TV irradiance on the back of the presenter (normal −Z,
   `tv_light.tv_contribution` of the TV image of the backdrop). The ratio `ρ = E_tv / E_key` is kept inside
   `RelightSettings.back_to_key_ratio` (default [0.25, 1.0]: a back / rim light between a quarter of the key and the
   key itself, as in three-point lighting; above, the presenter looks back-lit; below, the backdrop looks like it
   does not light them). Outside the band, the backdrop exposure (key and ambient multipliers together, the key
   alone when the world is fixed) is scaled towards the nearest bound, within `intensity_range` (scene
   `blender.relight.intensity_range` or `RelightSettings.intensity_range`, default [0.5, 2.0], so the backdrop keeps
   its authored look and its L* checks). Each iteration renders a low-resolution TV preview with the current
   parameters, predicts the TV light (`predict`) and adjusts the scale (proportional first, then secant on the
   two last evaluations: TV light is affine in the backdrop exposure below clipping, so this contracts and usually
   lands in 1-2 steps). At most `lighting.relight_iterations` previews.
   `residual` = |ln(ρ / clamp(ρ, band))| of the returned (evaluated) parameters: 0 inside the band; it stays > 0
   when the intensity range prevents reaching the band. The best evaluated parameters are returned.

Without a room capture: the scene's authored values (`source="authored"`). Without a transport or a preview
renderer: direction, temperature and ambient colour only (no iteration, residual None).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from studio.contracts import Config, RelightParams
from studio.lighting import tv_light


class RelightSettings(BaseModel):
    """Heuristic constants of the intensity solve (proposed config section: `lighting.relight`)."""
    model_config = ConfigDict(extra="forbid")

    back_to_key_ratio: tuple[float, float] = (0.25, 1.0)   # E_tv(back) / E_room(key side)
    intensity_range: tuple[float, float] = (0.5, 2.0)      # multiplier of the authored key / world light
    tolerance: float = 0.02                                # |ln ρ/target| below this = converged


def relight_settings(cfg: Any = None) -> RelightSettings:
    """`cfg.lighting.relight` when it exists (dict or model), else the `RelightSettings` defaults."""
    lighting = getattr(cfg, "lighting", None) if cfg is not None else None
    raw = lighting.get("relight") if isinstance(lighting, Mapping) else getattr(lighting, "relight", None)
    if raw is None:
        return RelightSettings()
    if isinstance(raw, RelightSettings):
        return raw
    if isinstance(raw, BaseModel):
        raw = raw.model_dump()
    return RelightSettings.model_validate(raw)


def _iterations(cfg: Any) -> int:
    lighting = getattr(cfg, "lighting", None)
    n = getattr(lighting, "relight_iterations", None) if lighting is not None else None
    return int(n) if n is not None else 3


# ---------------------------------------------------------------------------
# Scene values and ranges
# ---------------------------------------------------------------------------

def _unit(v: Any, default: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> list[float]:
    a = np.asarray(v if v is not None else default, dtype=np.float64).reshape(-1)[:3]
    n = float(np.linalg.norm(a))
    if not np.isfinite(n) or n < 1e-12:
        a, n = np.asarray(default, dtype=np.float64), 1.0
    return [float(x) for x in a / n]


def angles_deg(direction: Any) -> tuple[float, float]:
    """(azimuth, elevation) in degrees of a TV-frame direction: azimuth = atan2(d_x, d_z), elevation = asin(d_y)."""
    d = np.asarray(_unit(direction))
    return (math.degrees(math.atan2(float(d[0]), float(d[2]))),
            math.degrees(math.asin(float(np.clip(d[1], -1.0, 1.0)))))


def direction_from_angles(azimuth_deg: float, elevation_deg: float) -> list[float]:
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    return [math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)]


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def clamp_azimuth(az: float, lo: float, hi: float) -> float:
    """Clamp an azimuth to [lo, hi] (degrees, lo ≤ hi); outside, the nearest bound on the circle."""
    az = _wrap180(az)
    if lo <= az <= hi:
        return az
    d_lo = abs(_wrap180(az - lo))
    d_hi = abs(_wrap180(az - hi))
    return float(lo if d_lo <= d_hi else hi)


def relight_section(scene: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    blender = (scene or {}).get("blender") or {}
    return dict(blender.get("relight") or {})


def _range(section: Mapping[str, Any], key: str) -> Optional[tuple[float, float]]:
    r = section.get(key)
    if r is None:
        return None
    lo, hi = float(r[0]), float(r[1])
    return (min(lo, hi), max(lo, hi))


def clamp_direction(direction: Any, scene: Optional[Mapping[str, Any]]) -> list[float]:
    """Clamp a key-light direction to the scene's azimuth / elevation ranges (a missing range is free)."""
    section = relight_section(scene)
    az, el = angles_deg(direction)
    az_r, el_r = _range(section, "azimuth_range_deg"), _range(section, "elevation_range_deg")
    changed = False
    if az_r is not None:
        new = clamp_azimuth(az, *az_r)
        changed |= abs(_wrap180(new - az)) > 1e-9
        az = new
    if el_r is not None:
        new = float(np.clip(el, *el_r))
        changed |= abs(new - el) > 1e-9
        el = new
    return direction_from_angles(az, el) if changed else _unit(direction)


def clamp_temperature(cct_k: float, scene: Optional[Mapping[str, Any]]) -> float:
    r = _range(relight_section(scene), "color_temperature_range_k")
    return float(np.clip(cct_k, *r)) if r is not None else float(cct_k)


def intensity_range(scene: Optional[Mapping[str, Any]], settings: RelightSettings) -> tuple[float, float]:
    r = _range(relight_section(scene), "intensity_range")
    lo, hi = r if r is not None else (float(settings.intensity_range[0]), float(settings.intensity_range[1]))
    return (max(lo, 1e-6), max(hi, lo, 1e-6))


def authored_params(scene: Optional[Mapping[str, Any]]) -> RelightParams:
    """The scene's own lighting: key_light direction and temperature, unit multipliers."""
    key = (scene or {}).get("key_light") or {}
    return RelightParams(key_direction_tv=_unit(key.get("direction")),
                         key_color_temperature_k=float(key.get("color_temperature_k", 6500.0)),
                         key_intensity=1.0, ambient_rgb_lin=[1.0, 1.0, 1.0], ambient_intensity=1.0,
                         iterations=0, residual=None, source="authored")


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------

def _arrays(transport: Any) -> Optional[Mapping[str, Any]]:
    if transport is None:
        return None
    if isinstance(transport, Mapping):
        return transport if "zones" in transport else None
    if isinstance(transport, (tuple, list)) and len(transport) == 2 and isinstance(transport[1], Mapping):
        return transport[1]
    arrays = getattr(transport, "arrays", None)
    if isinstance(arrays, Mapping):
        return arrays
    raise TypeError("transport must be the arrays of tv_light.build_transport / load_transport (or the "
                    f"(TVLightTransport, arrays) pair), not {type(transport).__name__}")


def _normalised_rgb(rgb: Any) -> list[float]:
    a = np.clip(np.nan_to_num(np.asarray(rgb, dtype=np.float64).reshape(3)), 0.0, None)
    y = float(a @ tv_light.Y_WEIGHTS)
    if y <= 1e-12:
        return [1.0, 1.0, 1.0]
    return [float(x) for x in a / y]


def solve_with_details(room_hdr: Optional[np.ndarray], transport: Any, scene: Mapping[str, Any], cfg: Config,
                       render_tv_preview: Optional[Callable[[RelightParams], np.ndarray]] = None
                       ) -> tuple[RelightParams, dict[str, Any]]:
    """`solve` plus a diagnostic dict (measured angles, E_key, per-iteration ratio, scale and residual)."""
    if room_hdr is None:
        return authored_params(scene), {"source": "authored"}
    settings = relight_settings(cfg)
    room = tv_light.as_hdr(room_hdr)
    analysis = tv_light.analyze(room, cfg)
    measured = _unit(analysis.dominant_direction_tv)
    direction = clamp_direction(measured, scene)
    section = relight_section(scene)
    world = bool(section.get("world", True))
    params = RelightParams(
        key_direction_tv=direction,
        key_color_temperature_k=clamp_temperature(analysis.cct_k, scene),
        key_intensity=1.0,
        ambient_rgb_lin=_normalised_rgb(analysis.ambient_rgb_lin) if world else [1.0, 1.0, 1.0],
        ambient_intensity=1.0, iterations=0, residual=None, source="measured")
    m_az, m_el = angles_deg(measured)
    details: dict[str, Any] = {
        "source": "measured", "measured_direction_tv": measured, "measured_azimuth_deg": m_az,
        "measured_elevation_deg": m_el, "room_cct_k": float(analysis.cct_k),
        "clamped_direction": direction != measured, "history": [],
    }
    arrays = _arrays(transport)
    if arrays is None or render_tv_preview is None:
        details["note"] = "no transport or preview renderer: intensity not solved"
        return params, details
    e_key = tv_light.irradiance(room, measured, cfg)
    details["e_key"] = e_key
    if e_key <= 1e-12:
        details["note"] = "no measurable key light: intensity not solved"
        return params, details

    lo, hi = (float(v) for v in settings.back_to_key_ratio)
    s_lo, s_hi = intensity_range(scene, settings)
    back = tv_light.PRESENTER_NORMALS["back"]

    def with_scale(s: float) -> RelightParams:
        return params.model_copy(update={"key_intensity": float(s),
                                         "ambient_intensity": float(s) if world else 1.0})

    scale = float(np.clip(1.0, s_lo, s_hi))
    evaluated: list[tuple[float, float, float, float]] = []   # (scale, E_tv, ratio, residual)
    best: Optional[tuple[float, RelightParams]] = None
    for i in range(max(0, _iterations(cfg))):
        p = with_scale(scale)
        tv_image = render_tv_preview(p)
        e_tv = tv_light.irradiance(tv_light.tv_contribution(arrays, tv_image, cfg), back, cfg)
        ratio = e_tv / e_key
        target = float(np.clip(ratio, lo, hi))
        residual = abs(math.log(max(ratio, 1e-12) / target))
        evaluated.append((scale, e_tv, ratio, residual))
        details["history"].append({"scale": scale, "e_tv_back": e_tv, "ratio": ratio, "residual": residual})
        p = p.model_copy(update={"iterations": i + 1, "residual": residual})
        if best is None or residual < best[0] - 1e-12:
            best = (residual, p)
        if residual <= settings.tolerance:
            break
        e_target = target * e_key
        new = None
        if len(evaluated) >= 2:
            (s1, e1, _, _), (s2, e2, _, _) = evaluated[-2], evaluated[-1]
            if abs(s2 - s1) > 1e-9 and (e2 - e1) / (s2 - s1) > 0:
                new = s2 + (e_target - e2) * (s2 - s1) / (e2 - e1)
        if new is None:
            new = scale * e_target / e_tv if e_tv > 1e-12 else s_hi
        new = float(np.clip(new, s_lo, s_hi))
        if abs(new - scale) <= 1e-6 * max(1.0, abs(scale)):
            details["note"] = "intensity range reached"
            break
        scale = new
    if best is None:
        return params, details
    result = best[1].model_copy(update={"iterations": len(evaluated)})
    details["ratio_band"] = [lo, hi]
    details["intensity_range"] = [s_lo, s_hi]
    return result, details


def solve(room_hdr: Optional[np.ndarray], transport: Any, scene: Mapping[str, Any], cfg: Config,
          render_tv_preview: Optional[Callable[[RelightParams], np.ndarray]] = None) -> RelightParams:
    """Backdrop lighting from the room capture (see the module docstring).

    `transport`: the transport arrays of `tv_light.build_transport` / `load_transport` (or the (model, arrays)
    pair), or None. `render_tv_preview(params) -> TV image` (encoded sRGB, any resolution) renders the backdrop with
    those parameters (low resolution is enough: only zone means are used)."""
    return solve_with_details(room_hdr, transport, scene, cfg, render_tv_preview)[0]


__all__ = ["RelightSettings", "relight_settings", "solve", "solve_with_details", "authored_params",
           "clamp_direction", "clamp_azimuth", "clamp_temperature", "angles_deg", "direction_from_angles"]
