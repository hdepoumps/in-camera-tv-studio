"""Room lighting: HDR merge of the 360 probe brackets, HDRI analysis, ring light advice.

Settings: the `lighting:` section of `config/studio.yaml` (`contracts.LightingConfig`) holds the TV light transport
keys (tv_zones...). `lighting_settings(cfg)` keeps only the keys of `cfg.lighting` that `LightingSettings` knows,
otherwise the defaults of `LightingSettings` below: this is the ONLY place where these values are written.

This file imports neither `colour` nor the heavy submodules: the laptop relay imports
`studio.lighting.insta360` without loading colour-science.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class LightingSettings(BaseModel):
    """Lighting module settings (mirror of the `lighting:` section proposed for config/studio.yaml)."""
    model_config = ConfigDict(extra="forbid")

    # --- HDRI analysis (equirectangular) ---
    analysis_width_px: int = 1024           # the HDRI is downscaled to this width before analysis (0 = keep)
    # True (standard export, "seen from inside"): u increasing towards -X, the right of the image centre when it
    # faces the camera. Checked on every TV light transport (the left zones of the TV must light from -X).
    mirror: bool = True
    azimuth_offset_deg: float = 0.0         # added to the longitude (front lens not exactly facing the camera)
    source_percentile: float = 99.5         # source candidates: luminance above this percentile...
    source_median_factor: float = 4.0       # ... and above this multiple of the median luminance
    max_sources: int = 6
    min_source_energy_fraction: float = 0.005   # components below this share of the total energy are ignored
    # --- Ring light advice ---
    angle_step_deg: float = 5.0             # rounding of the announced angle
    on_axis_tolerance_deg: float = 5.0      # below this angle: "in line with the camera"
    level_elevation_deg: float = 10.0       # |elevation| below this: "at the height of your face"
    high_elevation_deg: float = 35.0        # above this: "well above your head"
    max_temperature_difference_k: float = 300.0  # room / backdrop difference above which white balance is advised
    default_angle_deg: float = 45.0         # advised angle when the backdrop gives no light direction
    # --- Insta360 brackets ---
    burst_gap_s: float = 5.0                # two photos further apart than this belong to two bursts
    min_brackets: int = 3                   # a usable burst has at least this many distinct exposures
    bracket_extensions: list[str] = [".jpg", ".jpeg", ".dng"]


def lighting_settings(cfg: Any = None) -> LightingSettings:
    """Lighting settings from `cfg.lighting` (dict or model) when present, else the `LightingSettings` defaults.

    Only the keys `LightingSettings` knows are read: the other keys of the section (TV light transport, relight,
    validation thresholds) belong to `contracts.LightingConfig` and `studio.lighting.tv_light`."""
    raw = getattr(cfg, "lighting", None) if cfg is not None else None
    if raw is None:
        return LightingSettings()
    if isinstance(raw, LightingSettings):
        return raw
    if isinstance(raw, BaseModel):
        raw = raw.model_dump()
    if not isinstance(raw, dict):
        return LightingSettings()
    return LightingSettings.model_validate({k: v for k, v in raw.items() if k in LightingSettings.model_fields})


_LAZY = {
    "merge_brackets": "hdr", "write_hdr": "hdr", "exr_available": "hdr",
    "analyze_hdri": "analysis", "equirect_directions": "analysis", "cct_duv": "analysis",
    "ring_light_advice": "advice", "ring_light_instructions": "advice", "ring_light_placement": "advice",
    "Insta360Probe": "insta360", "read_bracket_folder": "insta360", "list_bursts": "insta360",
}


def __getattr__(name: str):  # lazy re-exports (avoid loading cv2 / colour for nothing)
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(f"studio.lighting.{_LAZY[name]}"), name)
    raise AttributeError(name)


__all__ = ["LightingSettings", "lighting_settings", *_LAZY]
