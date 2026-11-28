"""TV light transport: the TV as a light source on the presenter (ARCHITECTURE.md §13).

The 75" Mini LED panel (up to 1700 nits) a few tens of centimetres behind the presenter is a major light source
whose colour and direction change with every backdrop. Its effect at the head position is measured once with the
360 probe:

- captures (one HDR each) while the TV shows: `black` (room alone: ring light + room, TV black), one white zone per
  cell of the `lighting.tv_zones` grid (encoded level `lighting.tv_zone_level`, black elsewhere) and `full_white`
  (the whole panel at the same level: additivity check);
- transport `T_k = HDR_k − HDR_black` (linear, clipped ≥ 0), room `= HDR_black`;
- prediction for any TV image I: `HDR_pred = room + g(APL) · Σ_k c_k · T_k` per channel, with
  `c_k = mean_lin(I in zone k) / dec(level)`. The divisor is the LINEAR value of the zone level
  (dec(0.75) ≈ 0.52): the zones were shown at an encoded level and the panel emits light proportional to the
  decoded signal. `g` is 1 unless brightness limiting was detected (below).

Brightness limiting: Mini LED panels may dim a full-white screen (automatic brightness limiting, power limit),
which breaks additivity: the light of the full-white capture is then below the sum of the zone responses.
`additivity_report` measures the ratio (full − black) / Σ_k (HDR_k − black) per channel, integrated over the
sphere (solid-angle weighted); below `ADDITIVITY_MIN_RATIO` it warns, and the transport stores the limit
`abl_max_apl` = ratio that `predict_hdr` applies as a constant-power limiter: g(APL) = min(1, abl_max_apl / APL),
APL = mean linear luminance of the image relative to the zone level (1 = full white at the zone level). It goes
through both measurements (a single zone, APL = 1/K, is not dimmed; full white gets the measured ratio) and
extrapolates to backdrops brighter than the zone level; it is an assumed law, not measured beyond those points.

Equirectangular convention: `studio.lighting.analysis` (TV frame, image centre towards the camera +Z, the TV on
the left/right wrap seam). Irradiance directions (`presenter_irradiance`), TV frame, the presenter faces the
camera: front = +Z, back = −Z (the TV), top = +Y, left = −X and right = +X AS SEEN FROM THE CAMERA (the presenter's
own right and left respectively).

Stored in `<session.lighting_folder>/<YYYYMMDD-HHMMSS>/`: `transport.json` (`TVLightTransport`), `transport.npz`
(room, zones, full_white, zone grid and level, brightness-limiting curve), `room.hdr` and one `capture_<name>.hdr`
per capture, all downscaled to the analysis width.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import cv2
import numpy as np

from studio.config import project_path
from studio.contracts import Config, LightingAnalysis, TVLightTransport
from studio.image_io import srgb_to_linear, to_float
from studio.lighting import LightingSettings

BLACK = "black"
FULL_WHITE = "full_white"
ZONE_PREFIX = "zone"
TRANSPORT_JSON = "transport.json"
TRANSPORT_NPZ = "transport.npz"
ROOM_HDR = "room.hdr"

# Display ids of the lighting images: outside the pattern codes (0-249) and the backdrop (-1).
DISPLAY_ID_BASE = 1000
# Additivity: (full white − black) / Σ zones below this ratio = brightness limiting (proposed config key:
# lighting.additivity_min_ratio). Above 1 / ratio the panel is not additive the other way (blooming, black lift).
ADDITIVITY_MIN_RATIO = 0.9

Y_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)   # Rec.709 luminance (sRGB primaries)

TEXT_BRIGHTNESS_LIMITING = ("The TV dims a full-white screen (brightness limiting: {pct} % of the sum of the zones): "
                            "turn off the automatic brightness limiter / energy saving of the TV if possible, then "
                            "measure the TV light again. The prediction is corrected approximately meanwhile.")
TEXT_EXPORT_MIRRORED = ("The 360 camera images are mirrored compared with the setting lighting.mirror ({value}): the "
                        "light of the left of the TV arrives from the right. Set lighting.mirror to {other} in "
                        "config/local.yaml, restart the server and measure the TV light again.")
TEXT_STORED_MIRROR = ("The stored TV light measurement was made with lighting.mirror = {stored} (now {value}): measure "
                      "the TV light again.")
HANDEDNESS_MIN_SHARE = 0.05   # |x_right − x_left| below this share of the light vectors: inconclusive (no check)
TEXT_NOT_ADDITIVE = ("The TV light is not additive (full white gives {pct} % of the sum of the zones): turn off "
                     "local dimming effects and dynamic contrast, then measure the TV light again.")

PRESENTER_NORMALS: dict[str, tuple[float, float, float]] = {
    "front": (0.0, 0.0, 1.0),    # towards the camera
    "back": (0.0, 0.0, -1.0),    # towards the TV
    "top": (0.0, 1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),    # left of the frame as seen from the camera (the presenter's right)
    "right": (1.0, 0.0, 0.0),    # right of the frame as seen from the camera (the presenter's left)
}


# ---------------------------------------------------------------------------
# Settings (robust to the `lighting:` section of the configuration)
# ---------------------------------------------------------------------------

def analysis_settings(cfg: Any = None) -> LightingSettings:
    """`LightingSettings` of `studio.lighting` built from the keys of `cfg.lighting` it knows.

    `studio.lighting.lighting_settings` validates the whole `cfg.lighting` section and rejects the TV-light keys
    (tv_zones...) of `LightingConfig`; only the analysis keys are kept here."""
    raw = getattr(cfg, "lighting", None) if cfg is not None else None
    if raw is None:
        return LightingSettings()
    if isinstance(raw, LightingSettings):
        return raw
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    if not isinstance(raw, Mapping):
        return LightingSettings()
    return LightingSettings.model_validate({k: v for k, v in raw.items() if k in LightingSettings.model_fields})


def analysis_cfg(cfg: Any = None) -> Any:
    """Object accepted by `studio.lighting.analysis` / `insta360` (only `lighting` is read there)."""
    return SimpleNamespace(lighting=analysis_settings(cfg))


def analyze(hdr: np.ndarray, cfg: Any = None) -> LightingAnalysis:
    """`studio.lighting.analysis.analyze_hdri` with the analysis settings of `cfg`."""
    from studio.lighting.analysis import analyze_hdri
    return analyze_hdri(hdr, analysis_cfg(cfg))


def _lighting(cfg: Any) -> Any:
    from studio.contracts import LightingConfig
    raw = getattr(cfg, "lighting", None) if cfg is not None else None
    if isinstance(raw, LightingConfig):
        return raw
    if isinstance(raw, Mapping):
        return LightingConfig.model_validate({k: v for k, v in raw.items() if k in LightingConfig.model_fields})
    return LightingConfig()


# ---------------------------------------------------------------------------
# Zones and capture images
# ---------------------------------------------------------------------------

class TransportError(RuntimeError):
    """The captures cannot give a transport. `text` / `params`: English presenter message."""

    def __init__(self, text: str, **params: Any):
        self.text = text
        self.params = params
        super().__init__(text.format(**params) if params else text)


def zone_grid(cfg: Any) -> tuple[int, int]:
    cols, rows = (int(v) for v in _lighting(cfg).tv_zones)
    if cols < 1 or rows < 1:
        raise ValueError(f"Invalid lighting.tv_zones: {(cols, rows)}")
    return cols, rows


def zone_rects(width: int, height: int, grid: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Zone rectangles (u0, v0, u1, v1), half-open numpy slices [v0:v1, u0:u1], row-major from the top-left zone."""
    cols, rows = int(grid[0]), int(grid[1])
    us = np.rint(np.linspace(0, width, cols + 1)).astype(int)
    vs = np.rint(np.linspace(0, height, rows + 1)).astype(int)
    return [(int(us[c]), int(vs[r]), int(us[c + 1]), int(vs[r + 1])) for r in range(rows) for c in range(cols)]


def zone_name(row: int, col: int) -> str:
    return f"{ZONE_PREFIX}_r{row}_c{col}"


def zone_names(cfg: Any) -> list[str]:
    cols, rows = zone_grid(cfg)
    return [zone_name(r, c) for r in range(rows) for c in range(cols)]


def level_u8(cfg_or_level: Any) -> int:
    """Encoded 8-bit value shown in the white zones."""
    if isinstance(cfg_or_level, (int, float)):
        level = float(cfg_or_level)
    else:
        level = float(_lighting(cfg_or_level).tv_zone_level)
    if not 0.0 < level <= 1.0:
        raise ValueError(f"Invalid lighting.tv_zone_level: {level}")
    return int(np.clip(round(level * 255), 1, 255))


def level_linear(level_encoded_u8: int) -> float:
    """Linear light of the zone level (sRGB decode): the divisor of the zone coefficients."""
    return float(srgb_to_linear(np.array([level_encoded_u8 / 255.0], np.float32))[0])


def transport_capture_images(cfg: Config) -> list[tuple[str, np.ndarray]]:
    """[(name, RGB uint8 TV image)]: black, one white zone per grid cell (row-major), full white (same level)."""
    W, H = (int(v) for v in cfg.hardware.tv.resolution_px)
    value = level_u8(cfg)
    out = [(BLACK, np.zeros((H, W, 3), np.uint8))]
    cols, rows = zone_grid(cfg)
    for k, (u0, v0, u1, v1) in enumerate(zone_rects(W, H, (cols, rows))):
        img = np.zeros((H, W, 3), np.uint8)
        img[v0:v1, u0:u1] = value
        out.append((zone_name(k // cols, k % cols), img))
    out.append((FULL_WHITE, np.full((H, W, 3), value, np.uint8)))
    return out


def display_id(index: int) -> int:
    """Display id of the index-th lighting image (`Display.show`)."""
    return DISPLAY_ID_BASE + int(index)


def _decode_tv(tv_image: np.ndarray) -> np.ndarray:
    img = np.asarray(tv_image)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = img[..., :3]
    if img.dtype == np.uint8:
        return _U8_TO_LINEAR[img]
    if img.dtype == np.uint16:
        img = to_float(img)
    return srgb_to_linear(np.clip(img.astype(np.float32), 0.0, 1.0)).astype(np.float32)


_U8_TO_LINEAR = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0).astype(np.float32)


def zone_coefficients(tv_image: np.ndarray, grid: tuple[int, int], level_lin: float) -> np.ndarray:
    """(K, 3) per-channel coefficients c_k = mean linear light of zone k / linear zone level (any image size)."""
    lin = _decode_tv(tv_image)
    H, W = lin.shape[:2]
    rects = zone_rects(W, H, grid)
    # float64 accumulation: a float32 mean along the strided axis drifts by ~0.5 % on 4K zones
    means = [lin[v0:v1, u0:u1].reshape(-1, 3).mean(axis=0, dtype=np.float64) for (u0, v0, u1, v1) in rects]
    return np.array(means, dtype=np.float64) / float(level_lin)


def average_picture_level(tv_image: np.ndarray, level_lin: float) -> float:
    """Mean linear luminance of the image relative to the zone level (1 = full white at the zone level)."""
    lin = _decode_tv(tv_image)
    return float(lin.reshape(-1, 3).mean(axis=0, dtype=np.float64) @ Y_WEIGHTS / float(level_lin))


# ---------------------------------------------------------------------------
# Equirectangular helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _directions(height: int, width: int, mirror: bool, offset: float) -> tuple[np.ndarray, np.ndarray]:
    from studio.lighting.analysis import equirect_directions
    d, w = equirect_directions(height, width, mirror, offset)
    d.setflags(write=False)
    w.setflags(write=False)
    return d, w


def directions(hdr_shape: tuple[int, ...], cfg: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel unit directions (H, W, 3) in the TV frame and solid angles (H, W) of an equirect (analysis.py)."""
    s = analysis_settings(cfg)
    return _directions(int(hdr_shape[0]), int(hdr_shape[1]), bool(s.mirror), float(s.azimuth_offset_deg))


def as_hdr(hdr: np.ndarray) -> np.ndarray:
    """(H, W, 3) float32 linear, finite, ≥ 0."""
    img = np.asarray(hdr)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"Expected an (H, W, 3) HDRI, got shape {img.shape}")
    img = img[..., :3]
    if img.dtype in (np.uint8, np.uint16):
        img = srgb_to_linear(to_float(img))
    return np.clip(np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)


def resize_hdr(hdr: np.ndarray, width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
    """Area-downscale (or resize) an equirect to `width` (2:1 kept when `height` is None)."""
    img = np.asarray(hdr, dtype=np.float32)
    H, W = img.shape[:2]
    if width is None or (int(width) == W and (height is None or int(height) == H)):
        return img
    w = int(width)
    h = int(height) if height is not None else max(2, int(round(H * w / W)))
    interp = cv2.INTER_AREA if w < W else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def working_width(cfg: Any, width: int) -> int:
    """Width at which the transport is stored: `analysis_width_px` (0 = keep), never upscaled."""
    target = int(analysis_settings(cfg).analysis_width_px)
    return width if target <= 0 or target >= width else target


def irradiance_rgb(hdr: np.ndarray, normal: Any, cfg: Any = None) -> np.ndarray:
    """Cosine-weighted irradiance (3,) on a surface of unit `normal` (TV frame): Σ L · max(0, d·n) · dΩ."""
    img = as_hdr(hdr).astype(np.float64)
    d, w = directions(img.shape, cfg)
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    weight = np.clip(d @ n, 0.0, None) * w
    return (img * weight[..., None]).sum(axis=(0, 1))


def irradiance(hdr: np.ndarray, normal: Any, cfg: Any = None) -> float:
    """Luminance (Rec.709 Y) of `irradiance_rgb`."""
    return float(irradiance_rgb(hdr, normal, cfg) @ Y_WEIGHTS)


def presenter_irradiance(hdr: np.ndarray, cfg: Any = None) -> dict[str, float]:
    """Irradiance (luminance, relative units) on the presenter: {front, back, top, left, right}.

    TV frame, the presenter faces the camera (+Z): front = +Z, back = −Z (the TV side), top = +Y, left = −X and
    right = +X as seen from the camera (the left of the frame is the presenter's right)."""
    img = as_hdr(hdr).astype(np.float64)
    d, w = directions(img.shape, cfg)
    Y = (img @ Y_WEIGHTS) * w
    return {name: float((Y * np.clip(d @ np.asarray(n), 0.0, None)).sum()) for name, n in PRESENTER_NORMALS.items()}


def light_vector(hdr: np.ndarray, cfg: Any = None) -> np.ndarray:
    """Net light vector (3,), TV frame, pointing TO the light: Σ Y · d · dΩ (first moment of the radiance)."""
    img = as_hdr(hdr).astype(np.float64)
    d, w = directions(img.shape, cfg)
    Y = (img @ Y_WEIGHTS) * w
    return (Y[..., None] * d).sum(axis=(0, 1))


def sphere_energy_rgb(hdr: np.ndarray, cfg: Any = None) -> np.ndarray:
    """Σ L · dΩ per channel (3,) over the whole sphere."""
    img = as_hdr(hdr).astype(np.float64)
    _, w = directions(img.shape, cfg)
    return (img * w[..., None]).sum(axis=(0, 1))


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def _ratio_report(full_minus_black: np.ndarray, zone_sum: np.ndarray, cfg: Any) -> dict[str, Any]:
    num = _signed_energy(full_minus_black, cfg)   # unclipped differences: no positive noise bias
    den = _signed_energy(zone_sum, cfg)
    ratio = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)
    ratio_y = float((num @ Y_WEIGHTS) / max(float(den @ Y_WEIGHTS), 1e-12)) if float(den @ Y_WEIGHTS) > 1e-12 \
        else float("nan")
    lo = ADDITIVITY_MIN_RATIO
    limiting = bool(np.isfinite(ratio_y) and ratio_y < lo)
    super_additive = bool(np.isfinite(ratio_y) and ratio_y > 1.0 / lo)
    warning, params = None, {}
    if limiting:
        warning, params = TEXT_BRIGHTNESS_LIMITING, {"pct": f"{100 * ratio_y:.0f}"}
    elif super_additive:
        warning, params = TEXT_NOT_ADDITIVE, {"pct": f"{100 * ratio_y:.0f}"}
    return {
        "available": True,
        "ratio_rgb": [float(x) for x in ratio],
        "ratio_y": ratio_y,
        "min_ratio": lo,
        "ok": bool(np.isfinite(ratio_y) and not limiting and not super_additive),
        "brightness_limiting": limiting,
        "warning": warning,
        "warning_params": params,
    }


def _signed_energy(img: np.ndarray, cfg: Any) -> np.ndarray:
    x = np.nan_to_num(np.asarray(img, dtype=np.float64))
    _, w = directions(x.shape, cfg)
    return (x * w[..., None]).sum(axis=(0, 1))


def additivity_report(data: Mapping[str, Any], cfg: Any = None) -> dict[str, Any]:
    """Sum of the zone responses vs the full-white capture (same level).

    `data`: either the HDRs by capture name (black, zone_*, full_white) or the transport arrays (room, zones,
    full_white). Ratio = (full − black) / Σ_k (HDR_k − black), per channel and in luminance, integrated over the
    sphere with solid-angle weights. `brightness_limiting` when the luminance ratio is below
    `ADDITIVITY_MIN_RATIO`; `warning` is the English presenter text (translated with `warning_params`)."""
    if "zones" in data and "room" in data:
        room = as_hdr(data["room"])
        zones = np.asarray(data["zones"], dtype=np.float32)
        full = data.get("full_white")
        if full is None or (isinstance(full, np.ndarray) and full.size == 0):
            return {"available": False, "ok": None, "brightness_limiting": False, "warning": None,
                    "warning_params": {}}
        zone_sum = zones.astype(np.float64).sum(axis=0)
        return _ratio_report(as_hdr(full).astype(np.float64) - room, zone_sum, cfg)
    if BLACK not in data:
        raise ValueError("additivity_report needs the black capture")
    black = as_hdr(data[BLACK]).astype(np.float64)
    names = [k for k in data if str(k).startswith(ZONE_PREFIX + "_")]
    if FULL_WHITE not in data or not names:
        return {"available": False, "ok": None, "brightness_limiting": False, "warning": None, "warning_params": {}}
    shape = black.shape
    zone_sum = np.zeros(shape, np.float64)
    for k in names:
        zone_sum += _match(as_hdr(data[k]), shape).astype(np.float64) - black
    full = _match(as_hdr(data[FULL_WHITE]), shape).astype(np.float64) - black
    return _ratio_report(full, zone_sum, cfg)


def _match(img: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if img.shape[:2] == tuple(shape[:2]):
        return img
    return resize_hdr(img, shape[1], shape[0])


def check_handedness(zones: np.ndarray, names: list[str], cfg: Any = None) -> dict[str, Any]:
    """Equirect handedness of the captures against `lighting.mirror`: the light vector of the zones of the left
    column of the TV (u small, X < 0) must point to smaller X than the one of the right column. Returns
    {"ok": True / False / None (inconclusive: one column, or too small a difference), "x_left", "x_right"}."""
    cols: dict[int, list[np.ndarray]] = {}
    for name, t in zip(names, zones):
        try:
            col = int(str(name).rsplit("_c", 1)[1])
        except (IndexError, ValueError):
            continue
        cols.setdefault(col, []).append(light_vector(t, cfg))
    if len(cols) < 2:
        return {"ok": None, "x_left": None, "x_right": None}
    left = np.sum(cols[min(cols)], axis=0)
    right = np.sum(cols[max(cols)], axis=0)
    scale = 0.5 * (float(np.linalg.norm(left)) + float(np.linalg.norm(right)))
    diff = float(right[0] - left[0])
    ok: Optional[bool] = None
    if scale > 1e-12 and abs(diff) >= HANDEDNESS_MIN_SHARE * scale:
        ok = diff > 0
    return {"ok": ok, "x_left": float(left[0]), "x_right": float(right[0]), "share": diff / max(scale, 1e-12)}


def build_transport(hdr_by_name: Mapping[str, np.ndarray], cfg: Config, *, save: bool = True,
                    folder: Optional[str | Path] = None, stamp: Optional[str] = None,
                    extra_arrays: Optional[Mapping[str, Any]] = None) -> tuple[TVLightTransport, dict[str, Any]]:
    """Transport from the captures {black, zone_r*_c*, full_white (optional)} (linear equirect HDRs).

    Every HDR is resized to the black capture's working size (`analysis_width_px`). Returns the model and the
    arrays {room (H, W, 3), zones (K, H, W, 3), full_white (H, W, 3) or empty, grid (2,), level_u8, level_lin,
    abl_max_apl (0 = no brightness limiting), additivity (dict)} plus `extra_arrays`. With `save`, writes them in
    `<session.lighting_folder>/<stamp>/` (or `folder`)."""
    if BLACK not in hdr_by_name:
        raise ValueError("The black capture (room alone) is missing")
    names = zone_names(cfg)
    missing = [n for n in names if n not in hdr_by_name]
    if missing:
        raise ValueError(f"Missing zone captures: {missing}")
    black_full = as_hdr(hdr_by_name[BLACK])
    width = working_width(cfg, black_full.shape[1])
    room = resize_hdr(black_full, width)
    shape = room.shape
    raw = {n: _match(resize_hdr(as_hdr(hdr_by_name[n]), width), shape) for n in names}
    zones = np.stack([np.clip(raw[n] - room, 0.0, None) for n in names], axis=0).astype(np.float32)
    mirror = bool(analysis_settings(cfg).mirror)
    handed = check_handedness(zones, names, cfg)
    if handed["ok"] is False:
        raise TransportError(TEXT_EXPORT_MIRRORED, value=str(mirror).lower(), other=str(not mirror).lower())
    full = None
    if FULL_WHITE in hdr_by_name and hdr_by_name[FULL_WHITE] is not None:
        full = _match(resize_hdr(as_hdr(hdr_by_name[FULL_WHITE]), width), shape)
    grid = zone_grid(cfg)
    value = level_u8(cfg)
    report = additivity_report({BLACK: room, **raw, **({FULL_WHITE: full} if full is not None else {})}, cfg)
    abl_max_apl = float(report["ratio_y"]) if report.get("brightness_limiting") else 0.0
    arrays: dict[str, Any] = {
        "room": room.astype(np.float32),
        "zones": zones,
        "full_white": full.astype(np.float32) if full is not None else np.zeros((0,), np.float32),
        "grid": np.array(grid, dtype=np.int32),
        "level_u8": np.array(value, dtype=np.int32),
        "level_lin": np.array(level_linear(value), dtype=np.float64),
        "abl_max_apl": np.array(abl_max_apl, dtype=np.float64),
        "additivity": report,
        **{k: np.asarray(v) for k, v in (extra_arrays or {}).items()},   # e.g. camera_response of the probe
    }
    notes = []
    if report.get("available"):
        notes.append(f"additivity ratio (full white / sum of zones, luminance): {report['ratio_y']:.3f}")
    else:
        notes.append("no full-white capture: additivity not checked")
    if report.get("brightness_limiting"):
        notes.append("brightness limiting detected: prediction corrected with a constant-power limiter "
                     f"(max APL {abl_max_apl:.3f})")
    if handed["ok"] is None:
        notes.append("equirect handedness not checked (one zone column or no left / right difference)")
    else:
        notes.append(f"equirect handedness checked (lighting.mirror = {str(mirror).lower()}): left zones light "
                     f"from x {handed['x_left']:.4g}, right zones from x {handed['x_right']:.4g}")
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    transport = TVLightTransport(date=datetime.now().isoformat(timespec="seconds"), zones=grid,
                                 zone_level=value / 255.0, equirect_size=(int(shape[1]), int(shape[0])),
                                 equirect_mirror=mirror, notes=notes)
    if save:
        out = Path(folder) if folder is not None else _unique(project_path(cfg, cfg.session.lighting_folder) / stamp)
        transport = save_transport(transport, arrays, out, captures={BLACK: room, **raw,
                                                                      **({FULL_WHITE: full} if full is not None
                                                                         else {})})
    return transport, arrays


def _unique(folder: Path) -> Path:
    if not folder.exists():
        return folder
    i = 1
    while (folder.parent / f"{folder.name}-{i}").exists():
        i += 1
    return folder.parent / f"{folder.name}-{i}"


def save_transport(transport: TVLightTransport, arrays: Mapping[str, Any], folder: str | Path,
                   captures: Optional[Mapping[str, np.ndarray]] = None) -> TVLightTransport:
    """Write transport.npz, transport.json, room.hdr (+ capture_<name>.hdr) in `folder`; returns the model with
    its `files` filled in (paths relative to `folder`)."""
    from studio.lighting.hdr import write_hdr
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / TRANSPORT_NPZ, **{k: np.asarray(v) for k, v in arrays.items() if k != "additivity"},
                        additivity=np.array(json.dumps(arrays.get("additivity") or {})))
    room_path = write_hdr(out / ROOM_HDR, np.asarray(arrays["room"]))
    files = {"room_hdr": room_path.name, "transport_npz": TRANSPORT_NPZ}
    for name, img in (captures or {}).items():
        p = write_hdr(out / f"capture_{name}.hdr", np.asarray(img))
        files[f"capture_{name}"] = p.name
    transport = transport.model_copy(update={"files": files})
    (out / TRANSPORT_JSON).write_text(transport.model_dump_json(indent=2), encoding="utf-8")
    return transport


def transport_folders(cfg: Config) -> list[Path]:
    """Stored transports, newest first."""
    root = project_path(cfg, cfg.session.lighting_folder)
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if (p / TRANSPORT_JSON).is_file()), key=lambda p: p.name, reverse=True)


def load_transport(cfg: Config, path: Optional[str | Path] = None
                   ) -> Optional[tuple[TVLightTransport, dict[str, Any]]]:
    """Load a stored transport (`path` = its folder or transport.json; default: the newest). None if absent."""
    if path is None:
        folders = transport_folders(cfg)
        if not folders:
            return None
        folder = folders[0]
    else:
        p = Path(path)
        folder = p.parent if p.is_file() else p
        if not (folder / TRANSPORT_JSON).is_file():
            return None
    transport = TVLightTransport.model_validate_json((folder / TRANSPORT_JSON).read_text(encoding="utf-8"))
    mirror = bool(analysis_settings(cfg).mirror)
    if transport.equirect_mirror is not None and bool(transport.equirect_mirror) != mirror:
        raise TransportError(TEXT_STORED_MIRROR, stored=str(transport.equirect_mirror).lower(),
                             value=str(mirror).lower())
    npz = folder / transport.files.get("transport_npz", TRANSPORT_NPZ)
    with np.load(npz, allow_pickle=False) as z:
        arrays: dict[str, Any] = {k: z[k] for k in z.files if k != "additivity"}
        arrays["additivity"] = json.loads(str(z["additivity"])) if "additivity" in z.files else {}
    arrays["folder"] = str(folder)
    return transport, arrays


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _grid_level(arrays: Mapping[str, Any], cfg: Any) -> tuple[tuple[int, int], float]:
    grid = tuple(int(v) for v in np.asarray(arrays["grid"]).reshape(-1)[:2]) if "grid" in arrays else zone_grid(cfg)
    if "level_lin" in arrays:
        lvl = float(np.asarray(arrays["level_lin"]))
    else:
        lvl = level_linear(int(np.asarray(arrays["level_u8"])) if "level_u8" in arrays else level_u8(cfg))
    return grid, lvl  # type: ignore[return-value]


def brightness_gain(arrays: Mapping[str, Any], tv_image: np.ndarray, cfg: Any = None) -> float:
    """Brightness-limiting gain g(APL) = min(1, abl_max_apl / APL) for this image (1 when no limiting)."""
    max_apl = float(np.asarray(arrays.get("abl_max_apl", 0.0)))
    if max_apl <= 0:
        return 1.0
    _, lvl = _grid_level(arrays, cfg)
    apl = average_picture_level(tv_image, lvl)
    return float(min(1.0, max_apl / apl)) if apl > 1e-12 else 1.0


def tv_contribution(arrays: Mapping[str, Any], tv_image: np.ndarray, cfg: Any = None,
                    brightness_limiting: bool = True) -> np.ndarray:
    """Predicted TV light alone (H, W, 3): g · Σ_k c_k · T_k."""
    grid, lvl = _grid_level(arrays, cfg)
    zones = np.asarray(arrays["zones"], dtype=np.float32)
    c = zone_coefficients(tv_image, grid, lvl)
    if c.shape[0] != zones.shape[0]:
        raise ValueError(f"The transport has {zones.shape[0]} zones, the grid {grid} gives {c.shape[0]}")
    out = np.einsum("kc,khwc->hwc", c.astype(np.float32), zones)
    if brightness_limiting:
        out *= brightness_gain(arrays, tv_image, cfg)
    return out.astype(np.float32)


def predict_hdr(transport_arrays: Mapping[str, Any], tv_image: np.ndarray, cfg: Any = None,
                brightness_limiting: bool = True) -> np.ndarray:
    """HDR at the head position predicted for a TV image: room + g(APL) · Σ_k (mean_lin(zone k) / dec(level)) · T_k.

    `tv_image`: encoded sRGB (uint8, uint16 or float in [0, 1]), any resolution (zones are taken as fractions of
    the image)."""
    room = np.asarray(transport_arrays["room"], dtype=np.float32)
    return (room + tv_contribution(transport_arrays, tv_image, cfg, brightness_limiting)).astype(np.float32)


def angle_deg(a: Any, b: Any) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1.0, 1.0))))


__all__ = [
    "BLACK", "FULL_WHITE", "PRESENTER_NORMALS", "ADDITIVITY_MIN_RATIO", "analysis_settings", "analysis_cfg",
    "analyze", "zone_grid", "zone_rects", "zone_names", "level_u8", "level_linear", "transport_capture_images",
    "display_id", "zone_coefficients", "average_picture_level", "directions", "as_hdr", "resize_hdr",
    "irradiance", "irradiance_rgb", "presenter_irradiance", "light_vector", "sphere_energy_rgb",
    "check_handedness", "TransportError",
    "additivity_report", "build_transport", "save_transport", "load_transport", "transport_folders",
    "brightness_gain", "tv_contribution", "predict_hdr", "angle_deg",
]
