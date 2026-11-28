"""Checks the studio scenes (scenes/<id>/scene.json, format: scenes/FORMAT.md).

Checks
- structure: required fields, types, known keys only (web/src/shared/scene-types.ts), unique ids, hex colours,
  backdrop behind the panel (Z <= 0);
- colour: L* of every material, text, background and palette colour, reported when below the scene threshold
  (max of `cfg.scenes.min_lstar` and the scene's own `constraints.min_lstar`);
- views: ray casting against the primitives (oriented boxes, planes, cylinders / cones, spheres; gltf slots use
  their primitive fallback) from the assumed pose of ARCHITECTURE.md §1
  (C = (0, c - (active_bottom + h/2), D), R = diag(1, -1, -1)):
  estimated rendered luminance of the camera and TV views (mean L*, dark fraction, dark notable surfaces),
  coverage of the extension band above the TV (objects or a light background), contrast across the seam and
  calmness of the caption area around the head and shoulders, visibility of the gltf slots, key light consistency and colour temperature.

Lighting is estimated like three.js r155+ ("physical" lights, Lambert, no shadows):
linear output = albedo * E / pi + emissive, E = ambient + hemisphere(n) + sum(directional * max(0, n.l)).
It is an estimate: the gallery (web/gallery.html) measures the real rendered pixels.

Usage
    .venv/Scripts/python.exe scenes/check_scenes.py [ids...] [--step-px 6] [--json] [--detail]
                                                    [--preview DIR] [--gap M] [--camera-height M]
Exit code: 0 when no scene has an error, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

SCENES_DIR = Path(__file__).resolve().parent
ROOT = SCENES_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.config import load_config, project_path  # noqa: E402
from studio.contracts import Config  # noqa: E402

# ---------------------------------------------------------------------------
# Check thresholds that config/studio.yaml does not hold (yet).
# If they are added under `scenes:` with these names, the configuration value wins (see `check_thresholds`).
# ---------------------------------------------------------------------------
CHECK_DEFAULTS: dict[str, float] = {
    "target_mean_lstar": 55.0,          # design target for the mean L* of a view (warning below it)
    "seam_max_delta_lstar": 20.0,       # tolerated L* spread across the seam (P95 over the columns)
    "seam_margin_px": 30.0,             # half-height of the band analysed around the seam (camera px)
    "head_zone_max_std_lstar": 12.0,    # tolerated L* standard deviation around the head and shoulders (captions)
    "head_top_to_shoulders_m": 0.30,    # average anthropometry: head top -> shoulder line
    "min_content_above_tv_m": 1.0,      # content expected above the top of the active area (ARCHITECTURE §6)
    "max_primitives": 70.0,             # primitive budget per scene (simple proposals)
    "min_color_temperature_k": 3200.0,
    "max_color_temperature_k": 5600.0,
    "max_key_light_angle_deg": 30.0,    # key_light vs the strongest directional light
    "notable_area_fraction": 0.005,     # a surface covering more than this share of a view is "notable"
}

PRIMITIVE_TYPES = {"box", "plane", "cylinder", "sphere", "image", "text"}
OBJECT_TYPES = PRIMITIVE_TYPES | {"gltf", "group"}
BRANDS = {"cartes", "fanfa", "neutral"}
BRAND_PREFIXES = {"cartes": "cartes-", "fanfa": "fanfa-", "neutral": ""}
LIGHT_TYPES = {"ambient", "hemisphere", "directional", "point"}
BACKGROUND_TYPES = {"color", "gradient"}

# Known keys (mirror of web/src/shared/scene-types.ts): anything else is a typo or a leftover and is reported.
SCENE_KEYS = {"version", "id", "name", "brand", "description", "translations", "palette", "background", "lights",
              "key_light", "objects", "constraints", "blender", "notes"}
BASE_KEYS = {"id", "type", "name", "position", "rotation_deg", "material", "blur"}
TYPE_KEYS = {
    "box": {"size"},
    "plane": {"size"},
    "cylinder": {"radius", "radius_top", "height", "segments"},
    "sphere": {"radius"},
    "image": {"src", "size"},
    "text": {"text", "letter_height", "font", "weight", "color", "background"},
    "gltf": {"src", "scale", "target_height_m", "fallback", "pixal3d"},
    "group": {"children"},
}
MATERIAL_KEYS = {"color", "lit", "roughness", "metalness", "emissive", "emissive_intensity", "texture", "repeat",
                 "opacity"}
LIGHT_KEYS = {"type", "color", "intensity", "ground_color", "direction", "position", "range"}
BACKGROUND_KEYS = {"type", "top", "bottom"}
KEY_LIGHT_KEYS = {"direction", "color_temperature_k", "description"}
CONSTRAINT_KEYS = {"min_lstar"}
PIXAL3D_KEYS = {"brief", "faces", "texture", "resolution"}
TRANSLATION_KEYS = {"name", "description"}
# BlenderSection of web/src/shared/scene-types.ts (ARCHITECTURE.md §11-12); test_points / test_planes / world are
# inline test objects read by blender/vs_blender/job.py (engine tests only).
BLENDER_KEYS = {"blend", "build", "loop_frames", "fps", "relight", "preview", "status",
                "test_points", "test_planes", "world"}
RELIGHT_KEYS = {"key_light", "world", "azimuth_range_deg", "elevation_range_deg", "color_temperature_range_k",
                "intensity_range"}
BLENDER_STATUS = {"blockout", "draft", "final"}

HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
SCENE_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
OBJECT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
EPS = 1e-6
DEFAULT_COLOR = "#cccccc"   # engine default when a primitive has no material (reported as a warning)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class Issue:
    level: str      # "error" | "warning" | "info"
    path: str       # e.g. "objects[3].material.color"
    message: str


@dataclass
class SceneReport:
    id: str
    file: str
    issues: list[Issue] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)

    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]


def check_thresholds(cfg: Config, overrides: Optional[dict[str, float]] = None) -> dict[str, float]:
    """Check thresholds: cfg.scenes values when present, else CHECK_DEFAULTS, then `overrides`."""
    out = {k: float(getattr(cfg.scenes, k, v)) for k, v in CHECK_DEFAULTS.items()}
    out.update(overrides or {})
    return out


# ---------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------

def is_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX_RE.match(value))


def hex_to_rgb(color: str) -> np.ndarray:
    """'#rrggbb' -> encoded sRGB float [0, 1]."""
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float64) / 255.0


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((np.clip(v, 0, None) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(v, dtype=np.float64), 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def lstar_from_linear(rgb_lin: np.ndarray) -> np.ndarray:
    """CIE L* (D65, Yn = 1) of linear sRGB values (..., 3)."""
    rgb_lin = np.clip(np.asarray(rgb_lin, dtype=np.float64), 0.0, 1.0)
    y = rgb_lin[..., 0] * 0.2126 + rgb_lin[..., 1] * 0.7152 + rgb_lin[..., 2] * 0.0722
    f = np.where(y > (6 / 29) ** 3, np.cbrt(y), y / (3 * (6 / 29) ** 2) + 4 / 29)
    return 116.0 * f - 16.0


def lstar_hex(color: str) -> float:
    return float(lstar_from_linear(srgb_to_linear(hex_to_rgb(color))))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def scenes_dir(cfg: Config) -> Path:
    return project_path(cfg, cfg.scenes.folder)


def list_scenes(cfg: Config) -> list[Path]:
    """Paths of every scenes/<id>/scene.json, sorted."""
    return sorted(scenes_dir(cfg).glob("*/scene.json"))


def load_scene(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_vec(v: Any, n: int) -> bool:
    return isinstance(v, list) and len(v) == n and all(_is_number(x) for x in v)


def _as_list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else [v]


def walk_objects(objects: list[Any], path: str = "objects") -> Iterable[tuple[str, Any, bool]]:
    """(path, object, is_fallback) for every object, children and gltf fallbacks included."""
    for i, o in enumerate(objects):
        p = f"{path}[{i}]"
        yield p, o, False
        if not isinstance(o, dict):
            continue
        if o.get("type") == "group" and isinstance(o.get("children"), list):
            yield from walk_objects(o["children"], p + ".children")
        if o.get("type") == "gltf" and "fallback" in o:
            for j, s in enumerate(_as_list(o["fallback"])):
                yield f"{p}.fallback[{j}]", s, True


def validate_structure(scene: Any, folder: Optional[Path] = None) -> list[Issue]:
    """Required fields, types, known keys, ids, hex colours. `folder`: the scene folder (checks id and files)."""
    out: list[Issue] = []

    def err(path: str, msg: str) -> None:
        out.append(Issue("error", path, msg))

    def warn(path: str, msg: str) -> None:
        out.append(Issue("warning", path, msg))

    def unknown_keys(d: dict[str, Any], allowed: set[str], path: str) -> None:
        for k in d:
            if k not in allowed:
                err(f"{path}.{k}" if path else k, f"unknown key {k!r} (see scenes/FORMAT.md)")

    if not isinstance(scene, dict):
        return [Issue("error", "", "the scene must be a JSON object")]
    unknown_keys(scene, SCENE_KEYS, "")
    if scene.get("version") != 1:
        err("version", "version must be 1")
    sid = scene.get("id")
    if not isinstance(sid, str) or not SCENE_ID_RE.match(sid):
        err("id", "id required, kebab-case (a-z, 0-9, hyphens)")
    elif folder is not None and folder.name != sid:
        err("id", f"id {sid!r} must equal the folder name {folder.name!r}")
    for key in ("name", "description"):
        if not isinstance(scene.get(key), str) or not scene.get(key):
            err(key, f"{key} required (English text)")
    brand = scene.get("brand")
    if brand not in BRANDS:
        err("brand", f"brand must be one of {sorted(BRANDS)}")
    elif isinstance(sid, str) and not sid.startswith(BRAND_PREFIXES[brand]):
        warn("id", f"a {brand!r} scene id should start with {BRAND_PREFIXES[brand]!r}")

    tr = scene.get("translations")
    if tr is not None:
        if not isinstance(tr, dict):
            err("translations", "translations must be {locale: {name, description}}")
        else:
            for loc, entry in tr.items():
                if not isinstance(entry, dict):
                    err(f"translations.{loc}", "expected {name, description}")
                    continue
                unknown_keys(entry, TRANSLATION_KEYS, f"translations.{loc}")
                for k in TRANSLATION_KEYS:
                    if k in entry and (not isinstance(entry[k], str) or not entry[k]):
                        err(f"translations.{loc}.{k}", "non-empty text required")
    if not isinstance(tr, dict) or not isinstance(tr.get("fr"), dict) or not {"name", "description"} <= set(tr["fr"]):
        warn("translations.fr", "no French name / description: the gallery shows the English text")

    palette = scene.get("palette")
    if not isinstance(palette, dict) or not palette:
        err("palette", "palette required: {name: '#rrggbb'}")
    else:
        for k, v in palette.items():
            if not is_hex(v):
                err(f"palette.{k}", f"invalid hex colour: {v!r}")

    bg = scene.get("background")
    if not isinstance(bg, dict) or bg.get("type") not in BACKGROUND_TYPES:
        err("background", f"background required, type in {sorted(BACKGROUND_TYPES)}")
    else:
        unknown_keys(bg, BACKGROUND_KEYS, "background")
        if not is_hex(bg.get("top")):
            err("background.top", "hex colour required")
        if bg["type"] == "gradient" and not is_hex(bg.get("bottom")):
            err("background.bottom", "a gradient background needs a 'bottom' colour")
        if bg.get("bottom") is not None and not is_hex(bg.get("bottom")):
            err("background.bottom", "invalid hex colour")

    lights = scene.get("lights")
    if not isinstance(lights, list) or not lights:
        err("lights", "at least one light")
    else:
        for i, li in enumerate(lights):
            p = f"lights[{i}]"
            if not isinstance(li, dict) or li.get("type") not in LIGHT_TYPES:
                err(p, f"type in {sorted(LIGHT_TYPES)}")
                continue
            unknown_keys(li, LIGHT_KEYS, p)
            if not is_hex(li.get("color")):
                err(p + ".color", "hex colour required")
            if not _is_number(li.get("intensity")) or li["intensity"] < 0:
                err(p + ".intensity", "intensity >= 0 required")
            if li["type"] == "hemisphere" and not is_hex(li.get("ground_color")):
                err(p + ".ground_color", "a hemisphere light needs ground_color")
            if li["type"] == "directional":
                if not _is_vec(li.get("direction"), 3) or np.linalg.norm(li["direction"]) < EPS:
                    err(p + ".direction", "non-zero [x, y, z] direction required")
            if li["type"] == "point" and not _is_vec(li.get("position"), 3):
                err(p + ".position", "[x, y, z] position required")

    kl = scene.get("key_light")
    if not isinstance(kl, dict):
        err("key_light", "required: {direction, color_temperature_k}")
    else:
        unknown_keys(kl, KEY_LIGHT_KEYS, "key_light")
        d = kl.get("direction")
        if not _is_vec(d, 3) or np.linalg.norm(d) < EPS:
            err("key_light.direction", "non-zero [x, y, z] vector required")
        elif abs(float(np.linalg.norm(d)) - 1.0) > 0.02:
            warn("key_light.direction", "should be a unit vector")
        if not _is_number(kl.get("color_temperature_k")) or kl["color_temperature_k"] <= 0:
            err("key_light.color_temperature_k", "colour temperature in kelvins required")

    cons = scene.get("constraints")
    if cons is not None:
        if not isinstance(cons, dict):
            err("constraints", "object expected")
        else:
            unknown_keys(cons, CONSTRAINT_KEYS, "constraints")
            if "min_lstar" in cons and not _is_number(cons["min_lstar"]):
                err("constraints.min_lstar", "number expected")
    bl = scene.get("blender")
    if bl is not None:
        if not isinstance(bl, dict):
            err("blender", "object expected (see BlenderSection in scenes/FORMAT.md)")
        else:
            unknown_keys(bl, BLENDER_KEYS, "blender")
            for k in ("blend", "build", "preview"):
                if k in bl and (not isinstance(bl[k], str) or not bl[k]):
                    err(f"blender.{k}", "file name relative to the scene folder expected")
                elif k in bl and folder is not None and k != "blend" and not (folder / bl[k]).exists():
                    warn(f"blender.{k}", f"file not found: {bl[k]}")
            if "blend" not in bl and "build" not in bl and not ({"test_points", "test_planes"} & set(bl)):
                err("blender.blend", "a .blend file or a build script is required")
            lf = bl.get("loop_frames")
            if not isinstance(lf, int) or isinstance(lf, bool) or lf < 1:
                err("blender.loop_frames", "integer >= 1 required (1 = static backdrop)")
            if not _is_number(bl.get("fps")) or bl["fps"] <= 0:
                err("blender.fps", "frame rate > 0 required")
            if "status" in bl and bl["status"] not in BLENDER_STATUS:
                err("blender.status", f"status in {sorted(BLENDER_STATUS)}")
            rl = bl.get("relight")
            if rl is not None:
                if not isinstance(rl, dict):
                    err("blender.relight", "object expected")
                else:
                    unknown_keys(rl, RELIGHT_KEYS, "blender.relight")
                    if not isinstance(rl.get("key_light"), str) or not rl.get("key_light"):
                        err("blender.relight.key_light", "name of the key light object required")
                    if "world" in rl and not isinstance(rl["world"], bool):
                        err("blender.relight.world", "boolean expected")
                    for k in ("azimuth_range_deg", "elevation_range_deg", "color_temperature_range_k",
                              "intensity_range"):
                        if k in rl and (not _is_vec(rl[k], 2) or rl[k][0] > rl[k][1]):
                            err(f"blender.relight.{k}", "[min, max] range expected")

    notes = scene.get("notes")
    if notes is not None and (not isinstance(notes, list) or not all(isinstance(n, str) for n in notes)):
        err("notes", "list of strings expected")

    objects = scene.get("objects")
    if not isinstance(objects, list) or not objects:
        err("objects", "object list required")
        return out

    ids: dict[str, str] = {}
    for path, o, is_fallback in walk_objects(objects):
        if not isinstance(o, dict):
            err(path, "object expected")
            continue
        t = o.get("type")
        if t not in OBJECT_TYPES:
            err(path + ".type", f"unknown type: {t!r}")
            continue
        unknown_keys(o, BASE_KEYS | TYPE_KEYS[t], path)
        if is_fallback and t not in PRIMITIVE_TYPES:
            err(path, "a fallback must be a primitive")
        oid = o.get("id")
        if not isinstance(oid, str) or not OBJECT_ID_RE.match(oid):
            err(path + ".id", "id required (a-z, 0-9, - and _)")
        elif oid in ids:
            err(path + ".id", f"duplicate id {oid!r} (already at {ids[oid]})")
        else:
            ids[oid] = path
        if not _is_vec(o.get("position"), 3):
            err(path + ".position", "[x, y, z] position required")
        if "rotation_deg" in o and not _is_vec(o["rotation_deg"], 3):
            err(path + ".rotation_deg", "[rx, ry, rz] rotation in degrees")
        if "name" in o and not isinstance(o["name"], str):
            err(path + ".name", "text expected")
        if "blur" in o and not isinstance(o["blur"], bool):
            err(path + ".blur", "boolean expected")
        m = o.get("material")
        if m is not None:
            if not isinstance(m, dict) or not is_hex(m.get("color")):
                err(path + ".material.color", "hex colour required")
            else:
                unknown_keys(m, MATERIAL_KEYS, path + ".material")
                for k in ("roughness", "metalness", "opacity"):
                    if k in m and (not _is_number(m[k]) or not 0 <= m[k] <= 1):
                        err(f"{path}.material.{k}", "value between 0 and 1")
                if "lit" in m and not isinstance(m["lit"], bool):
                    err(path + ".material.lit", "boolean expected")
                if "emissive" in m and not is_hex(m["emissive"]):
                    err(path + ".material.emissive", "hex colour required")
                if "emissive_intensity" in m and (not _is_number(m["emissive_intensity"])
                                                  or m["emissive_intensity"] < 0):
                    err(path + ".material.emissive_intensity", "number >= 0 expected")
                if "repeat" in m and not _is_vec(m["repeat"], 2):
                    err(path + ".material.repeat", "[u, v] expected")
                if "texture" in m and folder is not None and not (folder / str(m["texture"])).exists():
                    warn(path + ".material.texture", f"file not found: {m['texture']}")
                if _is_number(m.get("opacity")) and m["opacity"] < 1:
                    warn(path + ".material.opacity", "transparency is not modelled by the checker (seen as opaque)")
        elif t in PRIMITIVE_TYPES and t not in ("text", "image"):
            warn(path + ".material", "no material: engine default colour")
        if t == "box":
            if not _is_vec(o.get("size"), 3) or min(o["size"]) <= 0:
                err(path + ".size", "[width, height, depth] > 0")
        elif t in ("plane", "image"):
            if not _is_vec(o.get("size"), 2) or min(o["size"]) <= 0:
                err(path + ".size", "[width, height] > 0")
            if t == "image":
                if not isinstance(o.get("src"), str):
                    err(path + ".src", "image path required")
                elif folder is not None and not (folder / o["src"]).exists():
                    warn(path + ".src", f"image not found: {o['src']}")
        elif t == "cylinder":
            if not _is_number(o.get("radius")) or o["radius"] < 0:
                err(path + ".radius", "radius >= 0 required")
            if not _is_number(o.get("height")) or o["height"] <= 0:
                err(path + ".height", "height > 0 required")
            if "radius_top" in o and (not _is_number(o["radius_top"]) or o["radius_top"] < 0):
                err(path + ".radius_top", "radius_top >= 0")
            if "segments" in o and (not isinstance(o["segments"], int) or o["segments"] < 3):
                err(path + ".segments", "integer >= 3")
        elif t == "sphere":
            if not _is_number(o.get("radius")) or o["radius"] <= 0:
                err(path + ".radius", "radius > 0 required")
        elif t == "text":
            if not isinstance(o.get("text"), str) or not o["text"]:
                err(path + ".text", "text required")
            if not _is_number(o.get("letter_height")) or o["letter_height"] <= 0:
                err(path + ".letter_height", "height > 0 required")
            if not is_hex(o.get("color")):
                err(path + ".color", "hex colour required")
            if "background" in o and not is_hex(o["background"]):
                err(path + ".background", "hex colour required")
        elif t == "gltf":
            src = o.get("src", "missing")
            if src == "missing":
                err(path + ".src", "src required: .glb path or null")
            elif src is not None and not isinstance(src, str):
                err(path + ".src", "src: .glb path or null")
            elif isinstance(src, str) and folder is not None and not (folder / src).exists():
                warn(path + ".src", f"model not found: {src} (the fallback is shown)")
            if "fallback" not in o or not _as_list(o["fallback"]):
                err(path + ".fallback", "primitive fallback required")
            if "target_height_m" in o and (not _is_number(o["target_height_m"]) or o["target_height_m"] <= 0):
                err(path + ".target_height_m", "height > 0")
            if "scale" in o and not (_is_number(o["scale"]) or _is_vec(o["scale"], 3)):
                err(path + ".scale", "number or [x, y, z]")
            px = o.get("pixal3d")
            if px is None:
                warn(path + ".pixal3d", "no Pixal3D brief")
            elif not isinstance(px, dict) or not isinstance(px.get("brief"), str) or not px["brief"]:
                err(path + ".pixal3d.brief", "brief required (text)")
            else:
                unknown_keys(px, PIXAL3D_KEYS, path + ".pixal3d")
                for k in ("faces", "texture", "resolution"):
                    if k in px and (not isinstance(px[k], int) or px[k] <= 0):
                        err(f"{path}.pixal3d.{k}", "positive integer expected")
        elif t == "group":
            if not isinstance(o.get("children"), list):
                err(path + ".children", "children list required")
    return out


# ---------------------------------------------------------------------------
# Surface colours
# ---------------------------------------------------------------------------

def scene_colors(scene: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(path, hex, role); role in surface, emissive, detail, background, palette."""
    out: list[tuple[str, str, str]] = []
    for k, v in (scene.get("palette") or {}).items():
        if is_hex(v):
            out.append((f"palette.{k}", v, "palette"))
    bg = scene.get("background") or {}
    for k in ("top", "bottom"):
        if is_hex(bg.get(k)):
            out.append((f"background.{k}", bg[k], "background"))
    for path, o, _ in walk_objects(scene.get("objects") or []):
        if not isinstance(o, dict):
            continue
        m = o.get("material")
        if isinstance(m, dict) and is_hex(m.get("color")):
            out.append((path + ".material.color", m["color"], "surface"))
        if isinstance(m, dict) and is_hex(m.get("emissive")):
            out.append((path + ".material.emissive", m["emissive"], "emissive"))
        if o.get("type") == "text":
            if is_hex(o.get("color")):
                out.append((path + ".color", o["color"], "detail"))
            if is_hex(o.get("background")):
                out.append((path + ".background", o["background"], "surface"))
    return out


def scene_min_lstar(scene: dict[str, Any], cfg: Config) -> float:
    """Threshold of the scene: cfg.scenes.min_lstar, raised by constraints.min_lstar when stricter."""
    s = float(cfg.scenes.min_lstar)
    c = scene.get("constraints") or {}
    if _is_number(c.get("min_lstar")):
        s = max(s, float(c["min_lstar"]))
    return s


def check_colors(scene: dict[str, Any], cfg: Config) -> tuple[list[Issue], dict[str, float]]:
    """Reports colours below the L* threshold. Surfaces and background: error; palette and text letters: warning.
    Emitted light (emissive) is not checked: it only brightens."""
    threshold = scene_min_lstar(scene, cfg)
    issues: list[Issue] = []
    lstars: dict[str, float] = {}
    for path, color, role in scene_colors(scene):
        L = lstar_hex(color)
        lstars[path] = round(L, 1)
        if role == "emissive" or L >= threshold:
            continue
        level = "error" if role in ("surface", "background") else "warning"
        issues.append(Issue(level, path, f"{color}: L* = {L:.1f} < {threshold:.0f} (panel reflections)"))
    return issues, lstars


# ---------------------------------------------------------------------------
# Assumed pose (ARCHITECTURE.md §1)
# ---------------------------------------------------------------------------

def estimated_K(cfg: Config) -> np.ndarray:
    """K of the estimated camera (fx = fy = focal_px_estimate * height / 1920)."""
    width, height = cfg.hardware.camera.resolution_px
    f = cfg.hardware.camera.focal_px_estimate * height / 1920.0
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]], dtype=np.float64)


def assumed_pose(cfg: Config, assumptions: Optional[dict[str, float]] = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(K, R, t, C) of the assumed pose. `assumptions` overrides cfg.setup_assumptions fields."""
    a = cfg.setup_assumptions.model_dump()
    a.update(assumptions or {})
    tv = cfg.hardware.tv
    D = a["camera_to_presenter_m"] + a["presenter_to_screen_m"]
    C = np.array([0.0, a["camera_height_m"] - (tv.active_bottom_height_m + tv.active_area_m[1] / 2), D])
    R = np.diag([1.0, -1.0, -1.0])
    t = -R @ C
    return estimated_K(cfg), R, t, C


def floor_y(cfg: Config) -> float:
    tv = cfg.hardware.tv
    return -(tv.active_bottom_height_m + tv.active_area_m[1] / 2)


def project(points: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Pinhole projection (no distortion) of TV-frame points (N, 3) -> OpenCV pixels (N, 2)."""
    pc = np.asarray(points, dtype=np.float64) @ R.T + t
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3]


# ---------------------------------------------------------------------------
# Shapes for ray casting
# ---------------------------------------------------------------------------

def euler_xyz_matrix(deg: Iterable[float]) -> np.ndarray:
    """Euler XYZ (three.js order 'XYZ'): R = Rx · Ry · Rz."""
    a, b, c = np.radians(list(deg))
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


@dataclass
class Shape:
    kind: str                 # box, plane, cylinder, sphere
    center: np.ndarray        # world (TV frame)
    R: np.ndarray             # local -> world
    params: dict[str, float]
    color: str
    lit: bool
    emissive: Optional[str]
    emissive_intensity: float
    object_id: str
    slot: Optional[str] = None  # id of the enclosing gltf slot when the shape is one of its fallbacks


def _material(o: dict[str, Any]) -> tuple[str, bool, Optional[str], float]:
    if o.get("type") == "text":
        return o.get("background") or o.get("color") or DEFAULT_COLOR, False, None, 1.0
    m = o.get("material") or {}
    return (m.get("color", DEFAULT_COLOR), bool(m.get("lit", True)), m.get("emissive"),
            float(m.get("emissive_intensity", 1.0)))


def flatten_shapes(objects: list[Any], R_parent: Optional[np.ndarray] = None,
                   p_parent: Optional[np.ndarray] = None, slot: Optional[str] = None) -> list[Shape]:
    """Shapes in world coordinates. Group children and gltf fallbacks are in the parent's local frame.
    Fallback shapes remember their gltf slot (`Shape.slot`)."""
    R_parent = np.eye(3) if R_parent is None else R_parent
    p_parent = np.zeros(3) if p_parent is None else p_parent
    out: list[Shape] = []
    for o in objects:
        if not isinstance(o, dict):
            continue
        R = R_parent @ euler_xyz_matrix(o.get("rotation_deg", [0, 0, 0]))
        p = R_parent @ np.asarray(o.get("position", [0, 0, 0]), dtype=np.float64) + p_parent
        t = o.get("type")
        if t == "group":
            out += flatten_shapes(o.get("children") or [], R, p, slot)
            continue
        if t == "gltf":
            out += flatten_shapes(_as_list(o.get("fallback") or []), R, p, str(o.get("id", "?")))
            continue
        color, lit, emissive, ei = _material(o)
        oid = str(o.get("id", "?"))
        if t == "box":
            s = o["size"]
            out.append(Shape("box", p, R, {"hx": s[0] / 2, "hy": s[1] / 2, "hz": s[2] / 2},
                             color, lit, emissive, ei, oid))
        elif t in ("plane", "image"):
            s = o["size"]
            out.append(Shape("plane", p, R, {"hx": s[0] / 2, "hy": s[1] / 2}, color, lit, emissive, ei, oid))
        elif t == "text":
            if not o.get("background"):
                continue  # letters only: a detail, does not cover
            h = float(o["letter_height"])
            width = 0.6 * h * len(o["text"]) + h
            out.append(Shape("plane", p, R, {"hx": width / 2, "hy": 0.7 * h}, color, lit, emissive, ei, oid))
        elif t == "cylinder":
            rb = float(o["radius"])
            rt = float(o.get("radius_top", rb))
            out.append(Shape("cylinder", p, R, {"rb": rb, "rt": rt, "hh": float(o["height"]) / 2},
                             color, lit, emissive, ei, oid))
        elif t == "sphere":
            out.append(Shape("sphere", p, R, {"r": float(o["radius"])}, color, lit, emissive, ei, oid))
    for sh in out:
        if sh.slot is None:
            sh.slot = slot
    return out


def shape_bounds(s: Shape) -> tuple[np.ndarray, np.ndarray]:
    """World axis-aligned bounding box (min, max) of a shape."""
    pr = s.params
    if s.kind == "box":
        e = np.array([pr["hx"], pr["hy"], pr["hz"]])
    elif s.kind == "plane":
        e = np.array([pr["hx"], pr["hy"], 0.0])
    elif s.kind == "cylinder":
        r = max(pr["rb"], pr["rt"])
        e = np.array([r, pr["hh"], r])
    else:
        r = pr["r"]
        return s.center - r, s.center + r
    half = np.abs(s.R) @ e
    return s.center - half, s.center + half


def _ray_aabb(lo: np.ndarray, hi: np.ndarray, O: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Bool mask of rays (origin O, directions D (N, 3)) that cross the box [lo, hi] in front of O."""
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(np.abs(D) < 1e-12, 1e-12, D)
        t1 = (lo - O) / dd
        t2 = (hi - O) / dd
    tmin = np.minimum(t1, t2).max(axis=1)
    tmax = np.maximum(t1, t2).min(axis=1)
    return tmax >= np.maximum(tmin, 0.0)


def intersect(s: Shape, O: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance (inf when missed), world normal facing the ray, and 'seen from the back' flag, for N rays."""
    n = D.shape[0]
    t_out = np.full(n, np.inf)
    nl = np.zeros((n, 3))
    o = s.R.T @ (O - s.center)            # local origin (3,)
    d = D @ s.R                            # local directions (N, 3): Rᵀ·D
    pr = s.params
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if s.kind == "box":
            h = np.array([pr["hx"], pr["hy"], pr["hz"]])
            dd = np.where(np.abs(d) < 1e-12, 1e-12, d)
            t1 = (-h - o) / dd
            t2 = (h - o) / dd
            tmin_ax = np.minimum(t1, t2)
            tmax_ax = np.maximum(t1, t2)
            tmin = tmin_ax.max(axis=1)
            tmax = tmax_ax.min(axis=1)
            ok = tmax >= np.maximum(tmin, EPS)
            t = np.where(tmin > EPS, tmin, tmax)
            ax = tmin_ax.argmax(axis=1)
            idx = np.arange(n)
            nl[idx, ax] = -np.sign(dd[idx, ax])
            t_out = np.where(ok, t, np.inf)
        elif s.kind == "plane":
            dz = np.where(np.abs(d[:, 2]) < 1e-12, 1e-12, d[:, 2])
            t = -o[2] / dz
            x = o[0] + t * d[:, 0]
            y = o[1] + t * d[:, 1]
            ok = (t > EPS) & (np.abs(x) <= pr["hx"]) & (np.abs(y) <= pr["hy"])
            nl[:, 2] = 1.0            # geometric normal +Z (front face); flipped below when seen from behind
            t_out = np.where(ok, t, np.inf)
        elif s.kind == "sphere":
            b = d @ o
            c = o @ o - pr["r"] ** 2
            disc = b * b - c
            sq = np.sqrt(np.maximum(disc, 0))
            t = np.where(-b - sq > EPS, -b - sq, -b + sq)
            ok = (disc >= 0) & (t > EPS)
            t_out = np.where(ok, t, np.inf)
            p = o + np.where(ok, t_out, 0)[:, None] * d
            nl = np.where(ok[:, None], p / pr["r"], 0.0)
        elif s.kind == "cylinder":
            rb, rt, hh = pr["rb"], pr["rt"], pr["hh"]
            k = (rt - rb) / (2 * hh)          # radius(y) = k*y + m
            m = (rt + rb) / 2
            ox, oy, oz = o
            dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
            a = dx * dx + dz * dz - k * k * dy * dy
            b = 2 * (ox * dx + oz * dz - k * dy * (k * oy + m))
            c = ox * ox + oz * oz - (k * oy + m) ** 2
            disc = b * b - 4 * a * c
            sq = np.sqrt(np.maximum(disc, 0))
            a_ = np.where(np.abs(a) < 1e-12, 1e-12, a)
            cands = []
            for tt in ((-b - sq) / (2 * a_), (-b + sq) / (2 * a_)):
                y = oy + tt * dy
                ok = (disc >= 0) & (tt > EPS) & (np.abs(y) <= hh) & (k * y + m >= 0)
                cands.append(np.where(ok, tt, np.inf))
            dy_ = np.where(np.abs(dy) < 1e-12, 1e-12, dy)
            for yc, rc in ((hh, rt), (-hh, rb)):
                tt = (yc - oy) / dy_
                x = ox + tt * dx
                z = oz + tt * dz
                ok = (tt > EPS) & (x * x + z * z <= rc * rc)
                cands.append(np.where(ok, tt, np.inf))
            ts = np.stack(cands, axis=1)
            choice = ts.argmin(axis=1)
            t_out = ts[np.arange(n), choice]
            p = o + np.where(np.isfinite(t_out), t_out, 0)[:, None] * d
            side = choice < 2
            g = np.stack([p[:, 0], -k * (k * p[:, 1] + m), p[:, 2]], axis=1)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            nl = np.where(side[:, None], g, 0.0)
            nl[choice == 2, 1] = 1.0
            nl[choice == 3, 1] = -1.0
    nw = nl @ s.R.T
    facing = np.einsum("ij,ij->i", nw, D)
    back = (facing > 0) & np.isfinite(t_out)
    # normal turned towards the ray origin (back faces are shaded like a double-sided material)
    sign = np.where(facing > 0, -1.0, 1.0)
    return t_out, nw * sign[:, None], back


# ---------------------------------------------------------------------------
# Estimated lighting and background
# ---------------------------------------------------------------------------

def irradiance(lights: list[dict[str, Any]], normals: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Linear irradiance E (N, 3), three.js r155+ conventions (no shadows)."""
    E = np.zeros_like(normals)
    for li in lights:
        c = srgb_to_linear(hex_to_rgb(li["color"])) * float(li["intensity"])
        t = li["type"]
        if t == "ambient":
            E += c
        elif t == "hemisphere":
            ground = srgb_to_linear(hex_to_rgb(li["ground_color"])) * float(li["intensity"])
            w = 0.5 * normals[:, 1:2] + 0.5
            E += ground * (1 - w) + c * w
        elif t == "directional":
            v = -np.asarray(li["direction"], dtype=np.float64)
            v /= np.linalg.norm(v)
            E += c * np.clip(normals @ v, 0, None)[:, None]
        elif t == "point":
            vec = np.asarray(li["position"], dtype=np.float64) - points
            dist = np.maximum(np.linalg.norm(vec, axis=1), 1e-6)
            cos = np.clip(np.einsum("ij,ij->i", normals, vec) / dist, 0, None)
            att = 1.0 / np.maximum(dist ** 2, 0.01)
            rng = float(li.get("range") or 0)
            if rng > 0:
                att *= np.clip(1 - (dist / rng) ** 4, 0, 1) ** 2
            E += c * (cos * att)[:, None]
    return E


def background_linear(bg: dict[str, Any], D: np.ndarray) -> np.ndarray:
    """Linear background colour for unit directions (TV frame). Gradient mixed in encoded sRGB (ARCHITECTURE §1)."""
    top = hex_to_rgb(bg["top"])
    if bg.get("type") != "gradient":
        return np.broadcast_to(srgb_to_linear(top), D.shape).copy()
    bottom = hex_to_rgb(bg["bottom"])
    elev = np.degrees(np.arcsin(np.clip(D[:, 1], -1, 1)))
    s = np.clip((elev + 30.0) / 60.0, 0, 1)[:, None]
    return srgb_to_linear(bottom * (1 - s) + top * s)


def trace(scene: dict[str, Any], shapes: list[Shape], O: np.ndarray, D: np.ndarray) -> dict[str, np.ndarray]:
    """First hit of every ray. Returns lstar (N,), rgb_lin (N, 3), hit (N,), t (N,), index (N,), back (N,)."""
    n = D.shape[0]
    t_min = np.full(n, np.inf)
    idx = np.full(n, -1)
    normals = np.zeros((n, 3))
    back = np.zeros(n, dtype=bool)
    for i, s in enumerate(shapes):
        lo, hi = shape_bounds(s)
        cand = _ray_aabb(lo - EPS, hi + EPS, O, D)
        if not cand.any():
            continue
        sel = np.flatnonzero(cand)
        t, nw, bk = intersect(s, O, D[sel])
        better = t < t_min[sel]
        bi = sel[better]
        t_min[bi] = t[better]
        idx[bi] = i
        normals[bi] = nw[better]
        back[bi] = bk[better] & (s.kind == "plane")
    rgb = background_linear(scene["background"], D)
    hit = idx >= 0
    if hit.any():
        points = O + np.where(np.isfinite(t_min), t_min, 0)[:, None] * D
        E = irradiance(scene.get("lights") or [], normals[hit], points[hit])
        albedo = np.array([srgb_to_linear(hex_to_rgb(s.color)) for s in shapes])
        lit = np.array([s.lit for s in shapes])
        emi = np.array([srgb_to_linear(hex_to_rgb(s.emissive)) * s.emissive_intensity if s.emissive
                        else np.zeros(3) for s in shapes])
        ii = idx[hit]
        a = albedo[ii]
        color = np.where(lit[ii][:, None], a * E / math.pi + emi[ii], a)
        rgb[hit] = np.clip(color, 0, 1)
    return {"lstar": lstar_from_linear(rgb), "rgb_lin": rgb, "hit": hit, "t": t_min, "index": idx, "back": back}


def camera_rays(K: np.ndarray, R: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unit directions (TV frame) of camera pixels (u, v) (OpenCV convention)."""
    pix = np.stack([u, v, np.ones_like(u)], axis=1).astype(np.float64)
    d_cam = pix @ np.linalg.inv(K).T
    d = d_cam @ R            # Rᵀ · d_cam
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def tv_rays(C: np.ndarray, cfg: Config, n_u: int, n_v: int) -> np.ndarray:
    """Unit directions from C through a regular grid of the active area (TV view, rows from the top)."""
    w, h = cfg.hardware.tv.active_area_m
    gx = (np.arange(n_u) + 0.5) / n_u * w - w / 2
    gy = h / 2 - (np.arange(n_v) + 0.5) / n_v * h
    GX, GY = np.meshgrid(gx, gy)
    target = np.stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)], axis=1)
    d = target - C
    return d / np.linalg.norm(d, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# View analysis
# ---------------------------------------------------------------------------

def _notable_dark_surfaces(r: dict[str, np.ndarray], shapes: list[Shape], threshold: float,
                           notable: float) -> list[tuple[str, float, float]]:
    """(object id, share of the view, median rendered L*) of notable surfaces darker than `threshold`."""
    out = []
    n = r["index"].size
    ids = np.array([s.object_id for s in shapes] + ["<background>"])
    keys = np.where(r["index"] >= 0, r["index"], len(shapes))
    for oid in np.unique(ids[keys]):
        sel = ids[keys] == oid
        share = sel.sum() / n
        if share < notable:
            continue
        med = float(np.median(r["lstar"][sel]))
        if med < threshold:
            out.append((str(oid), float(share), med))
    return out


def analyze_views(scene: dict[str, Any], cfg: Config, step_px: float = 6.0,
                  assumptions: Optional[dict[str, float]] = None,
                  thresholds: Optional[dict[str, float]] = None) -> tuple[list[Issue], dict[str, Any]]:
    """Estimated luminance (camera and TV views), extension band, seam, caption area above the head."""
    S = thresholds or check_thresholds(cfg)
    issues: list[Issue] = []
    M: dict[str, Any] = {}
    threshold = scene_min_lstar(scene, cfg)
    dark = float(cfg.scenes.min_lstar)
    shapes = flatten_shapes(scene.get("objects") or [])
    K, R, t, C = assumed_pose(cfg, assumptions)
    width, height = cfg.hardware.camera.resolution_px
    w_tv, h_tv = cfg.hardware.tv.active_area_m

    # --- camera view
    us = np.arange(step_px / 2, width, step_px)
    vs = np.arange(step_px / 2, height, step_px)
    U, V = np.meshgrid(us, vs)
    D = camera_rays(K, R, U.ravel(), V.ravel())
    r = trace(scene, shapes, C, D)
    L = r["lstar"]
    M["camera_mean_lstar"] = round(float(L.mean()), 1)
    M["camera_min_lstar"] = round(float(L.min()), 1)
    M["camera_dark_fraction"] = round(float((L < dark).mean()), 4)
    # rays that leave the active area at the panel plane Z = 0: extension band (the bottom is hidden by the table)
    tz = -C[2] / np.where(np.abs(D[:, 2]) < 1e-12, -1e-12, D[:, 2])
    X0 = C[0] + tz * D[:, 0]
    Y0 = C[1] + tz * D[:, 1]
    band = ((np.abs(X0) > w_tv / 2) | (Y0 > h_tv / 2)) & (Y0 > -h_tv / 2)
    M["band_image_fraction"] = round(float(band.mean()), 3)
    if band.any():
        Lb = L[band]
        M["band_object_coverage"] = round(float(r["hit"][band].mean()), 3)
        M["band_mean_lstar"] = round(float(Lb.mean()), 1)
        M["band_min_lstar"] = round(float(Lb.min()), 1)
        M["band_dark_fraction"] = round(float((Lb < dark).mean()), 4)
        uncovered = band & ~r["hit"]
        if uncovered.any():
            M["band_background_min_lstar"] = round(float(L[uncovered].min()), 1)
            if L[uncovered].min() < threshold:
                issues.append(Issue("error", "extension_band",
                                    f"the band above the TV sees a background that is too dark "
                                    f"(L* {L[uncovered].min():.0f} < {threshold:.0f})"))
        if M["band_dark_fraction"] > cfg.scenes.max_dark_fraction:
            issues.append(Issue("error", "extension_band",
                                f"{100 * M['band_dark_fraction']:.1f} % of the extension band below L* {dark:.0f}"))
    else:
        issues.append(Issue("warning", "extension_band", "the camera does not see above the TV with this pose"))

    # --- image criteria (camera)
    if M["camera_mean_lstar"] < cfg.scenes.min_mean_lstar:
        issues.append(Issue("error", "camera_view", f"estimated mean L* {M['camera_mean_lstar']} < "
                            f"{cfg.scenes.min_mean_lstar:.0f}"))
    elif M["camera_mean_lstar"] < S["target_mean_lstar"]:
        issues.append(Issue("warning", "camera_view", f"estimated mean L* {M['camera_mean_lstar']} below the "
                            f"design target {S['target_mean_lstar']:.0f}"))
    if M["camera_dark_fraction"] > cfg.scenes.max_dark_fraction:
        issues.append(Issue("error", "camera_view", f"{100 * M['camera_dark_fraction']:.1f} % of the image below "
                            f"L* {dark:.0f} (max {100 * cfg.scenes.max_dark_fraction:.0f} %)"))
    for oid, share, med in _notable_dark_surfaces(r, shapes, threshold, S["notable_area_fraction"]):
        issues.append(Issue("error", f"camera_view:{oid}", f"rendered surface too dark: median L* {med:.0f} < "
                            f"{threshold:.0f} over {100 * share:.1f} % of the image"))
    back_ids = sorted({shapes[i].object_id for i in np.unique(r["index"][r["back"]])}) if r["back"].any() else []
    if back_ids:
        issues.append(Issue("warning", "camera_view", "planes seen from behind (invisible if rendered single-sided): "
                            + ", ".join(back_ids)))

    # --- TV view: rays from C through a grid of the active area
    n_u = max(8, int(round(cfg.hardware.tv.resolution_px[0] / (step_px * 4))))
    n_v = max(4, int(round(cfg.hardware.tv.resolution_px[1] / (step_px * 4))))
    rt = trace(scene, shapes, C, tv_rays(C, cfg, n_u, n_v))
    Lt = rt["lstar"]
    M["tv_mean_lstar"] = round(float(Lt.mean()), 1)
    M["tv_min_lstar"] = round(float(Lt.min()), 1)
    M["tv_dark_fraction"] = round(float((Lt < dark).mean()), 4)
    M["tv_object_coverage"] = round(float(rt["hit"].mean()), 3)
    if M["tv_mean_lstar"] < cfg.scenes.min_mean_lstar:
        issues.append(Issue("error", "tv_view", f"estimated mean L* on the TV {M['tv_mean_lstar']} < "
                            f"{cfg.scenes.min_mean_lstar:.0f}"))
    elif M["tv_mean_lstar"] < S["target_mean_lstar"]:
        issues.append(Issue("warning", "tv_view", f"estimated mean L* on the TV {M['tv_mean_lstar']} below the "
                            f"design target {S['target_mean_lstar']:.0f}"))
    if M["tv_dark_fraction"] > cfg.scenes.max_dark_fraction:
        issues.append(Issue("error", "tv_view", f"{100 * M['tv_dark_fraction']:.1f} % of the TV image below "
                            f"L* {dark:.0f}"))
    for oid, share, med in _notable_dark_surfaces(rt, shapes, threshold, S["notable_area_fraction"]):
        issues.append(Issue("error", f"tv_view:{oid}", f"rendered surface too dark: median L* {med:.0f} < "
                            f"{threshold:.0f} over {100 * share:.1f} % of the TV image"))

    # --- gltf slots: share of each view (a prop outside the camera field never appears in the video)
    slot_of = np.array([sh.slot or "" for sh in shapes] + [""])
    cam_slot = slot_of[np.where(r["index"] >= 0, r["index"], len(shapes))]
    tv_slot = slot_of[np.where(rt["index"] >= 0, rt["index"], len(shapes))]
    M["slot_camera_share"] = {}
    M["slot_tv_share"] = {}
    for sl in sorted({sh.slot for sh in shapes if sh.slot}):
        cam_share = float((cam_slot == sl).mean())
        tv_share = float((tv_slot == sl).mean())
        M["slot_camera_share"][sl] = round(cam_share, 4)
        M["slot_tv_share"][sl] = round(tv_share, 4)
        if cam_share == 0 and tv_share == 0:
            issues.append(Issue("warning", f"objects:{sl}", "gltf slot visible in neither view: do not generate it"))
        elif cam_share == 0:
            issues.append(Issue("info", f"objects:{sl}", "gltf slot only on the TV, outside the camera field "
                                "(never in the video): low priority"))

    # --- seam: projected top edge of the active area, band of +/- margin
    margin = S["seam_margin_px"]
    xs = np.linspace(-w_tv / 2, w_tv / 2, 400)
    uvc = project(np.stack([xs, np.full_like(xs, h_tv / 2), np.zeros_like(xs)], axis=1), K, R, t)
    uc, vc = uvc[:, 0], uvc[:, 1]
    inside = (uc >= 0) & (uc <= width - 1)
    if inside.sum() >= 2 and 0 <= vc[inside].mean() <= height - 1:
        cols = np.arange(step_px / 2, width, step_px)
        order = np.argsort(uc[inside])
        v_col = np.interp(cols, uc[inside][order], vc[inside][order])
        M["seam_v_px"] = round(float(v_col.mean()), 1)
        offsets = np.linspace(-margin, margin, 7)
        UU = np.repeat(cols, offsets.size)
        VV = (v_col[:, None] + offsets[None, :]).ravel()
        Lc = trace(scene, shapes, C, camera_rays(K, R, UU, VV))["lstar"].reshape(cols.size, offsets.size)
        spread = Lc.max(axis=1) - Lc.min(axis=1)
        M["seam_delta_lstar_p95"] = round(float(np.percentile(spread, 95)), 1)
        M["seam_mean_lstar"] = round(float(Lc.mean()), 1)
        if M["seam_delta_lstar_p95"] > S["seam_max_delta_lstar"]:
            issues.append(Issue("warning", "seam", f"contrasted area on the seam (delta L* "
                                f"{M['seam_delta_lstar_p95']} over +/-{margin:.0f} px)"))
        # caption area (around the head and shoulders, upper centre): central half of the columns, from half way
        # between the image top and the head top (or the seam, if higher) down to the shoulder line
        v0 = float(v_col.mean())
        a = cfg.setup_assumptions.model_dump()
        a.update(assumptions or {})
        y_head = a["head_top_height_m"] + floor_y(cfg)
        z_presenter = C[2] - a["camera_to_presenter_m"]
        head, shoulders = project(np.array([[0.0, y_head, z_presenter],
                                            [0.0, y_head - S["head_top_to_shoulders_m"], z_presenter]]), K, R, t)
        M["head_top_v_px"] = round(float(head[1]), 1)
        M["shoulders_v_px"] = round(float(shoulders[1]), 1)
        v_top = min(float(head[1]), v0) / 2
        sel = ((np.abs(U.ravel() - (width - 1) / 2) <= width / 4) & (V.ravel() >= v_top)
               & (V.ravel() <= float(shoulders[1])))
        if sel.any():
            M["head_zone_std_lstar"] = round(float(L[sel].std()), 1)
            if M["head_zone_std_lstar"] > S["head_zone_max_std_lstar"]:
                issues.append(Issue("warning", "head_zone",
                                    f"busy area around the head and shoulders (L* std {M['head_zone_std_lstar']}): "
                                    "TikTok captions will be less readable"))
    else:
        issues.append(Issue("warning", "seam", "the seam is not in the image with this pose"))

    # --- content height above the TV, nothing in front of the panel
    if shapes:
        y_max = max(float(shape_bounds(s)[1][1]) for s in shapes)
        M["content_y_max_m"] = round(y_max, 2)
        light_bg = all(lstar_hex(scene["background"][k]) >= threshold
                       for k in ("top", "bottom") if is_hex(scene["background"].get(k)))
        if y_max < h_tv / 2 + S["min_content_above_tv_m"] and not light_bg:
            issues.append(Issue("warning", "objects",
                                f"no object reaches {S['min_content_above_tv_m']} m above the TV"))
        z_max = max(float(shape_bounds(s)[1][2]) for s in shapes)
        M["backdrop_z_max_m"] = round(z_max, 3)
        if z_max > 1e-9:
            issues.append(Issue("error", "objects", f"an object sticks out in front of the panel "
                                f"(Z max = {z_max:.3f} m > 0)"))
    M["primitive_count"] = len(shapes)
    if len(shapes) > S["max_primitives"]:
        issues.append(Issue("warning", "objects", f"{len(shapes)} primitives (> {S['max_primitives']:.0f})"))
    return issues, M


def check_lighting(scene: dict[str, Any], cfg: Config,
                   thresholds: Optional[dict[str, float]] = None) -> tuple[list[Issue], dict[str, Any]]:
    """Colour temperature, consistency between key_light and the strongest directional light, ring light side."""
    S = thresholds or check_thresholds(cfg)
    issues: list[Issue] = []
    M: dict[str, Any] = {}
    kl = scene["key_light"]
    tk = float(kl["color_temperature_k"])
    if not S["min_color_temperature_k"] <= tk <= S["max_color_temperature_k"]:
        issues.append(Issue("warning", "key_light.color_temperature_k",
                            f"{tk:.0f} K outside {S['min_color_temperature_k']:.0f}-"
                            f"{S['max_color_temperature_k']:.0f} K"))
    a = np.asarray(kl["direction"], dtype=np.float64)
    a = a / np.linalg.norm(a)
    M["ring_light_side"] = "left" if a[0] < -0.1 else "right" if a[0] > 0.1 else "centre"
    M["key_light_azimuth_deg"] = round(math.degrees(math.atan2(a[0], a[2])), 1)
    M["key_light_elevation_deg"] = round(math.degrees(math.asin(max(-1.0, min(1.0, a[1])))), 1)
    dirs = [li for li in scene.get("lights", []) if li.get("type") == "directional"]
    if dirs:
        strongest = max(dirs, key=lambda li: li["intensity"])
        b = -np.asarray(strongest["direction"], dtype=np.float64)
        cos = float(a @ b / np.linalg.norm(b))
        angle = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        M["key_light_angle_deg"] = round(angle, 1)
        if angle > S["max_key_light_angle_deg"]:
            issues.append(Issue("warning", "key_light.direction",
                                f"{angle:.0f} deg away from the strongest directional light (it points towards "
                                "the source; a light's direction is where it travels)"))
    else:
        issues.append(Issue("warning", "lights", "no directional light: key_light cannot be cross-checked"))
    return issues, M


# ---------------------------------------------------------------------------
# Preview images (estimate, for a quick look without a browser)
# ---------------------------------------------------------------------------

def render_preview(scene: dict[str, Any], cfg: Config, view: str = "camera", width: int = 270,
                   assumptions: Optional[dict[str, float]] = None, overlays: bool = True) -> np.ndarray:
    """RGB uint8 image of the estimated camera view (9:16) or TV view (16:9), `width` pixels wide.
    Camera overlays: seam (red), head top (white), table edge (grey)."""
    shapes = flatten_shapes(scene.get("objects") or [])
    K, R, t, C = assumed_pose(cfg, assumptions)
    cw, ch = cfg.hardware.camera.resolution_px
    if view == "camera":
        scale = cw / width
        height = int(round(ch / scale))
        u = (np.arange(width) + 0.5) * scale - 0.5
        v = (np.arange(height) + 0.5) * scale - 0.5
        U, V = np.meshgrid(u, v)
        D = camera_rays(K, R, U.ravel(), V.ravel())
    elif view == "tv":
        tw, th = cfg.hardware.tv.resolution_px
        height = int(round(width * th / tw))
        D = tv_rays(C, cfg, width, height)
    else:
        raise ValueError(f"unknown view: {view!r}")
    r = trace(scene, shapes, C, D)
    img = (linear_to_srgb(r["rgb_lin"]).reshape(height, width, 3) * 255 + 0.5).astype(np.uint8)
    if view == "camera" and overlays:
        a = cfg.setup_assumptions.model_dump()
        a.update(assumptions or {})
        w_tv, h_tv = cfg.hardware.tv.active_area_m
        lines = [
            ([-w_tv / 2, h_tv / 2, 0.0], [w_tv / 2, h_tv / 2, 0.0], (220, 40, 40)),
            ([-0.1, a["head_top_height_m"] + floor_y(cfg), C[2] - a["camera_to_presenter_m"]],
             [0.1, a["head_top_height_m"] + floor_y(cfg), C[2] - a["camera_to_presenter_m"]], (255, 255, 255)),
            ([-1.0, a["table_height_m"] + floor_y(cfg), C[2] - a["camera_to_table_m"]],
             [1.0, a["table_height_m"] + floor_y(cfg), C[2] - a["camera_to_table_m"]], (90, 90, 90)),
        ]
        for p0, p1, col in lines:
            uv = project(np.array([p0, p1]), K, R, t) / scale
            xs = np.clip(np.round(np.linspace(uv[0, 0], uv[1, 0], 2 * width)).astype(int), 0, width - 1)
            ys = np.round(np.linspace(uv[0, 1], uv[1, 1], 2 * width)).astype(int)
            ok = (ys >= 0) & (ys < height)
            img[ys[ok], xs[ok]] = col
    return img


# ---------------------------------------------------------------------------
# Whole scene
# ---------------------------------------------------------------------------

def check_scene(path: str | Path, cfg: Config, step_px: float = 6.0,
                assumptions: Optional[dict[str, float]] = None,
                thresholds: Optional[dict[str, float]] = None) -> SceneReport:
    """Full check of one scene.json file."""
    path = Path(path)
    try:
        scene = load_scene(path)
    except (OSError, json.JSONDecodeError) as e:
        return SceneReport(path.parent.name, str(path), [Issue("error", "", f"cannot read: {e}")])
    rep = SceneReport(str(scene.get("id", path.parent.name)) if isinstance(scene, dict) else path.parent.name,
                      str(path))
    rep.issues += validate_structure(scene, path.parent)
    if not rep.ok:
        return rep
    ci, lstars = check_colors(scene, cfg)
    rep.issues += ci
    rep.metrics["color_lstar"] = lstars
    rep.metrics["min_lstar_threshold"] = scene_min_lstar(scene, cfg)
    li, lm = check_lighting(scene, cfg, thresholds)
    rep.issues += li
    rep.metrics.update(lm)
    vi, vm = analyze_views(scene, cfg, step_px, assumptions, thresholds)
    rep.issues += vi
    rep.metrics.update(vm)
    return rep


def check_all(cfg: Config, ids: Optional[list[str]] = None, step_px: float = 6.0,
              assumptions: Optional[dict[str, float]] = None,
              thresholds: Optional[dict[str, float]] = None) -> list[SceneReport]:
    """Checks every scene (or those in `ids`) and that scene ids are unique."""
    paths = list_scenes(cfg)
    if ids:
        paths = [p for p in paths if p.parent.name in ids]
    reports = [check_scene(p, cfg, step_px, assumptions, thresholds) for p in paths]
    seen: dict[str, str] = {}
    for r in reports:
        if r.id in seen:
            r.issues.append(Issue("error", "id", f"duplicate scene id (also in {seen[r.id]})"))
        seen[r.id] = r.file
    return reports


def format_report(r: SceneReport, detail: bool = False) -> str:
    state = "OK  " if r.ok else "FAIL"
    m = r.metrics
    lines = [f"[{state}] {r.id}"]
    if "camera_mean_lstar" in m:
        lines.append(
            f"    camera: mean L* {m['camera_mean_lstar']}, min {m['camera_min_lstar']}, "
            f"dark {100 * m['camera_dark_fraction']:.2f} %  |  TV: mean L* {m['tv_mean_lstar']}, "
            f"dark {100 * m['tv_dark_fraction']:.2f} %")
        lines.append(
            f"    extension: {100 * m.get('band_image_fraction', 0):.0f} % of the image, "
            f"{100 * m.get('band_object_coverage', 0):.0f} % covered by objects, min L* {m.get('band_min_lstar', '-')}"
            f"  |  seam delta L* {m.get('seam_delta_lstar_p95', '-')}  |  head zone std "
            f"{m.get('head_zone_std_lstar', '-')}  |  {m.get('primitive_count', 0)} primitives"
            f"  |  ring light {m.get('ring_light_side', '-')}")
    if detail and m.get("color_lstar"):
        darkest = min(m["color_lstar"].items(), key=lambda kv: kv[1])
        lines.append(f"    darkest colour: {darkest[0]} (L* {darkest[1]}), threshold {m.get('min_lstar_threshold')}")
    for i in r.issues:
        lines.append(f"    {i.level.upper():<8} {i.path}: {i.message}")
    return "\n".join(lines)


def _utf8_output() -> None:
    """Windows console (cp1252): force UTF-8 so that any character prints."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Checks the studio scenes (structure, luminance, extension band).")
    p.add_argument("ids", nargs="*", help="scene ids (all by default)")
    p.add_argument("--config", help="configuration file (default: config/studio.yaml)")
    p.add_argument("--step-px", type=float, default=6.0, help="ray sampling step in camera pixels")
    p.add_argument("--gap", type=float, help="presenter -> screen distance (m), overrides setup_assumptions")
    p.add_argument("--camera-height", type=float, help="camera height above the floor (m)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument("--detail", action="store_true", help="show the darkest colour of each scene")
    p.add_argument("--preview", metavar="DIR", help="also write estimated camera / TV view PNGs to DIR")
    args = p.parse_args(argv)
    _utf8_output()
    cfg = load_config(args.config)
    assumptions: dict[str, float] = {}
    if args.gap is not None:
        assumptions["presenter_to_screen_m"] = args.gap
    if args.camera_height is not None:
        assumptions["camera_height_m"] = args.camera_height
    reports = check_all(cfg, args.ids or None, args.step_px, assumptions or None)
    if not reports:
        print("No scene found.", file=sys.stderr)
        return 1
    if args.preview:
        from studio.image_io import write_image
        out = Path(args.preview)
        for path in list_scenes(cfg):
            if args.ids and path.parent.name not in args.ids:
                continue
            scene = load_scene(path)
            try:
                write_image(out / f"{path.parent.name}-camera.png",
                            render_preview(scene, cfg, "camera", 360, assumptions or None))
                write_image(out / f"{path.parent.name}-tv.png", render_preview(scene, cfg, "tv", 640,
                                                                               assumptions or None))
            except (KeyError, TypeError, ValueError) as e:
                print(f"preview failed for {path.parent.name}: {e}", file=sys.stderr)
    if args.json:
        print(json.dumps([{"id": r.id, "file": r.file, "ok": r.ok, "metrics": r.metrics,
                           "issues": [asdict(i) for i in r.issues]} for r in reports], indent=1, ensure_ascii=False))
    else:
        for r in reports:
            print(format_report(r, args.detail))
        n_fail = sum(not r.ok for r in reports)
        print(f"\n{len(reports)} scene(s), {n_fail} failing.")
    return 0 if all(r.ok for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
