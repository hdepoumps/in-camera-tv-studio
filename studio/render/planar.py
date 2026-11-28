"""Python reference render engine (vectorised numpy ray casting).

Reference of the three.js engine (`web/src/shared/`) for simple scenes, same conventions (ARCHITECTURE.md §1):

- "camera" view: pinhole without distortion, ray d = Rᵀ·K⁻¹·[x, y, 1] from C = −Rᵀt.
- "tv" view: TV pixel (u, v) shows the scene seen from C through the panel point (X, Y, 0), with
  X = (u − (W−1)/2)·pitch_x and Y = ((H−1)/2 − v)·pitch_y (the width × height grid always covers the active area).
- In both views d = A·[u, v, 1] is linear in the pixel: the engine only needs (A, C).
- Rendered depth: z in the camera frame (metres); background = `render.infinite_depth_m`.
- Gradient background: s = clamp((elevation_deg + 30) / 60, 0, 1), elevation = asin(d_y) of the unit ray in the
  TV frame, colour = mix(bottom, top, s) in encoded sRGB. Colour background: `top`.

Supported objects (scene format of `web/src/shared/scene-types.ts`):
- `plane`, `image` (bilinear texture, alpha channel honoured), `box` (the face hit by the ray), `sphere`,
  `cylinder` (`radius` = bottom, `radius_top` = top: truncated cone, caps included), all with any rotation;
- `group`: composed transforms; children without a material inherit the group's material;
- `gltf`: always rendered as its `fallback` (expressed in the gltf's local frame, inheriting its material);
- `text`: only its background rectangle is drawn, when `background` is set (width 0.6·h·n + h, height 1.4·h for
  n characters of letter height h); the glyphs themselves are not drawn.
Unknown object types are skipped with a warning. An object without a material is grey `DEFAULT_COLOR`.
Faces are rendered on both sides. Rotation: three.js Euler order 'XYZ' (R = Rx·Ry·Rz). Textures on boxes,
spheres and cylinders are ignored (plain colour). The per-object `blur` flag is ignored (depth blur applies to all).

Transparency: opaque objects first, then transparent ones (opacity < 1, images) from far to near, blended in
encoded sRGB (like the three.js canvas), with an alpha test of `ALPHA_TEST` for images; they write depth.

Lighting (`lit` true, the default) is an APPROXIMATION of three.js MeshStandardMaterial (r155+, physically based
light units), diffuse term only, no shadows and no specular, computed in linear light:
    albedo/π · (Σ ambient + Σ hemisphere mix(ground, sky, 0.5 + 0.5·n_y) + Σ directional max(0, n·L)
                + Σ point max(0, n·L)/max(d², 0.01) · clamp(1 − (d/range)⁴)²) + emissive · emissive_intensity.
Use it for tests and simulation only. `lit` false: colour (× texture) as is.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np

from studio.contracts import CameraModel, Config, TVPose
from studio.image_io import linear_to_srgb, srgb_to_linear

log = logging.getLogger(__name__)

View = Literal["tv", "camera"]

ALPHA_TEST = 0.01          # image alpha test (same as the three.js engine)
DEFAULT_COLOR = "#a8a8a8"  # colour of an object without a material
_RAY_EPS = 1e-6            # minimum distance along the ray (avoids self-intersection at the origin)
_PRIMITIVES = ("plane", "image", "box", "sphere", "cylinder")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def hex_to_rgb(color: str) -> np.ndarray:
    """'#rrggbb' or '#rgb' -> encoded sRGB float32 (3,) in [0, 1]."""
    h = str(color).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"Invalid hex colour: {color!r}")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def euler_xyz_matrix(rotation_deg: Optional[list[float]]) -> np.ndarray:
    """Euler XYZ angles in degrees, three.js convention (order 'XYZ'): R = Rx · Ry · Rz."""
    if not rotation_deg:
        return np.eye(3)
    ax, ay, az = (math.radians(float(a)) for a in rotation_deg)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


def ray_matrix(view: View, camera: CameraModel, pose: TVPose, cfg: Config,
               width: Optional[int] = None, height: Optional[int] = None,
               margin_px: int = 0) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return (A, C, width, height): the ray of pixel (u, v) is C + s·A·[u, v, 1] (TV frame).

    Camera view: K is rescaled when (width, height) differs from the model size (OpenCV pixel convention:
    c' = (c + 0.5)·scale − 0.5). TV view: the inner (width − 2·margin) × (height − 2·margin) grid covers the whole
    active area; `margin_px` extra pixels on every side (guard band, same pitch) see the scene beyond the panel
    edges: output pixel (u, v) is TV pixel (u − margin, v − margin). Default size: TV resolution + 2·margin.
    """
    R = pose.R()
    C = pose.camera_center_tv()
    if view == "camera":
        W = int(width or camera.width)
        H = int(height or camera.height)
        K = camera.K_np().copy()
        sx, sy = W / camera.width, H / camera.height
        K[0, 0] *= sx
        K[0, 1] *= sx
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 1] *= sy
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        A = R.T @ np.linalg.inv(K)
    elif view == "tv":
        tv = cfg.hardware.tv
        m = int(margin_px)
        W = int(width or tv.resolution_px[0] + 2 * m)
        H = int(height or tv.resolution_px[1] + 2 * m)
        Wi, Hi = W - 2 * m, H - 2 * m
        px, py = tv.active_area_m[0] / Wi, tv.active_area_m[1] / Hi
        A = np.array([[px, 0.0, -((Wi - 1) / 2 + m) * px - C[0]],
                      [0.0, -py, ((Hi - 1) / 2 + m) * py - C[1]],
                      [0.0, 0.0, -C[2]]])
    else:
        raise ValueError(f"Unknown view: {view!r}")
    return A, C, W, H


# ---------------------------------------------------------------------------
# Flattened scene
# ---------------------------------------------------------------------------

@dataclass
class _Lights:
    ambient: np.ndarray                                   # (3,) linear
    hemispheres: list[tuple[np.ndarray, np.ndarray]]      # (sky, ground) linear × intensity
    directionals: list[tuple[np.ndarray, np.ndarray]]     # (unit L towards the source, colour × intensity)
    points: list[tuple[np.ndarray, np.ndarray, float]]    # (position, colour × intensity, range)


@dataclass
class _Primitive:
    obj: dict[str, Any]
    R: np.ndarray       # local -> world (3x3)
    T: np.ndarray       # centre in the world frame (3,)
    type: str
    material: dict[str, Any] = field(default_factory=dict)


def _flatten(objects: list[dict[str, Any]], R_parent: np.ndarray, T_parent: np.ndarray,
             out: list[_Primitive], parent_material: Optional[dict[str, Any]] = None) -> None:
    for obj in objects or []:
        mat = obj.get("material") or parent_material
        R_loc = euler_xyz_matrix(obj.get("rotation_deg"))
        pos = np.asarray(obj.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
        R = R_parent @ R_loc
        T = R_parent @ pos + T_parent
        kind = obj.get("type")
        if kind == "group":
            _flatten(obj.get("children", []), R, T, out, mat)
        elif kind == "gltf":
            fb = obj.get("fallback")
            if fb is None:
                continue
            _flatten(fb if isinstance(fb, list) else [fb], R, T, out, mat)
        elif kind in _PRIMITIVES:
            m = dict(mat or {})
            if kind == "image":
                m.pop("texture", None)   # the image itself is the texture
            else:
                m.setdefault("color", DEFAULT_COLOR)
            out.append(_Primitive(obj=obj, R=R, T=T, type=kind, material=m))
        elif kind == "text":
            if obj.get("background"):
                # Approximation: background rectangle only.
                h = float(obj["letter_height"])
                w = 0.6 * h * len(str(obj.get("text", ""))) + h
                rect = dict(obj, type="plane", size=[w, h * 1.4])
                m = dict(mat or {})
                m.pop("texture", None)
                m["color"] = obj["background"]
                out.append(_Primitive(obj=rect, R=R, T=T, type="plane", material=m))
        else:
            log.warning("Object type %r skipped by the planar engine (%s)", kind, obj.get("id"))


def _lights(scene: dict[str, Any]) -> _Lights:
    amb = np.zeros(3, dtype=np.float32)
    hemi, dirs, points = [], [], []
    for light in scene.get("lights", []) or []:
        intensity = float(light.get("intensity", 1.0))
        c = srgb_to_linear(hex_to_rgb(light.get("color", "#ffffff"))) * intensity
        kind = light.get("type")
        if kind == "ambient":
            amb = amb + c
        elif kind == "hemisphere":
            ground = srgb_to_linear(hex_to_rgb(light.get("ground_color", light.get("color", "#ffffff"))))
            hemi.append((c, ground * intensity))
        elif kind == "directional":
            d = np.asarray(light.get("direction", [0.0, -1.0, 0.0]), dtype=np.float64)
            n = np.linalg.norm(d)
            if n > 0:
                dirs.append(((-d / n).astype(np.float32), c))   # `direction` = where the light travels TO
        elif kind == "point":
            points.append((np.asarray(light.get("position", [0, 0, 0]), dtype=np.float32), c,
                           float(light.get("range", 0.0) or 0.0)))
    return _Lights(amb.astype(np.float32), hemi, dirs, points)


# ---------------------------------------------------------------------------
# Textures
# ---------------------------------------------------------------------------

_texture_cache: dict[str, tuple[np.ndarray, Optional[np.ndarray]]] = {}


def _load_texture(src: Any, folder: Optional[Path]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """sRGB texture float32 (H, W, 3) and alpha (H, W) or None. `src`: path (relative to `folder`) or ndarray (RGB/RGBA)."""
    key = None
    if isinstance(src, np.ndarray):
        img = src
    else:
        path = Path(src)
        if not path.is_absolute() and folder is not None:
            path = Path(folder) / path
        key = str(path.resolve())
        if key in _texture_cache:
            return _texture_cache[key]
        if not path.exists():
            raise FileNotFoundError(f"Unreadable texture: {path}")
        data = np.fromfile(str(path), dtype=np.uint8)   # non-ASCII paths on Windows
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Unreadable texture: {path}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.dtype == np.uint8:
        f = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        f = img.astype(np.float32) / 65535.0
    else:
        f = img.astype(np.float32)
    if f.ndim == 2:
        f = np.repeat(f[..., None], 3, axis=2)
    rgb = np.ascontiguousarray(f[..., :3])
    alpha = np.ascontiguousarray(f[..., 3]) if f.shape[2] == 4 else None
    if key is not None:
        _texture_cache[key] = (rgb, alpha)
    return rgb, alpha


def _sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray, wrap: bool) -> np.ndarray:
    """Bilinear sampling; (u, v) in [0, 1], v = 0 at the top of the image. Texel k is centred at (k + 0.5)/N."""
    Ht, Wt = tex.shape[:2]
    mx = (u * Wt - 0.5).astype(np.float32)
    my = (v * Ht - 0.5).astype(np.float32)
    border = cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE
    return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=border)


# ---------------------------------------------------------------------------
# Intersections in the primitive's local frame. o: (3,); d: tuple of 3 arrays (h, w).
# They return (s, hit, local normal (3 arrays), uv or None).
# ---------------------------------------------------------------------------

def _hit_plane(o, d, w, h):
    dz = d[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -o[2] / dz
    x = o[0] + s * d[0]
    y = o[1] + s * d[1]
    hit = np.isfinite(s) & (s > _RAY_EPS) & (np.abs(x) <= w / 2) & (np.abs(y) <= h / 2)
    sgn = -np.sign(dz)          # normal facing the viewer (double-sided)
    zero = np.zeros_like(dz)
    return s, hit, (zero, zero, sgn), (x / w + 0.5, 0.5 - y / h)


def _hit_box(o, d, size):
    t_min = np.full(d[0].shape, -np.inf, dtype=np.float32)
    t_max = np.full(d[0].shape, np.inf, dtype=np.float32)
    axis = np.zeros(d[0].shape, dtype=np.int8)
    for i in range(3):
        half = size[i] / 2
        di = d[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / di
            t1 = (-half - o[i]) * inv
            t2 = (half - o[i]) * inv
        parallel = di == 0
        inside = abs(o[i]) <= half
        t1 = np.where(parallel, -np.inf if inside else np.inf, t1)
        t2 = np.where(parallel, np.inf if inside else -np.inf, t2)
        tn = np.minimum(t1, t2)
        tf = np.maximum(t1, t2)
        axis = np.where(tn > t_min, np.int8(i), axis)
        t_min = np.maximum(t_min, tn)
        t_max = np.minimum(t_max, tf)
    hit = (t_min <= t_max) & (t_min > _RAY_EPS) & np.isfinite(t_min)
    n = tuple(np.where(axis == i, -np.sign(d[i]), 0.0).astype(np.float32) for i in range(3))
    return t_min, hit, n, None


def _hit_sphere(o, d, r):
    a = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
    b = 2 * (o[0] * d[0] + o[1] * d[1] + o[2] * d[2])
    c = float(o @ o) - r * r
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore"):
        root = np.sqrt(np.maximum(disc, 0))
        s1 = (-b - root) / (2 * a)
        s2 = (-b + root) / (2 * a)
    s = np.where(s1 > _RAY_EPS, s1, s2)
    hit = (disc >= 0) & (s > _RAY_EPS)
    p = [o[i] + s * d[i] for i in range(3)]
    return s, hit, tuple(pi / r for pi in p), None


def _hit_cylinder(o, d, r_bottom, r_top, h):
    """Truncated cone around the local Y axis, y in [−h/2, h/2], radius r(y) = m + k·y (caps included)."""
    k = (r_top - r_bottom) / h
    m = (r_bottom + r_top) / 2
    a = d[0] ** 2 + d[2] ** 2 - k * k * d[1] ** 2
    mo = m + k * o[1]
    b = 2 * (o[0] * d[0] + o[2] * d[2] - k * mo * d[1])
    c = o[0] ** 2 + o[2] ** 2 - mo * mo
    disc = b * b - 4 * a * c
    best = np.full(d[0].shape, np.inf, dtype=np.float32)
    nx = np.zeros_like(best)
    ny = np.zeros_like(best)
    nz = np.zeros_like(best)
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.maximum(disc, 0))
        for sgn in (-1.0, 1.0):
            s = (-b + sgn * root) / (2 * a)
            y = o[1] + s * d[1]
            ok = (disc >= 0) & np.isfinite(s) & (s > _RAY_EPS) & (np.abs(y) <= h / 2) & ((m + k * y) >= 0)
            ok &= s < best
            x = o[0] + s * d[0]
            z = o[2] + s * d[2]
            gx, gy, gz = x, -k * (m + k * y), z
            norm = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
            best = np.where(ok, s, best)
            nx = np.where(ok, gx / norm, nx)
            ny = np.where(ok, gy / norm, ny)
            nz = np.where(ok, gz / norm, nz)
        for yc, rc, sense in ((h / 2, r_top, 1.0), (-h / 2, r_bottom, -1.0)):
            s = (yc - o[1]) / d[1]
            x = o[0] + s * d[0]
            z = o[2] + s * d[2]
            ok = np.isfinite(s) & (s > _RAY_EPS) & (x * x + z * z <= rc * rc) & (s < best)
            best = np.where(ok, s, best)
            nx = np.where(ok, 0.0, nx)
            ny = np.where(ok, sense, ny)
            nz = np.where(ok, 0.0, nz)
    hit = np.isfinite(best)
    dot = nx * d[0] + ny * d[1] + nz * d[2]
    flip = np.where(dot > 0, -1.0, 1.0).astype(np.float32)   # normal facing the viewer (double-sided)
    return best, hit, (nx * flip, ny * flip, nz * flip), None


def _local_corners(p: _Primitive) -> np.ndarray:
    o = p.obj
    if p.type in ("plane", "image"):
        w, h = o["size"]
        e = np.array([w / 2, h / 2, 0.0])
    elif p.type == "box":
        e = np.asarray(o["size"], dtype=np.float64) / 2
    elif p.type == "sphere":
        e = np.full(3, float(o["radius"]))
    else:  # cylinder
        r = max(float(o["radius"]), float(o.get("radius_top", o["radius"])))
        e = np.array([r, float(o["height"]) / 2, r])
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    return signs * e


def _pixel_bbox(p: _Primitive, A_inv: np.ndarray, C: np.ndarray, W: int, H: int) -> Optional[tuple[int, int, int, int]]:
    """Pixel rectangle (x0, y0, x1, y1) covering the object's projection; None = not visible.

    Valid when every corner is on the visible side (w > 0): the projection of a convex body lies in the hull of its
    projected corners. Otherwise the whole image is returned.
    """
    corners = (p.R @ _local_corners(p).T).T + p.T
    q = A_inv @ (corners - C).T    # (3, 8): [u·w, v·w, w]
    w = q[2]
    if np.all(w <= 0):
        return None
    if np.any(w <= 1e-9):
        return (0, 0, W, H)
    u, v = q[0] / w, q[1] / w
    x0 = max(0, int(math.floor(u.min())) - 1)
    x1 = min(W, int(math.ceil(u.max())) + 2)
    y0 = max(0, int(math.floor(v.min())) - 1)
    y1 = min(H, int(math.ceil(v.max())) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Shading
# ---------------------------------------------------------------------------

def _shade(base_srgb: np.ndarray, mat: dict[str, Any], n_world: Optional[np.ndarray], p_world: Optional[np.ndarray],
           lights: _Lights) -> np.ndarray:
    """base_srgb (N, 3) -> encoded sRGB (N, 3). Approximate Lambert, see the module docstring."""
    if not mat.get("lit", True) or n_world is None:
        return np.clip(base_srgb, 0, 1)
    albedo = srgb_to_linear(base_srgb)
    E = np.broadcast_to(lights.ambient, albedo.shape).astype(np.float32).copy()
    for sky, ground in lights.hemispheres:
        weight = (0.5 * n_world[:, 1] + 0.5)[:, None]
        E += ground + (sky - ground) * weight
    for L, c in lights.directionals:
        E += c * np.maximum(0.0, n_world @ L)[:, None]
    for pos, c, rng in lights.points:
        vec = pos - p_world
        dist2 = np.maximum(np.sum(vec * vec, axis=1), 1e-12)
        ndl = np.maximum(0.0, np.sum(n_world * vec, axis=1) / np.sqrt(dist2))
        att = 1.0 / np.maximum(dist2, 0.01)
        if rng > 0:
            att = att * np.clip(1 - (dist2 / rng ** 2) ** 2, 0, 1) ** 2
        E += c * (ndl * att)[:, None]
    lin = albedo * E / np.float32(math.pi)       # three.js BRDF_Lambert: albedo / π
    if mat.get("emissive"):
        lin = lin + srgb_to_linear(hex_to_rgb(mat["emissive"])) * float(mat.get("emissive_intensity", 1.0))
    return np.clip(linear_to_srgb(lin), 0, 1)


def background_color(scene: dict[str, Any], cfg: Config, dx, dy, dz) -> np.ndarray:
    """Background colour (encoded sRGB, (..., 3)) for TV-frame ray directions (dx, dy, dz) (not necessarily unit)."""
    bg = scene.get("background") or {}
    top = hex_to_rgb(bg["top"]) if bg.get("top") else np.asarray(cfg.patterns.neutral_background, dtype=np.float32)
    if bg.get("type", "color") == "gradient":
        bottom = hex_to_rgb(bg["bottom"]) if bg.get("bottom") else top
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        elevation = np.degrees(np.arcsin(np.clip(dy / norm, -1, 1)))
        s = np.clip((elevation + 30.0) / 60.0, 0, 1)[..., None]
        return (bottom + (top - bottom) * s).astype(np.float32)
    return np.broadcast_to(top, np.shape(dx) + (3,)).astype(np.float32).copy()


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render_planar_scene(scene: dict[str, Any], camera: CameraModel, pose: TVPose, view: View, cfg: Config,
                        width: Optional[int] = None, height: Optional[int] = None, *,
                        folder: Optional[str | Path] = None, margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Render `scene` (scene.json dict) in the requested view.

    Returns (rgb float32 (H, W, 3) encoded sRGB in [0, 1], depth float32 (H, W) = camera z in metres).
    Default size: camera model size (camera view) or TV resolution (TV view).
    `folder`: scene folder (relative texture paths). A texture / image `src` may also be an ndarray.
    `margin_px` (TV view): guard band around the active area, see `ray_matrix`.
    """
    A, C, W, H = ray_matrix(view, camera, pose, cfg, width, height, margin_px if view == "tv" else 0)
    R = pose.R()
    q = R[2] @ A                      # camera z of the direction vector: dz_cam = q · [u, v, 1]
    A_inv = np.linalg.inv(A)
    folder_p = Path(folder) if folder is not None else None

    u_all = np.arange(W, dtype=np.float32)
    v_all = np.arange(H, dtype=np.float32)

    def directions(x0, y0, x1, y1, M):
        u = u_all[None, x0:x1]
        v = v_all[y0:y1, None]
        return tuple((np.float32(M[i, 0]) * u + np.float32(M[i, 1]) * v + np.float32(M[i, 2])) for i in range(3))

    dx, dy, dz = directions(0, 0, W, H, A)
    rgb = background_color(scene, cfg, dx, dy, dz)
    del dx, dy, dz
    depth = np.full((H, W), cfg.render.infinite_depth_m, dtype=np.float32)

    prims: list[_Primitive] = []
    _flatten(scene.get("objects", []), np.eye(3), np.zeros(3), prims)
    lights = _lights(scene)

    def is_transparent(p: _Primitive) -> bool:
        return float(p.material.get("opacity", 1.0)) < 1.0 or p.type == "image"

    t_cam = pose.t()
    opaque = [p for p in prims if not is_transparent(p)]
    transparent = sorted((p for p in prims if is_transparent(p)),
                         key=lambda p: -float(R[2] @ p.T + t_cam[2]))      # far to near

    for p in opaque + transparent:
        bb = _pixel_bbox(p, A_inv, C, W, H)
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        B = p.R.T @ A                                  # direction in the local frame
        o = (p.R.T @ (C - p.T)).astype(np.float32)     # origin in the local frame
        d = directions(x0, y0, x1, y1, B)
        obj, mat = p.obj, p.material
        if p.type in ("plane", "image"):
            w, h = obj["size"]
            s, hit, n_loc, uv = _hit_plane(o, d, float(w), float(h))
        elif p.type == "box":
            s, hit, n_loc, uv = _hit_box(o, d, [float(v) for v in obj["size"]])
        elif p.type == "sphere":
            s, hit, n_loc, uv = _hit_sphere(o, d, float(obj["radius"]))
        else:
            r = float(obj["radius"])
            s, hit, n_loc, uv = _hit_cylinder(o, d, r, float(obj.get("radius_top", r)), float(obj["height"]))
        if not hit.any():
            continue

        # Base colour (× optional texture) and alpha.
        color = hex_to_rgb(mat.get("color", "#ffffff" if p.type == "image" else DEFAULT_COLOR))
        opacity = float(mat.get("opacity", 1.0))
        tex_src = obj.get("src") if p.type == "image" else mat.get("texture")
        tex_rgb = None
        alpha_px = None
        if tex_src is not None and uv is not None:
            try:
                tex, alpha = _load_texture(tex_src, folder_p)
            except FileNotFoundError as e:
                log.warning("%s", e)
                tex, alpha = None, None
            if tex is not None:
                rep = mat.get("repeat") or [1, 1]
                wrap = tuple(rep) != (1, 1)
                uu = uv[0] * float(rep[0])
                vv = uv[1] * float(rep[1])
                tex_rgb = _sample(tex, uu, vv, wrap)
                if alpha is not None and p.type == "image":
                    alpha_px = _sample(alpha, uu, vv, wrap) * np.float32(opacity)
                    hit &= alpha_px >= ALPHA_TEST
        if p.type == "image" and tex_rgb is None and "color" not in mat:
            color = hex_to_rgb(DEFAULT_COLOR)

        dz_cam = (np.float32(q[0]) * u_all[None, x0:x1] + np.float32(q[1]) * v_all[y0:y1, None] + np.float32(q[2]))
        z = s * dz_cam
        sub = depth[y0:y1, x0:x1]
        win = hit & (z > 0) & (z < sub)                # exact z-buffer
        if not win.any():
            continue
        sub[win] = z[win]

        base = tex_rgb[win] * color if tex_rgb is not None else np.broadcast_to(color, (int(win.sum()), 3))
        n_world = None
        p_world = None
        if mat.get("lit", True):
            nl = np.stack([n_loc[i][win] for i in range(3)], axis=1).astype(np.float32)
            n_world = nl @ p.R.T.astype(np.float32)
            if lights.points:
                sw = s[win][:, None]
                dw = np.stack([dd[win] for dd in directions(x0, y0, x1, y1, A)], axis=1)
                p_world = (C.astype(np.float32) + sw * dw).astype(np.float32)
        c = _shade(np.asarray(base, dtype=np.float32), mat, n_world, p_world, lights)
        zone = rgb[y0:y1, x0:x1]
        a = alpha_px[win][:, None] if alpha_px is not None else (np.float32(opacity) if opacity < 1 else None)
        if a is not None:
            c = c * a + zone[win] * (1 - a)            # blend in encoded sRGB (three.js canvas)
        zone[win] = c

    return rgb.astype(np.float32, copy=False), depth
