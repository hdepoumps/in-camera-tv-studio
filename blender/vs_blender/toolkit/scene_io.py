"""Scene setup, studio geometry, mesh building, saving and quick previews (runs inside Blender).

A scene build script starts with::

    from vs_blender.toolkit import scene_io
    cfg, out = scene_io.load_build_args()          # JSON config passed after "--" (see load_build_args)
    frame = scene_io.new_scene(cfg)                # metres, Standard view transform, frames 0..loop_frames-1

`frame` (a `StudioFrame`) gives the studio geometry in Blender axes (floor height, panel top edge, assumed camera
centre, seam calm band) so that builders can be placed relative to the TV.
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import WORLD_BACKGROUND_NODE, AUTHORED_STRENGTH, AUTHORED_COLOR

# Values used ONLY when a build script is run by hand without a config (Blender cannot read config/studio.yaml).
# They mirror config/studio.yaml for the reference rig; the studio always passes the real configuration.
HAND_RUN_DEFAULTS: dict[str, Any] = {
    "hardware": {
        "tv": {"active_area_m": [1.660, 0.934], "active_bottom_height_m": 0.53, "resolution_px": [3840, 2160]},
        "camera": {"resolution_px": [1080, 1920], "fps": 25, "focal_px_estimate": 3200.0},
    },
    "setup_assumptions": {"camera_height_m": 1.15, "camera_to_presenter_m": 2.0, "presenter_to_screen_m": 0.35},
    "animation": {"seam_calm_band_px": 60, "seam_max_motion_px_per_frame": 0.5},
    "scenes": {"min_lstar": 30.0, "max_dark_fraction": 0.01},
}

PREVIEW_CAMERA_NAME = "VS_PREVIEW_CAMERA"

_CURRENT: Optional["StudioFrame"] = None


# ---------------------------------------------------------------------------------------------------------------
# Configuration and studio geometry
# ---------------------------------------------------------------------------------------------------------------

def _get(d: dict, path: str, default: Any = None) -> Any:
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


@dataclass
class StudioFrame:
    """Studio geometry in Blender axes (metres) and loop settings, derived from the studio configuration."""
    tv_width_m: float
    tv_height_m: float
    active_bottom_m: float
    tv_resolution_px: tuple[int, int]
    camera_center: tuple[float, float, float]      # assumed camera centre (setup assumptions), Blender axes
    focal_px: float
    camera_resolution_px: tuple[int, int]
    loop_frames: int
    fps: float
    seam_calm_band_px: float
    seam_max_motion_px_per_frame: float
    min_lstar: float
    max_dark_fraction: float
    raw: dict = field(default_factory=dict, repr=False)
    scene: Any = field(default=None, repr=False)

    @property
    def floor_z(self) -> float:
        """Floor height z = Y_floor = -(active_bottom_height + h / 2)."""
        return -(self.active_bottom_m + self.tv_height_m / 2.0)

    @property
    def panel_top_z(self) -> float:
        return self.tv_height_m / 2.0

    @property
    def panel_bottom_z(self) -> float:
        return -self.tv_height_m / 2.0

    @property
    def tv_pitch_m(self) -> float:
        return self.tv_width_m / self.tv_resolution_px[0]

    def seam_edge(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """End points of the top edge of the active area (the seam line), Blender axes."""
        w = self.tv_width_m / 2.0
        return (-w, 0.0, self.panel_top_z), (w, 0.0, self.panel_top_z)

    def seam_band_half_angle_rad(self) -> float:
        """Half angular width of the seam calm band seen from the camera centre."""
        return math.atan(self.seam_calm_band_px / self.focal_px)

    def cycles_for_period(self, period_s: float) -> int:
        """Whole number of cycles per loop closest to a desired period (>= 1): keeps every motion periodic."""
        if period_s <= 0:
            return 1
        return max(1, int(round(self.loop_frames / (period_s * self.fps))))


def frame_from_config(cfg: Optional[dict] = None) -> StudioFrame:
    """Studio geometry from a configuration dict.

    Accepted shapes: the studio `Config` dumped to a dict (keys `hardware`, `setup_assumptions`, ...), or
    `{"config": <that dump>, "scene": <scene.json>}`; optional top-level `loop_frames` / `fps` override the scene's
    `blender` section. `None` uses `HAND_RUN_DEFAULTS` (with a warning).
    """
    if not cfg:
        warnings.warn("vs_blender.toolkit: no studio configuration given, using the hand-run defaults")
        cfg = {}
    conf = cfg.get("config", cfg) if isinstance(cfg.get("config"), dict) else cfg
    scene = cfg.get("scene") or {}
    blender_section = scene.get("blender") or {}

    def val(path: str) -> Any:
        v = _get(conf, path)
        return _get(HAND_RUN_DEFAULTS, path) if v is None else v

    tv_w, tv_h = (float(v) for v in val("hardware.tv.active_area_m"))
    bottom = float(val("hardware.tv.active_bottom_height_m"))
    cam_h = float(val("setup_assumptions.camera_height_m"))
    dist = float(val("setup_assumptions.camera_to_presenter_m")) + float(val("setup_assumptions.presenter_to_screen_m"))
    # Assumed pose (ARCHITECTURE.md §1): C = (0, c - (active_bottom + h/2), D) in the TV frame.
    c_tv = (0.0, cam_h - (bottom + tv_h / 2.0), dist)
    cam_res = tuple(int(v) for v in val("hardware.camera.resolution_px"))
    focal = float(val("hardware.camera.focal_px_estimate")) * cam_res[1] / 1920.0
    loop_frames = int(cfg.get("loop_frames") or blender_section.get("loop_frames") or 1)
    fps = float(cfg.get("fps") or blender_section.get("fps") or val("hardware.camera.fps"))
    if loop_frames < 1:
        raise ValueError("loop_frames must be >= 1")
    return StudioFrame(
        tv_width_m=tv_w, tv_height_m=tv_h, active_bottom_m=bottom,
        tv_resolution_px=tuple(int(v) for v in val("hardware.tv.resolution_px")),
        camera_center=(c_tv[0], -c_tv[2], c_tv[1]), focal_px=focal, camera_resolution_px=cam_res,
        loop_frames=loop_frames, fps=fps,
        seam_calm_band_px=float(val("animation.seam_calm_band_px")),
        seam_max_motion_px_per_frame=float(val("animation.seam_max_motion_px_per_frame")),
        min_lstar=float(val("scenes.min_lstar")), max_dark_fraction=float(val("scenes.max_dark_fraction")),
        raw=cfg,
    )


def load_build_args(argv: Optional[Sequence[str]] = None) -> tuple[Optional[dict], Optional[str]]:
    """Arguments of a build script after Blender's "--": `--config <json file>` and `--out <scene.blend>`.

    The config file holds the studio `Config` dump, optionally wrapped as `{"config": ..., "scene": ...}`. The
    environment variables `VS_BUILD_CONFIG` / `VS_BUILD_OUT` are used when the arguments are absent. When the
    script runs inside `vs_blender/job.py` (build mode, `-- job.json`), the job's `config` / `config_path` and the
    scene folder's scene.json are used and `out` is None (job.py saves the .blend itself).
    """
    argv = list(sys.argv if argv is None else argv)
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    job = _job_file(args)
    if job is not None:
        return _config_from_job(job), None
    opts: dict[str, str] = {}
    i = 0
    while i < len(args):
        if args[i] in ("--config", "--out") and i + 1 < len(args):
            opts[args[i][2:]] = args[i + 1]
            i += 2
        else:
            i += 1
    cfg_path = opts.get("config") or os.environ.get("VS_BUILD_CONFIG")
    out = opts.get("out") or os.environ.get("VS_BUILD_OUT")
    cfg = None
    if cfg_path:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    return cfg, out


def _job_file(args: Sequence[str]) -> Optional[dict]:
    """The vs_blender job (build mode) when the build script runs inside `vs_blender/job.py`."""
    if len(args) != 1 or not str(args[0]).lower().endswith(".json") or not os.path.isfile(args[0]):
        return None
    try:
        with open(args[0], "r", encoding="utf-8") as f:
            job = json.load(f)
    except (OSError, ValueError):
        return None
    return job if isinstance(job, dict) and job.get("mode") == "build" else None


def _config_from_job(job: dict) -> Optional[dict]:
    """Config of a build job: `config` (Config dump) or `config_path` if present, plus the scene's scene.json
    (loop_frames / fps of its blender section) from `scene_folder`."""
    cfg: dict = {}
    if isinstance(job.get("config"), dict):
        cfg["config"] = job["config"]
    elif job.get("config_path") and os.path.isfile(job["config_path"]):
        with open(job["config_path"], "r", encoding="utf-8") as f:
            loaded = json.load(f)
        cfg["config"] = loaded.get("config", loaded)
    scene_json = os.path.join(job.get("scene_folder") or "", "scene.json")
    if job.get("scene_folder") and os.path.isfile(scene_json):
        with open(scene_json, "r", encoding="utf-8") as f:
            cfg["scene"] = json.load(f)
    return cfg or None


def current() -> StudioFrame:
    """The StudioFrame of the last `new_scene` call (hand-run defaults if none)."""
    global _CURRENT
    if _CURRENT is None:
        _CURRENT = frame_from_config(None)
    return _CURRENT


# ---------------------------------------------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------------------------------------------

def _clear_data() -> None:
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras,
                 bpy.data.curves, bpy.data.images, bpy.data.node_groups, bpy.data.actions, bpy.data.textures):
        for item in list(coll):
            try:
                coll.remove(item)
            except (RuntimeError, ReferenceError, TypeError):
                pass
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def set_color_management(scene) -> None:
    """ARCHITECTURE.md §11: view transform Standard, look None, exposure 0, gamma 1, sRGB display."""
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def new_scene(cfg: Optional[dict] = None, *, name: str = "Backdrop", clear: bool = True) -> StudioFrame:
    """Reset the current Blender scene for a backdrop and return its StudioFrame.

    Units metres, colour management Standard, frame range 0 .. loop_frames - 1 (frame loop_frames equals frame 0),
    fps from the scene / config, static render noise (no animated seed), no motion blur, a light neutral world.
    """
    global _CURRENT
    frame = frame_from_config(cfg)
    if clear:
        _clear_data()
    scene = bpy.context.scene
    scene.name = name
    us = scene.unit_settings
    us.system = "METRIC"
    us.scale_length = 1.0
    us.length_unit = "METERS"
    set_color_management(scene)
    fps = frame.fps
    if abs(fps - round(fps)) < 1e-6:
        scene.render.fps, scene.render.fps_base = int(round(fps)), 1.0
    else:
        scene.render.fps = int(math.ceil(fps))
        scene.render.fps_base = scene.render.fps / fps
    scene.frame_start = 0
    scene.frame_end = frame.loop_frames - 1
    scene.frame_set(0)
    scene.render.use_motion_blur = False
    scene.render.film_transparent = False
    scene.render.dither_intensity = 0.0
    try:
        scene.cycles.use_animated_seed = False
        scene.cycles.seed = 0
    except AttributeError:
        pass
    scene["vs_loop_frames"] = frame.loop_frames
    scene["vs_fps"] = frame.fps
    scene["vs_floor_z"] = frame.floor_z
    scene["vs_panel_top_z"] = frame.panel_top_z
    scene["vs_toolkit"] = 1
    # A light neutral world until sky.py replaces it: never dark.
    world = bpy.data.worlds.new("World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.name = WORLD_BACKGROUND_NODE
        bg.label = WORLD_BACKGROUND_NODE
        bg.inputs["Color"].default_value = (0.6, 0.6, 0.6, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    world[AUTHORED_STRENGTH] = 1.0
    world[AUTHORED_COLOR] = [0.6, 0.6, 0.6]
    for w in list(bpy.data.worlds):
        if w != world and w.users == 0:
            bpy.data.worlds.remove(w)
    frame.scene = scene
    _CURRENT = frame
    return frame


def save_blend(path: str, *, compress: bool = True) -> str:
    """Save the current file as `path` (folders created), images packed so the .blend is self-contained."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for im in bpy.data.images:
        if im.source == "FILE" and not im.packed_file and im.filepath:
            try:
                im.pack()
            except RuntimeError:
                pass
    from vs_blender.io_utils import scrub_ui_paths
    scrub_ui_paths()    # no file-browser history (the user's home folder) in a committed .blend
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=compress, copy=False)
    return path


# ---------------------------------------------------------------------------------------------------------------
# Collections, empties, objects
# ---------------------------------------------------------------------------------------------------------------

def collection(name: str, parent=None):
    """Get or create a collection linked under `parent` (default: the scene collection)."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
    parent = parent or bpy.context.scene.collection
    if coll.name not in parent.children:
        parent.children.link(coll)
    return coll


def link(obj, coll=None):
    coll = coll or bpy.context.scene.collection
    if obj.name not in coll.objects:
        coll.objects.link(obj)
    return obj


def to_matrix(location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)) -> Matrix:
    """4x4 matrix from a location, an Euler XYZ rotation in radians (or a Matrix / Quaternion) and a scale."""
    if isinstance(rotation, Matrix):
        rot = rotation.to_4x4()
    elif hasattr(rotation, "to_matrix"):
        rot = rotation.to_matrix().to_4x4()
    else:
        rot = Euler(tuple(float(r) for r in rotation), "XYZ").to_matrix().to_4x4()
    if isinstance(scale, (int, float)):
        scale = (scale, scale, scale)
    return Matrix.Translation(Vector(location)) @ rot @ Matrix.Diagonal(Vector((*scale, 1.0)))


def empty(name: str, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), *, coll=None, parent=None, size=0.5):
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_size = size
    obj.location = location
    obj.rotation_euler = rotation
    link(obj, coll)
    if parent is not None:
        parent_to(obj, parent)
    return obj


def parent_to(child, parent) -> None:
    """Parent `child` to `parent`, the child's transform being expressed in the parent's space."""
    child.parent = parent
    child.matrix_parent_inverse = Matrix.Identity(4)


def update() -> None:
    bpy.context.view_layer.update()


def add_bevel(obj, width: float = 0.01, segments: int = 2, angle_deg: float = 40.0):
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle_deg)
    mod.use_clamp_overlap = True
    return mod


def add_solidify(obj, thickness: float, offset: float = -1.0):
    mod = obj.modifiers.new("Solidify", "SOLIDIFY")
    mod.thickness = thickness
    mod.offset = offset
    mod.use_even_offset = True
    return mod


class MeshBuilder:
    """Accumulates polygons (with per-face material index and per-loop UVs in metres) and makes one object.

    Every `add_*` takes an optional 4x4 `matrix` (builder-local placement). Faces without explicit UVs get a
    box projection in metres (coordinates of the two axes the face normal is not along), so procedural materials
    can use either UV or Object coordinates at a believable scale.
    """

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, ...]] = []
        self.face_mats: list[int] = []
        self.face_uvs: list[Optional[list[tuple[float, float]]]] = []

    @staticmethod
    def _apply(matrix: Optional[Matrix], pts: Iterable) -> list[tuple[float, float, float]]:
        if matrix is None:
            return [tuple(float(c) for c in p) for p in pts]
        return [tuple(matrix @ Vector(p)) for p in pts]

    def add(self, verts, faces, mat: int = 0, uvs=None, matrix: Optional[Matrix] = None) -> int:
        """Add raw geometry; returns the index of its first vertex. `uvs`: per face, a list of per-loop (u, v)."""
        start = len(self.verts)
        self.verts.extend(self._apply(matrix, verts))
        for k, f in enumerate(faces):
            self.faces.append(tuple(start + i for i in f))
            self.face_mats.append(mat)
            self.face_uvs.append(None if uvs is None else list(uvs[k]))
        return start

    def box(self, size, center=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), mat: int = 0, *,
            matrix: Optional[Matrix] = None, anchor: str = "center") -> int:
        """Axis-aligned box of `size` (sx, sy, sz) at `center` (or bottom centre with anchor="bottom")."""
        sx, sy, sz = (float(s) / 2.0 for s in size)
        z0 = 0.0 if anchor == "center" else sz
        v = [(-sx, -sy, -sz + z0), (sx, -sy, -sz + z0), (sx, sy, -sz + z0), (-sx, sy, -sz + z0),
             (-sx, -sy, sz + z0), (sx, -sy, sz + z0), (sx, sy, sz + z0), (-sx, sy, sz + z0)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        m = to_matrix(center, rotation)
        if matrix is not None:
            m = matrix @ m
        return self.add(v, f, mat, matrix=m)

    def cylinder(self, radius: float, height: float, center=(0.0, 0.0, 0.0), *, segments: int = 16,
                 radius_top: Optional[float] = None, mat: int = 0, cap_top: bool = True, cap_bottom: bool = True,
                 matrix: Optional[Matrix] = None, rotation=(0.0, 0.0, 0.0), anchor: str = "bottom") -> int:
        """Vertical cylinder (or truncated cone) around z, base at `center` (anchor="bottom") or centred."""
        rt = radius if radius_top is None else radius_top
        z0 = 0.0 if anchor == "bottom" else -height / 2.0
        v = []
        for k in range(segments):
            a = 2.0 * math.pi * k / segments
            v.append((radius * math.cos(a), radius * math.sin(a), z0))
        for k in range(segments):
            a = 2.0 * math.pi * k / segments
            v.append((rt * math.cos(a), rt * math.sin(a), z0 + height))
        f = [(k, (k + 1) % segments, segments + (k + 1) % segments, segments + k) for k in range(segments)]
        if cap_bottom:
            f.append(tuple(reversed(range(segments))))
        if cap_top:
            f.append(tuple(segments + k for k in range(segments)))
        m = to_matrix(center, rotation)
        if matrix is not None:
            m = matrix @ m
        return self.add(v, f, mat, matrix=m)

    def grid(self, width: float, height: float, nx: int, ny: int, *, mat: int = 0,
             matrix: Optional[Matrix] = None, shape=None, mat_fn=None) -> tuple[int, int]:
        """Plane grid in local x (0..width) / z (0..-height, hanging down), facing -y. Returns (first, count).

        `shape(u, v) -> bool` (u, v in [0, 1], v downwards) keeps only cells whose centre is inside (triangular
        flags...); `mat_fn(u, v) -> int` sets the material index per cell (stripes).
        """
        verts = [(width * i / nx, 0.0, -height * j / ny) for j in range(ny + 1) for i in range(nx + 1)]
        faces, uvs, cell_mats = [], [], []
        for j in range(ny):
            for i in range(nx):
                if shape is not None and not shape((i + 0.5) / nx, (j + 0.5) / ny):
                    continue
                a = j * (nx + 1) + i
                quad = (a, a + 1, a + nx + 2, a + nx + 1)
                faces.append(tuple(reversed(quad)))
                uvs.append([(verts[q][0] / width, 1.0 + verts[q][2] / height) for q in reversed(quad)])
                cell_mats.append(mat if mat_fn is None else int(mat_fn((i + 0.5) / nx, (j + 0.5) / ny)))
        start = len(self.verts)
        self.verts.extend(self._apply(matrix, verts))
        for f, uv, mi in zip(faces, uvs, cell_mats):
            self.faces.append(tuple(start + i for i in f))
            self.face_mats.append(mi)
            self.face_uvs.append(uv)
        return start, len(verts)

    def revolve(self, profile: Sequence[tuple[float, float]], center=(0.0, 0.0, 0.0), *, theta0: float,
                theta1: float, segments: int, ellipse=(1.0, 1.0), mat: int = 0, mats: Optional[Sequence[int]] = None,
                matrix: Optional[Matrix] = None) -> int:
        """Surface of revolution of a profile [(r, z), ...] about the vertical axis through `center`.

        theta = 0 is the +y direction (away from the camera), positive towards +x; `ellipse` scales (x, y) radii.
        Faces point towards the axis when the profile goes outward/upward. `mats[j]` sets the material of the
        profile segment j (default `mat`).
        """
        cx, cy, cz = center
        n = len(profile)
        verts = []
        for i in range(segments + 1):
            t = theta0 + (theta1 - theta0) * i / segments
            s, c = math.sin(t), math.cos(t)
            for r, z in profile:
                verts.append((cx + r * ellipse[0] * s, cy + r * ellipse[1] * c, cz + z))
        start = len(self.verts)
        self.verts.extend(self._apply(matrix, verts))
        for i in range(segments):
            for j in range(n - 1):
                a = start + i * n + j
                b = start + (i + 1) * n + j
                self.faces.append((a, b, b + 1, a + 1))
                self.face_mats.append(mat if mats is None else mats[j])
                self.face_uvs.append(None)
        return start

    def wall(self, width: float, height: float, thickness: float, *, openings=(), mat: int = 0,
             reveal_mat: Optional[int] = None, matrix: Optional[Matrix] = None) -> int:
        """Wall slab x in [0, width], z in [0, height], front face y = 0 (facing -y), back y = thickness,
        with rectangular openings [(x0, z0, x1, z1), ...] (reveals included)."""
        reveal_mat = mat if reveal_mat is None else reveal_mat
        xs = sorted({0.0, width, *[o[0] for o in openings], *[o[2] for o in openings]})
        zs = sorted({0.0, height, *[o[1] for o in openings], *[o[3] for o in openings]})

        def inside(x, z):
            return any(o[0] <= x <= o[2] and o[1] <= z <= o[3] for o in openings)

        verts, faces, fm = [], [], []

        def quad(p0, p1, p2, p3, m):
            k = len(verts)
            verts.extend([p0, p1, p2, p3])
            faces.append((k, k + 1, k + 2, k + 3))
            fm.append(m)

        for i in range(len(xs) - 1):
            for j in range(len(zs) - 1):
                x0, x1, z0, z1 = xs[i], xs[i + 1], zs[j], zs[j + 1]
                if inside((x0 + x1) / 2, (z0 + z1) / 2):
                    continue
                quad((x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1), mat)                   # front (-y)
                quad((x0, thickness, z0), (x0, thickness, z1), (x1, thickness, z1), (x1, thickness, z0), mat)
        t = thickness
        quad((0, 0, height), (width, 0, height), (width, t, height), (0, t, height), mat)       # top
        quad((0, 0, 0), (0, t, 0), (width, t, 0), (width, 0, 0), mat)                           # bottom
        quad((0, 0, 0), (0, 0, height), (0, t, height), (0, t, 0), mat)                         # left
        quad((width, 0, 0), (width, t, 0), (width, t, height), (width, 0, height), mat)         # right
        for (x0, z0, x1, z1) in openings:
            quad((x1, 0, z0), (x1, t, z0), (x0, t, z0), (x0, 0, z0), reveal_mat)                # sill (+z)
            quad((x0, t, z1), (x1, t, z1), (x1, 0, z1), (x0, 0, z1), reveal_mat)                # head (-z)
            quad((x0, t, z0), (x0, t, z1), (x0, 0, z1), (x0, 0, z0), reveal_mat)                # left jamb (+x)
            quad((x1, 0, z1), (x1, t, z1), (x1, t, z0), (x1, 0, z0), reveal_mat)                # right jamb (-x)
        start = len(self.verts)
        self.verts.extend(self._apply(matrix, verts))
        for f, m in zip(faces, fm):
            self.faces.append(tuple(start + i for i in f))
            self.face_mats.append(m)
            self.face_uvs.append(None)
        return start

    def merge(self, other: "MeshBuilder", matrix: Optional[Matrix] = None, mat_map: Optional[dict] = None) -> int:
        start = len(self.verts)
        self.verts.extend(self._apply(matrix, other.verts))
        for f, m, uv in zip(other.faces, other.face_mats, other.face_uvs):
            self.faces.append(tuple(start + i for i in f))
            self.face_mats.append(mat_map.get(m, m) if mat_map else m)
            self.face_uvs.append(uv)
        return start

    def to_object(self, name: str, materials: Sequence = (), *, coll=None, parent=None, smooth: bool = False,
                  merge_distance: Optional[float] = 1e-5, orient_towards=None):
        """Make a mesh object. `orient_towards` (a point) flips faces whose normal points away from it."""
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.verts, [], self.faces)
        me.update(calc_edges=True)
        if self.faces:
            me.polygons.foreach_set("material_index", self.face_mats)
            uv = me.uv_layers.new(name="UVMap")
            uv_data = []
            for poly, given in zip(me.polygons, self.face_uvs):
                if given is not None and len(given) == poly.loop_total:
                    uv_data.extend(given)
                    continue
                n = poly.normal
                ax = max(range(3), key=lambda k: abs(n[k]))
                a, b = [(1, 2), (0, 2), (0, 1)][ax]
                for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
                    co = me.vertices[me.loops[li].vertex_index].co
                    uv_data.append((co[a], co[b]))
            flat = [c for p in uv_data for c in p]
            uv.data.foreach_set("uv", flat)
        if merge_distance or orient_towards is not None:
            bm = bmesh.new()
            bm.from_mesh(me)
            if merge_distance:
                bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_distance)
            if orient_towards is not None:
                p = Vector(orient_towards)
                for f in bm.faces:
                    if f.normal.dot(p - f.calc_center_median()) < 0:
                        f.normal_flip()
            bm.to_mesh(me)
            bm.free()
        for m in materials:
            me.materials.append(m)
        if smooth:
            me.shade_smooth()
        obj = bpy.data.objects.new(name, me)
        link(obj, coll)
        if parent is not None:
            parent_to(obj, parent)
        return obj


# ---------------------------------------------------------------------------------------------------------------
# Quick previews
# ---------------------------------------------------------------------------------------------------------------

def add_preview_camera(frame: Optional[StudioFrame] = None, *, name: str = PREVIEW_CAMERA_NAME,
                       make_active: bool = True):
    """Pinhole camera at the assumed camera centre, looking horizontally towards +y (the backdrop), portrait.

    For quick looks only: the studio renders through its own extended-window camera (vs_blender.camera).
    """
    frame = frame or current()
    cam_data = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    obj = bpy.data.objects.get(name) or bpy.data.objects.new(name, cam_data)
    link(obj)
    w, h = frame.camera_resolution_px
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = frame.focal_px * cam_data.sensor_width / w
    cam_data.clip_start = 0.05
    cam_data.clip_end = 5000.0
    cam_data.dof.use_dof = False
    obj.location = frame.camera_center
    obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)       # local -Z -> +y
    if make_active:
        bpy.context.scene.camera = obj
    return obj


def render_still(path: str, *, frame_number: int = 0, width: Optional[int] = None, height: Optional[int] = None,
                 engine: str = "CYCLES", samples: int = 16, device: str = "CPU", camera=None,
                 color_depth: str = "8", denoise: bool = False) -> str:
    """Render one frame to a PNG (sRGB, Standard view). Defaults to a quarter of the camera resolution.

    The render settings, camera and current frame of the scene are restored afterwards (a preview camera created
    here is removed), so a quick check never leaks into the saved .blend.
    """
    scene = bpy.context.scene
    r, cy, ee, im = scene.render, scene.cycles, scene.eevee, scene.render.image_settings
    saved = [(r, k, getattr(r, k)) for k in ("engine", "resolution_x", "resolution_y", "resolution_percentage",
                                             "filepath")]
    saved += [(cy, k, getattr(cy, k)) for k in ("device", "samples", "use_adaptive_sampling", "use_denoising",
                                                "use_animated_seed")]
    saved += [(ee, "taa_render_samples", ee.taa_render_samples)]
    saved += [(im, k, getattr(im, k)) for k in ("file_format", "color_mode", "color_depth")]
    previous_camera, previous_frame = scene.camera, scene.frame_current
    created = None
    if camera is None and scene.camera is None:
        camera = created = add_preview_camera(current(), make_active=False)
    try:
        return _render_still(scene, path, frame_number, width, height, engine, samples, device, camera,
                             color_depth, denoise)
    finally:
        for owner, key, value in saved:
            try:
                setattr(owner, key, value)
            except (TypeError, AttributeError):
                pass
        scene.camera = previous_camera
        if created is not None:
            data = created.data
            bpy.data.objects.remove(created)
            bpy.data.cameras.remove(data)
        scene.frame_set(previous_frame)


def _render_still(scene, path, frame_number, width, height, engine, samples, device, camera, color_depth,
                  denoise) -> str:
    frame = current()
    if camera is not None:
        scene.camera = camera
    w, h = frame.camera_resolution_px
    scene.render.resolution_x = int(width or w // 4)
    scene.render.resolution_y = int(height or h // 4)
    scene.render.resolution_percentage = 100
    scene.render.engine = engine
    if engine == "CYCLES":
        scene.cycles.device = "GPU" if device != "CPU" else "CPU"
        scene.cycles.samples = int(samples)
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = bool(denoise)
        scene.cycles.use_animated_seed = False
    else:
        scene.eevee.taa_render_samples = int(samples)
    set_color_management(scene)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = color_depth
    scene.frame_set(int(frame_number))
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return path


def render_preview(path: str, *, width: int = 270, height: int = 480, frame_number: int = 0,
                   engine: str = "BLENDER_EEVEE", samples: int = 16, keep_camera: bool = False) -> str:
    """Camera-view preview (gallery thumbnail) from the assumed camera; removes its camera afterwards."""
    cam = add_preview_camera(current(), make_active=False)
    try:
        return render_still(path, frame_number=frame_number, width=width, height=height, engine=engine,
                            samples=samples, camera=cam)
    finally:
        if not keep_camera:
            data = cam.data
            bpy.data.objects.remove(cam)
            bpy.data.cameras.remove(data)
