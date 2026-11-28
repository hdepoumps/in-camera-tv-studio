"""Living props (runs inside Blender): bunting, flags, banners, lanterns, string lights, plants and trees,
chairs, music stands, drums and brass (silhouettes, no people), distant birds.

Animated props get their exactly periodic motion here (via `animation`): pass `wind=0` for a static prop and
`mask=` (a SeamBand, a box or any callable) to calm the motion near the seam. Positions in metres, Blender axes.
Every prop returns its root Empty.
"""
from __future__ import annotations

import math
import random
from typing import Optional, Sequence

import bpy
from mathutils import Matrix, Vector

from . import animation, scene_io
from . import materials as M
from .scene_io import MeshBuilder, to_matrix

FESTIVAL_COLORS = ("#d8433d", "#f7f3ea", "#e9c04f")   # red / white / gold


# ---------------------------------------------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------------------------------------------

def _frame_vectors(t: Vector):
    up = Vector((0, 0, 1)) if abs(t.z) < 0.95 else Vector((1, 0, 0))
    n = t.cross(up).normalized()
    b = n.cross(t).normalized()
    return n, b


def tube(mb: MeshBuilder, points: Sequence, radius: float, *, sides: int = 6, mat: int = 0) -> int:
    """Tube along a polyline (cords, cables, chains, stems)."""
    pts = [Vector(p) for p in points]
    verts, faces = [], []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        n, b = _frame_vectors(t)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(tuple(p + (n * math.cos(a) + b * math.sin(a)) * radius))
    for i in range(len(pts) - 1):
        for k in range(sides):
            a, b_ = i * sides + k, i * sides + (k + 1) % sides
            faces.append((a, b_, b_ + sides, a + sides))
    return mb.add(verts, faces, mat)


def sphere(mb: MeshBuilder, center, radius: float, *, segments: int = 12, rings: int = 8, mat: int = 0) -> int:
    prof = [(radius * math.sin(math.pi * k / rings), -radius * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    return mb.revolve(prof, center, theta0=0.0, theta1=2 * math.pi, segments=segments, mat=mat)


def catenary(a, b, sag: float, n: int = 24, k: float = 1.4) -> list[tuple[float, float, float]]:
    """Points of a hanging cord from a to b sagging `sag` metres below the chord at mid-span (catenary shape)."""
    a, b = Vector(a), Vector(b)
    out = []
    ck = math.cosh(k)
    for i in range(n + 1):
        u = i / n
        f = (math.cosh(k * (2 * u - 1)) - ck) / (ck - 1.0)     # 0 at the ends, -1 at mid-span
        p = a.lerp(b, u)
        out.append((p.x, p.y, p.z + sag * f))
    return out


def _root(name: str, location=(0.0, 0.0, 0.0), rotation_z: float = 0.0, coll=None):
    coll = coll or scene_io.collection("Props")
    root = scene_io.empty(name, location, (0.0, 0.0, rotation_z), coll=coll)
    root["vs_prop"] = name
    return root, coll


def _finish(mb: MeshBuilder, name: str, mats, root, coll, *, bevel: float = 0.0, keep_order: bool = False,
            smooth: bool = False):
    obj = mb.to_object(name, list(mats), coll=coll, parent=root, smooth=smooth,
                       merge_distance=None if keep_order else 1e-5)
    if bevel:
        scene_io.add_bevel(obj, bevel)
    bpy.context.view_layer.update()
    return obj


# ---------------------------------------------------------------------------------------------------------------
# Fabric on lines and poles
# ---------------------------------------------------------------------------------------------------------------

def bunting(start, end, *, sag: float = 0.35, flag_width: float = 0.22, flag_height: float = 0.3,
            spacing: float = 0.32, colors: Sequence[str] = FESTIVAL_COLORS, cord_color: str = "#efe6d2",
            wind: float = 1.0, period_s: float = 2.6, seed: int = 0, mask=None, name: str = "bunting", coll=None,
            loop_frames: Optional[int] = None):
    """A string of triangular pennants (fanions) hanging on a catenary between two points (Blender axes).

    Wind: the cord swings (most at mid-span) and the pennants flutter about it, as a travelling wave along the
    line; amplitude ~ 4 cm x `wind` at the pennant tips. Exactly periodic, damped by `mask` per vertex.
    """
    root, coll = _root(name, coll=coll)
    mats = [M.fabric(c, seed=seed + i, name=f"{name}_fabric_{i}") for i, c in enumerate(colors)]
    mats.append(M.fabric(cord_color, seed=seed + 9, name=f"{name}_cord", variation=0.1))
    cord_mat = len(mats) - 1
    pts = catenary(start, end, sag)
    mb = MeshBuilder()
    tube(mb, pts, 0.006, sides=5, mat=cord_mat)
    a, b = Vector(start), Vector(end)
    chord = b - a
    length = chord.length
    th = Vector((chord.x, chord.y, 0.0))
    th = th.normalized() if th.length > 1e-6 else Vector((1, 0, 0))
    up = Vector((0, 0, 1))
    yv = up.cross(th)
    n_flags = max(1, int((length - spacing * 0.5) / spacing))

    def cord_at(u):
        ck = math.cosh(1.4)
        f = (math.cosh(1.4 * (2 * u - 1)) - ck) / (ck - 1.0)
        p = a.lerp(b, u)
        return Vector((p.x, p.y, p.z + sag * f))

    for i in range(n_flags):
        u = (i + 0.5) / n_flags
        p = cord_at(u)
        basis = Matrix((th, yv, up)).transposed().to_4x4()
        mtx = Matrix.Translation(p - th * (flag_width / 2) - up * 0.004) @ basis
        mb.grid(flag_width, flag_height, 4, 5, mat=i % len(colors), matrix=mtx,
                shape=lambda uu, vv: abs(uu - 0.5) <= 0.5 * (1.0 - vv) + 0.06)
    obj = _finish(mb, f"{name}_line", mats, root, coll, keep_order=True)
    if wind > 0:
        def weight(co):
            v = Vector(co)
            u = max(0.0, min(1.0, (v - a).dot(chord) / (length * length)))
            depth = max(0.0, cord_at(u).z - v.z) / flag_height
            return 0.35 * math.sin(math.pi * u) + depth
        animation.wind_shape_keys(obj, amplitude_m=0.04 * wind, direction=tuple(yv), weight=weight,
                                  wave_axis=tuple(th), wavelength_m=2.5, period_s=period_s, harmonics=2, gust=0.35,
                                  seed=seed, mask=mask, name="wind", loop_frames=loop_frames)
    return root


def flag(base, *, pole_height: float = 3.5, size=(1.2, 0.8), stripes: Sequence[str] = FESTIVAL_COLORS,
         vertical_stripes: bool = False, direction_deg: float = 0.0, pole_color: str = "#e8e2d4",
         wind: float = 1.0, period_s: float = 1.4, seed: int = 0, mask=None, name: str = "flag", coll=None,
         loop_frames: Optional[int] = None):
    """Flag on a pole: striped cloth (16 x 10 grid) flying towards `direction_deg` (0 = +x), cloth-like motion by
    a travelling wave away from the pole (amplitude grows with the distance to the pole). `base`: pole foot."""
    root, coll = _root(name, base, math.radians(direction_deg), coll)
    mats = [M.fabric(c, seed=seed + i, name=f"{name}_stripe_{i}") for i, c in enumerate(stripes)]
    mats.append(M.painted_metal(pole_color, seed=seed + 7, name=f"{name}_pole"))
    pole = len(mats) - 1
    mb = MeshBuilder()
    mb.cylinder(0.03, pole_height, (0, 0, 0), segments=10, mat=pole, radius_top=0.022)
    sphere(mb, (0, 0, pole_height + 0.03), 0.045, mat=pole)
    w, h = size
    ns = len(stripes)
    mfn = (lambda uu, vv: min(ns - 1, int(uu * ns))) if vertical_stripes else (lambda uu, vv: min(ns - 1, int(vv * ns)))
    mb.grid(w, h, 16, 10, matrix=Matrix.Translation((0.03, 0.0, pole_height - 0.05)), mat_fn=mfn)
    obj = _finish(mb, f"{name}_body", mats, root, coll, keep_order=True)
    if wind > 0:
        animation.wind_shape_keys(obj, amplitude_m=0.09 * w * wind, direction=(0, 1, 0),
                                  weight=lambda co: max(0.0, co[0] - 0.03) / w if co[2] > pole_height - h - 0.1
                                  and co[0] > 0.031 else 0.0,
                                  wave_axis=(1, 0, 0), wavelength_m=0.9 * w, period_s=period_s, harmonics=3,
                                  gust=0.3, seed=seed, mask=mask, name="wind", loop_frames=loop_frames)
    return root


def banner(top_left, *, width: float = 0.8, height: float = 1.6, colors: Sequence[str] = ("#d8433d", "#f7f3ea"),
           rod_color: str = "#d9b65a", facing_deg: float = 0.0, wind: float = 0.5, period_s: float = 3.5,
           seed: int = 0, mask=None, name: str = "banner", coll=None, loop_frames: Optional[int] = None):
    """Vertical banner hanging from a rod (on a facade or a balcony), gently breathing in the wind.
    `facing_deg` rotates it about z (0 = facing the camera, -y)."""
    root, coll = _root(name, top_left, math.radians(facing_deg), coll)
    mats = [M.fabric(c, seed=seed + i, name=f"{name}_fabric_{i}") for i, c in enumerate(colors)]
    mats.append(M.painted_metal(rod_color, seed=seed + 5, name=f"{name}_rod"))
    rod = len(mats) - 1
    mb = MeshBuilder()
    tube(mb, [(-0.06, -0.02, 0.02), (width + 0.06, -0.02, 0.02)], 0.015, mat=rod)
    nc = len(colors)
    mb.grid(width, height, 8, 16, matrix=Matrix.Translation((0.0, -0.02, 0.0)),
            mat_fn=lambda uu, vv: 0 if (0.12 < uu < 0.88 and 0.08 < vv < 0.85) or nc == 1 else 1 % nc,
            shape=lambda uu, vv: vv < 0.92 or abs(uu - 0.5) < 0.5 - (vv - 0.92) * 5.0)
    obj = _finish(mb, f"{name}_body", mats, root, coll, keep_order=True)
    if wind > 0:
        animation.wind_shape_keys(obj, amplitude_m=0.05 * wind, direction=(0, -1, 0),
                                  weight=lambda co: max(0.0, -co[2]) / height, wave_axis=(0, 0, -1),
                                  wavelength_m=height * 1.3, period_s=period_s, harmonics=2, gust=0.4, seed=seed,
                                  mask=mask, name="wind", loop_frames=loop_frames)
    return root


# ---------------------------------------------------------------------------------------------------------------
# Lights
# ---------------------------------------------------------------------------------------------------------------

def lantern(location, *, hang_length: float = 0.4, body_color: str = "#d6b25a", glow_color: str = "#ffd79a",
            glow_strength: float = 4.0, light_energy_w: float = 12.0, flicker: float = 0.06, sway_deg: float = 1.5,
            seed: int = 0, mask=None, name: str = "lantern", coll=None, loop_frames: Optional[int] = None):
    """Hanging iron lantern (frame, warm glowing glass, point light) with a gentle flicker and a slow pendulum
    sway. `location`: the hook point; the lantern hangs `hang_length` below it."""
    root, coll = _root(name, location, 0.0, coll)
    body = M.painted_metal(body_color, seed=seed, name=f"{name}_body")
    glow = M.emissive(glow_color, glow_strength, name=f"{name}_glow")
    mb = MeshBuilder()
    tube(mb, [(0, 0, 0), (0, 0, -hang_length)], 0.006, mat=0)
    z0 = -hang_length
    mb.cylinder(0.02, 0.05, (0, 0, z0 - 0.05), segments=8, mat=0)
    mb.cylinder(0.17, 0.12, (0, 0, z0 - 0.17), segments=6, radius_top=0.03, mat=0)                 # cap
    mb.cylinder(0.12, 0.32, (0, 0, z0 - 0.49), segments=6, radius_top=0.15, mat=1, cap_top=False)  # glass
    for k in range(6):
        a = 2 * math.pi * k / 6
        tube(mb, [(0.12 * math.cos(a), 0.12 * math.sin(a), z0 - 0.49),
                  (0.15 * math.cos(a), 0.15 * math.sin(a), z0 - 0.17)], 0.008, sides=4, mat=0)
    mb.cylinder(0.13, 0.05, (0, 0, z0 - 0.54), segments=6, radius_top=0.12, mat=0)
    obj = _finish(mb, f"{name}_body", [body, glow], root, coll)
    ld = bpy.data.lights.new(f"{name}_light", "POINT")
    ld.energy = light_energy_w
    ld.color = tuple(c / max(M.to_linear(M.hex_to_srgb(glow_color))) for c in M.to_linear(M.hex_to_srgb(glow_color)))
    ld.shadow_soft_size = 0.08
    lo = bpy.data.objects.new(f"{name}_light", ld)
    scene_io.link(lo, coll)
    scene_io.parent_to(lo, root)
    lo.location = (0, 0, z0 - 0.33)
    bpy.context.view_layer.update()
    if flicker > 0:
        animation.light_flicker(lo, amount=flicker, seed=seed, mask=mask, emissive_materials=[glow],
                                loop_frames=loop_frames)
    if sway_deg > 0:
        animation.sway_rotation(root, axis=0, amplitude_deg=sway_deg, period_s=2.8, seed=seed, mask=mask,
                                loop_frames=loop_frames)
        animation.sway_rotation(root, axis=1, amplitude_deg=sway_deg * 0.6, period_s=3.4, seed=seed + 1, mask=mask,
                                loop_frames=loop_frames)
    return root


def string_lights(start, end, *, sag: float = 0.3, bulbs: int = 12, bulb_color: str = "#ffe2a8",
                  glow_strength: float = 5.0, cord_color: str = "#e9e1cf", seed: int = 0, name: str = "string_lights",
                  coll=None):
    """Festoon of glowing bulbs on a sagging cord (static: steady glow, no flicker at the seam)."""
    root, coll = _root(name, coll=coll)
    cord = M.fabric(cord_color, seed=seed, name=f"{name}_cord", variation=0.1)
    glow = M.emissive(bulb_color, glow_strength, name=f"{name}_bulb")
    pts = catenary(start, end, sag, n=max(12, bulbs * 2))
    mb = MeshBuilder()
    tube(mb, pts, 0.005, sides=5, mat=0)
    for i in range(bulbs):
        u = (i + 0.5) / bulbs
        p = Vector(pts[int(round(u * (len(pts) - 1)))])
        tube(mb, [p, p - Vector((0, 0, 0.05))], 0.004, sides=4, mat=0)
        sphere(mb, p - Vector((0, 0, 0.085)), 0.035, segments=8, rings=6, mat=1)
    _finish(mb, f"{name}_body", [cord, glow], root, coll)
    return root


# ---------------------------------------------------------------------------------------------------------------
# Plants and trees
# ---------------------------------------------------------------------------------------------------------------

def _leaf_cards(mb: MeshBuilder, rnd: random.Random, center, radii, count: int, size, mat: int) -> None:
    """Crossed leaf cards (quads with 0..1 UVs, alpha cut-out in the foliage material) inside an ellipsoid."""
    cx, cy, cz = center
    for _ in range(count):
        while True:
            p = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1)))
            if p.length <= 1.0:
                break
        pos = Vector((cx + p.x * radii[0], cy + p.y * radii[1], cz + p.z * radii[2]))
        s = rnd.uniform(*size)
        rot = Matrix.Rotation(rnd.uniform(0, 2 * math.pi), 4, "Z") @ Matrix.Rotation(rnd.uniform(-0.6, 0.6), 4, "X")
        m = Matrix.Translation(pos) @ rot
        quad = [(-s / 2, 0, -s / 2), (s / 2, 0, -s / 2), (s / 2, 0, s / 2), (-s / 2, 0, s / 2)]
        uv = [[(0, 0), (1, 0), (1, 1), (0, 1)]]
        mb.add(quad, [(0, 1, 2, 3)], mat, uvs=uv, matrix=m)


def potted_plant(location, *, height: float = 0.9, pot_color: str = "#cf8058", leaf_color: str = "#8fb56b",
                 leaves: int = 40, wind: float = 0.5, seed: int = 0, mask=None, name: str = "plant", coll=None,
                 loop_frames: Optional[int] = None):
    """Terracotta pot with a leafy shrub (stems + leaf cards), swaying slightly."""
    root, coll = _root(name, location, 0.0, coll)
    rnd = random.Random(seed * 7 + 1)
    pot = M.brick(pot_color, mortar=pot_color, brick_size=(5.0, 5.0), name=f"{name}_pot", variation=0.3)
    leaf = M.foliage(leaf_color, seed=seed, name=f"{name}_leaves")
    stem = M.oiled_wood("#a99062", seed=seed, name=f"{name}_stem")
    pot_h = height * 0.32
    mb = MeshBuilder()
    mb.cylinder(pot_h * 0.45, pot_h, (0, 0, 0), segments=16, radius_top=pot_h * 0.6, mat=0)
    mb.cylinder(pot_h * 0.64, pot_h * 0.12, (0, 0, pot_h * 0.9), segments=16, mat=0)
    for _ in range(6):
        tip = (rnd.uniform(-0.15, 0.15) * height, rnd.uniform(-0.15, 0.15) * height, height * rnd.uniform(0.75, 1.0))
        tube(mb, [(0, 0, pot_h * 0.9), (tip[0] * 0.5, tip[1] * 0.5, (pot_h + tip[2]) / 2), tip], 0.008, sides=4,
             mat=2)
    _leaf_cards(mb, rnd, (0, 0, pot_h + (height - pot_h) * 0.6), (height * 0.3, height * 0.3, (height - pot_h) * 0.45),
                leaves, (0.18 * height, 0.3 * height), 1)
    obj = _finish(mb, f"{name}_body", [pot, leaf, stem], root, coll, keep_order=True)
    if wind > 0:
        animation.wind_shape_keys(obj, amplitude_m=0.025 * wind * height, direction=(1, 0.3, 0),
                                  weight=lambda co: max(0.0, (co[2] - pot_h) / (height - pot_h)) ** 1.5,
                                  wave_axis=(1, 0, 0), wavelength_m=1.5, period_s=3.0, harmonics=3, seed=seed,
                                  mask=mask, name="wind", loop_frames=loop_frames)
    return root


def tree(location, *, height: float = 7.0, crown_radius: float = 2.6, trunk_radius: float = 0.2,
         bark_color: str = "#cfc2a3", leaf_color: str = "#97b870", leaves: int = 320, wind: float = 1.0,
         seed: int = 0, mask=None, name: str = "tree", coll=None, loop_frames: Optional[int] = None):
    """Plane tree (platane): mottled light bark, a few branches, a crown of leaf cards; slow sway of the crown and
    faster leaf flutter, both periodic and damped near the seam."""
    root, coll = _root(name, location, 0.0, coll)
    rnd = random.Random(seed * 11 + 3)
    bark = M.stone(bark_color, seed=seed, name=f"{name}_bark", variation=0.9, bump=0.2)
    leaf = M.foliage(leaf_color, seed=seed, name=f"{name}_leaves")
    trunk_h = height * 0.45
    mb = MeshBuilder()
    pts = [(0.0, 0.0, 0.0)]
    lean = Vector((rnd.uniform(-0.3, 0.3), rnd.uniform(-0.3, 0.3), 0.0))
    for k in range(1, 6):
        t = k / 5
        pts.append(tuple(Vector((0, 0, trunk_h * t)) + lean * t * t))
    for i in range(5):
        r = trunk_radius * (1.0 - 0.35 * i / 5)
        mb.cylinder(r, Vector(pts[i + 1]).z - Vector(pts[i]).z + 0.02, pts[i], segments=12,
                    radius_top=trunk_radius * (1.0 - 0.35 * (i + 1) / 5), cap_top=False, cap_bottom=(i == 0))
    top = Vector(pts[-1])
    crown_c = top + Vector((0, 0, (height - trunk_h) * 0.5))
    for k in range(5):
        a = rnd.uniform(0, 2 * math.pi)
        tip = crown_c + Vector((math.cos(a) * crown_radius * 0.7, math.sin(a) * crown_radius * 0.7,
                                rnd.uniform(-0.5, 1.0)))
        tube(mb, [top, top.lerp(tip, 0.5) + Vector((0, 0, 0.3)), tip], trunk_radius * 0.35, sides=6, mat=0)
    _leaf_cards(mb, rnd, tuple(crown_c), (crown_radius, crown_radius, (height - trunk_h) * 0.55), leaves,
                (0.7, 1.1), 1)
    obj = _finish(mb, f"{name}_body", [bark, leaf], root, coll, keep_order=True)
    if wind > 0:
        def sway_w(co):
            return max(0.0, (co[2] - trunk_h * 0.6) / (height - trunk_h * 0.6)) ** 1.6
        animation.wind_shape_keys(obj, amplitude_m=0.08 * wind, direction=(1, 0.4, 0), weight=sway_w,
                                  wave_axis=(1, 0, 0), wavelength_m=12.0, period_s=5.0, harmonics=2, gust=0.4,
                                  seed=seed, mask=mask, name="sway", loop_frames=loop_frames)
        animation.wind_shape_keys(obj, amplitude_m=0.03 * wind, direction=(0.2, 1.0, 0.5),
                                  weight=lambda co: 1.0 if co[2] > trunk_h * 0.9 else 0.0, wave_axis=(1, 0.5, 0),
                                  wavelength_m=1.5, period_s=1.2, harmonics=2, gust=0.5, seed=seed + 50, mask=mask,
                                  name="flutter", loop_frames=loop_frames)
    return root


# ---------------------------------------------------------------------------------------------------------------
# Furniture and instruments (silhouettes, no people)
# ---------------------------------------------------------------------------------------------------------------

def chair(location, *, rotation_z: float = 0.0, style: str = "bistro", color: str = "#c99f74",
          seat_color: Optional[str] = None, seed: int = 0, name: str = "chair", coll=None):
    """Chair facing -y (rotate with rotation_z): "bistro" (bent-wood frame, cane seat) or "wood" (plain)."""
    root, coll = _root(name, location, rotation_z, coll)
    wood = M.oiled_wood(color, seed=seed, name=f"{name}_wood")
    seat = M.fabric(seat_color or "#e6d6b4", seed=seed, name=f"{name}_seat") if style == "bistro" else wood
    mb = MeshBuilder()
    sh = 0.45
    for sx in (-1, 1):
        for sy in (-1, 1):
            mb.cylinder(0.016, sh, (sx * 0.18, sy * 0.18, 0), segments=8, mat=0)
    if style == "bistro":
        mb.cylinder(0.22, 0.04, (0, 0, sh), segments=20, mat=1)
        for sx in (-1, 1):
            tube(mb, [(sx * 0.18, 0.18, sh), (sx * 0.19, 0.21, sh + 0.25), (sx * 0.16, 0.22, sh + 0.42)], 0.013,
                 sides=6, mat=0)
        tube(mb, [(-0.16, 0.22, sh + 0.42), (0.0, 0.25, sh + 0.45), (0.16, 0.22, sh + 0.42)], 0.016, sides=6, mat=0)
        tube(mb, [(-0.18, 0.2, sh + 0.22), (0.0, 0.23, sh + 0.24), (0.18, 0.2, sh + 0.22)], 0.01, sides=5, mat=0)
    else:
        mb.box((0.42, 0.42, 0.04), (0, 0, sh), mat=0, anchor="bottom")
        for sx in (-1, 1):
            mb.box((0.035, 0.035, 0.45), (sx * 0.18, 0.18, sh), mat=0, anchor="bottom")
        for k in range(3):
            mb.box((0.36, 0.02, 0.05), (0, 0.19, sh + 0.12 + k * 0.12), mat=0, anchor="bottom")
    _finish(mb, f"{name}_body", [wood, seat], root, coll, bevel=0.004)
    return root


def music_stand(location, *, rotation_z: float = 0.0, height: float = 1.15, color: str = "#8d9aa8",
                sheet_color: str = "#f6f1e4", seed: int = 0, name: str = "music_stand", coll=None):
    """Folding music stand facing -y with a light sheet of music on the desk."""
    root, coll = _root(name, location, rotation_z, coll)
    metal = M.painted_metal(color, seed=seed, name=f"{name}_metal")
    paper = M.flat(sheet_color, name=f"{name}_sheet")
    mb = MeshBuilder()
    for k in range(3):
        a = 2 * math.pi * k / 3 + math.pi / 2
        tube(mb, [(0, 0, 0.3), (0.32 * math.cos(a), 0.32 * math.sin(a), 0.0)], 0.007, sides=5, mat=0)
    tube(mb, [(0, 0, 0.0), (0, 0, height - 0.2)], 0.009, sides=6, mat=0)
    tilt = to_matrix((0, 0.02, height - 0.2), (math.radians(-20), 0, 0))
    mb.box((0.5, 0.012, 0.36), (0, 0, 0), mat=0, matrix=tilt, anchor="bottom")
    mb.box((0.5, 0.05, 0.02), (0, -0.03, 0), mat=0, matrix=tilt, anchor="bottom")
    mb.box((0.42, 0.004, 0.3), (0, -0.01, 0.03), mat=1, matrix=tilt, anchor="bottom")
    _finish(mb, f"{name}_body", [metal, paper], root, coll)
    return root


def drum(location, *, kind: str = "bass", rotation_z: float = 0.0, shell_color: str = "#c8463e",
         rim_color: str = "#e7c25c", head_color: str = "#f4efe3", seed: int = 0, name: str = "drum", coll=None):
    """Bass drum on its side (stand) or a snare on a stand."""
    root, coll = _root(name, location, rotation_z, coll)
    shell = M.painted_wood(shell_color, seed=seed, name=f"{name}_shell", grain_axis="X")
    rim = M.painted_metal(rim_color, seed=seed, name=f"{name}_rim")
    head = M.fabric(head_color, seed=seed, name=f"{name}_head", variation=0.1)
    mb = MeshBuilder()
    if kind == "bass":
        r, d = 0.33, 0.4
        rot = Matrix.Rotation(math.pi / 2, 4, "X")
        c = Matrix.Translation((0, d / 2, r + 0.06)) @ rot
        mb.cylinder(r, d, (0, 0, 0), segments=28, mat=0, matrix=c, cap_top=False, cap_bottom=False)
        for z in (0.0, d - 0.04):
            mb.cylinder(r + 0.012, 0.04, (0, 0, z), segments=28, mat=1, matrix=c, cap_top=False, cap_bottom=False)
        mb.cylinder(r - 0.005, 0.002, (0, 0, -0.001), segments=28, mat=2, matrix=c)
        mb.cylinder(r - 0.005, 0.002, (0, 0, d - 0.001), segments=28, mat=2, matrix=c)
        for sx in (-1, 1):
            tube(mb, [(sx * 0.2, 0.0, 0.1), (sx * 0.35, -0.05, 0.0)], 0.008, sides=4, mat=1)
    else:
        r, d, h = 0.18, 0.15, 0.62
        for k in range(3):
            a = 2 * math.pi * k / 3
            tube(mb, [(0, 0, 0.25), (0.25 * math.cos(a), 0.25 * math.sin(a), 0.0)], 0.007, sides=4, mat=1)
        tube(mb, [(0, 0, 0), (0, 0, h)], 0.009, sides=5, mat=1)
        mb.cylinder(r, d, (0, 0, h), segments=24, mat=0)
        mb.cylinder(r + 0.008, 0.02, (0, 0, h + d - 0.01), segments=24, mat=1)
        mb.cylinder(r - 0.004, 0.002, (0, 0, h + d), segments=24, mat=2)
    _finish(mb, f"{name}_body", [shell, rim, head], root, coll)
    return root


def brass(location, *, kind: str = "tuba", rotation_z: float = 0.0, color: str = "#e3c165", seed: int = 0,
          name: str = "brass", coll=None):
    """Brass instrument silhouette resting on a stand: "tuba" (big upright bell) or "trumpet" (small, on a peg)."""
    root, coll = _root(name, location, rotation_z, coll)
    metal = M.painted_metal(color, seed=seed, name=f"{name}_metal", roughness=0.32)
    stand = M.painted_metal("#9aa3ad", seed=seed + 1, name=f"{name}_stand")
    mb = MeshBuilder()
    if kind == "tuba":
        s = 1.0
        bell = [(0.06 * s, 0.0), (0.07 * s, 0.25 * s), (0.1 * s, 0.45 * s), (0.17 * s, 0.6 * s), (0.27 * s, 0.68 * s),
                (0.3 * s, 0.7 * s)]
        mb.revolve(bell, (0.05, 0.0, 0.45), theta0=0.0, theta1=2 * math.pi, segments=24, mat=0)
        coil = [(0.05 + 0.16 * math.cos(a), 0.0, 0.45 + 0.16 * math.sin(a)) for a in
                [math.pi * k / 12 for k in range(-6, 19)]]
        tube(mb, coil, 0.04, sides=10, mat=0)
        for k in range(3):
            mb.cylinder(0.018, 0.12, (-0.05 + k * 0.05, -0.05, 0.62), segments=8, mat=0)
        for k in range(3):
            a = 2 * math.pi * k / 3
            tube(mb, [(0.05, 0, 0.35), (0.05 + 0.28 * math.cos(a), 0.28 * math.sin(a), 0.0)], 0.008, sides=4, mat=1)
    else:
        tube(mb, [(0, 0, 0), (0, 0, 0.75)], 0.01, sides=6, mat=1)
        for k in range(3):
            a = 2 * math.pi * k / 3
            tube(mb, [(0, 0, 0.2), (0.2 * math.cos(a), 0.2 * math.sin(a), 0.0)], 0.007, sides=4, mat=1)
        bell = [(0.012, 0.0), (0.016, 0.2), (0.03, 0.3), (0.06, 0.35), (0.065, 0.355)]
        mb.revolve(bell, (0.0, 0.0, 0.75), theta0=0.0, theta1=2 * math.pi, segments=18, mat=0)
        tube(mb, [(0.0, 0.0, 0.75), (0.0, -0.05, 0.7), (0.0, -0.08, 0.6), (0.0, -0.05, 0.5)], 0.012, sides=8,
             mat=0)
    _finish(mb, f"{name}_body", [metal, stand], root, coll)
    return root


# ---------------------------------------------------------------------------------------------------------------
# Birds
# ---------------------------------------------------------------------------------------------------------------

def birds(center, *, count: int = 4, spread=(20.0, 6.0, 4.0), wingspan: float = 0.7, color: str = "#eeece6",
          radii=(8.0, 3.0, 1.2), flap_period_s: float = 0.35, seed: int = 0, mask=None, name: str = "birds",
          coll=None, loop_frames: Optional[int] = None):
    """A few distant birds (gull-like light silhouettes) on closed periodic flight paths, flapping wings.
    Keep them far (> 25 m) and away from the seam band: paths are shrunk by the mask."""
    root, coll = _root(name, (0.0, 0.0, 0.0), 0.0, coll)
    rnd = random.Random(seed * 41 + 2)
    mat = M.flat(color, name=f"{name}_feathers", roughness=0.8)
    for i in range(count):
        mb = MeshBuilder()
        s = wingspan / 2
        verts = [(0, 0.12 * s, 0), (0, -0.18 * s, 0), (-s, 0.0, 0.08 * s), (s, 0.0, 0.08 * s), (-0.5 * s, 0.05 * s, 0.04 * s),
                 (0.5 * s, 0.05 * s, 0.04 * s)]
        faces = [(0, 4, 2), (4, 1, 2), (0, 3, 5), (5, 3, 1)]
        mb.add(verts, faces, 0)
        obj = _finish(mb, f"{name}_{i}", [mat], root, coll, keep_order=True)
        c = (center[0] + rnd.uniform(-1, 1) * spread[0], center[1] + rnd.uniform(-1, 1) * spread[1],
             center[2] + rnd.uniform(-1, 1) * spread[2])
        animation.flap_shape_key(obj, lambda co: (co[0], co[1], co[2] + 0.6 * abs(co[0])), period_s=flap_period_s,
                                 loop_frames=loop_frames, phase0=rnd.uniform(0, 2 * math.pi))
        animation.loop_path(obj, center=c, radii=tuple(r * rnd.uniform(0.7, 1.2) for r in radii), cycles=1,
                            seed=seed + i, mask=mask, loop_frames=loop_frames)
    return root
