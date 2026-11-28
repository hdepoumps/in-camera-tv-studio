"""Build scene.blend of `fanfa-arena-balcony` (runs INSIDE Blender, ARCHITECTURE.md §11-13, blender/README.md).

A balcony box at the top of the stands of a south-west France bullring on a festival day (inspired by the
Plumaçon arenas in Mont-de-Marsan, generic): the presenter sits on the balcony; behind them a cream iron railing
with a red festival drape and a post lantern; across the sand ring the far stands (red barrier, light ochre
tiers, festive banners, white arcaded gallery under a tiled roof with flags on tall masts); beyond, plane trees and
the town's rooftops; a sunny sky with slow clouds and a few distant birds; strings of pennants overhead.

Composition (assumed pose, f = 3200 px, camera 1.15 m above the floor, 2.35 m from the panel): everything is placed
by its elevation seen from the eye. Seam +7.6 deg (row ~532), head top ~+6.3 deg, shoulders ~-2.3 deg.
- far roof ridge ~+4 deg, arcade 0..+3 deg (each side of the face), tiers -5..0 deg (beside the shoulders);
- the seam band (+6.5..+8.7 deg) is plain sky: clouds are static there, nothing moves within ~3 deg of it;
- moving things above the seam stay above ~+11 deg (pennants, flags on masts, birds); tree crowns that cross the
  seam at the frame edges are damped by the seam band mask.

Run by `studio.render.blender.BlenderEngine` (build job, `blender/` on sys.path) or by hand:

    blender -b --factory-startup --python-exit-code 1 --python scenes/fanfa-arena-balcony/build.py -- \
        [--config cfg.json] --out scenes/fanfa-arena-balcony/scene.blend [--preview p.png] [--report r.json]

`--preview` renders a quick camera-view thumbnail (assumed camera, EEVEE), `--report` writes a JSON report
(state loop closure, material palettes, Pixal3D slots, timings). gltf slots of scene.json with a `src` that
exists are imported with `pixal3d.import_glb`; otherwise a procedural stand-in is built.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, "blender") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "blender"))

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from vs_blender.toolkit import (AUTHORED_STRENGTH, RELIGHT_ROLE, animation as AN, architecture as A,  # noqa: E402
                                checks, materials as M, pixal3d, props as P, scene_io, sky, tv_to_blender)
from vs_blender.toolkit.scene_io import MeshBuilder  # noqa: E402

T_START = time.time()

# ---------------------------------------------------------------------------------------------------------------
# Palette (Fanfa: cream, gold, reds, white) and layout constants (metres, Blender axes)
# ---------------------------------------------------------------------------------------------------------------
CREAM, GOLD, RED_LIGHT, WHITE = "#fcf3dc", "#efc457", "#e8433f", "#ffffff"   # dark red #9b151e: L* 33, unused

EYE_ABOVE_SAND_M = 7.0       # camera height above the sand: the balcony floor is ~5.9 m above the ring
CENTER_DISTANCE_M = 34.0     # camera -> ring centre (horizontal)
RING_RADIUS_M = 25.0         # sand ring radius (50 m ring)
TIERS, TIER_RISE, TIER_DEPTH = 12, 0.45, 0.8
BARRIER_H, CALLEJON_W, WALL_H, BARRIER_T = 1.35, 1.5, 1.9, 0.07
GALLERY_H, GALLERY_D = 3.0, 2.8
TOWN_ABOVE_SAND_M = 3.0      # the ring is sunk below the street level
RAILING_Y = 1.0              # balcony railing, 1 m behind the panel (near layer)
RAILING_HEIGHT = 1.0
LANTERN_H = 0.36            # post lantern on the railing, right of the head
LANTERN_MODEL_H = 0.45      # Pixal3D lantern on its own cream pedestal (about 40 % of its height); 0.60 put the
                            # finial into the seam band of the camera view
DRAPE_H = 0.66              # festival drape hung over the railing, left of the presenter
DRAPE_MIN_LSTAR = 45.0      # albedo floor of the drape model (above the scene's 30): its deep folds stay light
DOOR_THETA_DEG = -16.0      # gate in the far barrier (left of the presenter's shoulders)


# ---------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------

def _extra_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i, a in enumerate(argv):
        if a in ("--preview", "--report") and i + 1 < len(argv):
            out[a[2:]] = argv[i + 1]
    return out


def _scene_json():
    with open(os.path.join(HERE, "scene.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _build_config(cfg):
    """The toolkit config, always with this scene's scene.json (loop_frames / fps of its blender section)."""
    scene = _scene_json()
    if not cfg:
        return {"scene": scene}
    if isinstance(cfg.get("config"), dict) or "scene" in cfg:
        out = dict(cfg)
        out.setdefault("scene", scene)
        return out
    return {"config": cfg, "scene": scene}


def _slot_src(scene, slot_id):
    """Absolute path of a gltf slot's model when its `src` is set and the file exists, else None."""
    def walk(objs):
        for o in objs:
            yield o
            yield from walk(o.get("children", []))
    for o in walk(scene.get("objects", [])):
        if o.get("id") == slot_id and o.get("type") == "gltf" and o.get("src"):
            p = os.path.join(HERE, o["src"])
            return p if os.path.isfile(p) else None
    return None


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------

def arc(center, r, theta, z):
    """Point of the ring frame: theta = 0 towards +y (away from the camera), positive towards +x."""
    return (center[0] + r * math.sin(theta), center[1] + r * math.cos(theta), z)


def elevation_deg(frame, p):
    c = frame.camera_center
    d = (p[0] - c[0], p[1] - c[1], p[2] - c[2])
    return math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))


def two_tone(mat, riser_tint):
    """Darker, warmer risers than treads (normal z < 0.5): the stands read as steps from 70 m. The tint
    multiplies the base colour in linear light; the tinted palette is added to `vs_palette`."""
    nt = mat.node_tree
    bsdf = next(nd for nd in nt.nodes if nd.type == "BSDF_PRINCIPLED")
    sock = bsdf.inputs["Base Color"]
    src = sock.links[0].from_socket if sock.links else None
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], sep.inputs[0])
    riser = nt.nodes.new("ShaderNodeMath")
    riser.operation = "LESS_THAN"
    riser.inputs[1].default_value = 0.5
    nt.links.new(sep.outputs["Z"], riser.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    nt.links.new(riser.outputs[0], mix.inputs["Factor"])
    if src is not None:
        nt.links.new(src, mix.inputs["A"])
    else:
        mix.inputs["A"].default_value = sock.default_value
    mix.inputs["B"].default_value = (*riser_tint, 1.0)
    nt.links.new(mix.outputs["Result"], sock)
    pal = list(mat.get("vs_palette", []))
    tinted = []
    for h in pal:
        lin = M.to_linear(M.hex_to_srgb(h))
        tinted.append(M.srgb_to_hex(M.to_srgb([c * t for c, t in zip(lin, riser_tint)])))
    mat["vs_palette"] = pal + tinted
    return mat


def pennant_line(a, b, *, sag, flag_width, flag_height, spacing, colors, wind, period_s, seed, mask, name,
                 rows=6):
    """String of triangular pennants with straight edges (a finer version of props.bunting for the near
    field, where the stepped cell outline of the toolkit's grid would show): same catenary and wind model."""
    root = scene_io.empty(name, (0.0, 0.0, 0.0), coll=scene_io.collection("Props"))
    root["vs_prop"] = name
    coll = scene_io.collection("Props")
    mats = [M.fabric(c, seed=seed + i, name=f"{name}_fabric_{i}") for i, c in enumerate(colors)]
    mats.append(M.fabric("#efe6d2", seed=seed + 9, name=f"{name}_cord", variation=0.1))
    cord = len(mats) - 1
    va, vb = Vector(a), Vector(b)
    chord = vb - va
    length = chord.length
    th = Vector((chord.x, chord.y, 0.0)).normalized()
    up = Vector((0.0, 0.0, 1.0))
    yv = up.cross(th)
    ck = math.cosh(1.4)

    def cord_at(u):
        f = (math.cosh(1.4 * (2 * u - 1)) - ck) / (ck - 1.0)
        p = va.lerp(vb, u)
        return Vector((p.x, p.y, p.z + sag * f))

    mb = MeshBuilder()
    P.tube(mb, [tuple(cord_at(i / 32)) for i in range(33)], 0.005, sides=5, mat=cord)
    n_flags = max(1, int((length - spacing * 0.5) / spacing))
    for i in range(n_flags):
        u = (i + 0.5) / n_flags
        p = cord_at(u) - up * 0.004
        verts, faces = [], []
        for j in range(rows + 1):
            t = j / rows
            half = 0.5 * flag_width * (1.0 - t)
            for k in (-1.0, 0.0, 1.0):
                verts.append(tuple(p + th * (k * half) - up * (flag_height * t)))
        for j in range(rows):
            r0, r1 = 3 * j, 3 * (j + 1)
            faces.append((r0, r0 + 1, r1 + 1, r1))
            faces.append((r0 + 1, r0 + 2, r1 + 2, r1 + 1))
        mb.add(verts, faces, mat=i % len(colors))
    obj = mb.to_object(f"{name}_line", mats, coll=coll, parent=root, merge_distance=None)
    bpy.context.view_layer.update()

    def weight(co):
        v = Vector(co)
        uu = max(0.0, min(1.0, (v - va).dot(chord) / (length * length)))
        depth = max(0.0, cord_at(uu).z - v.z) / flag_height
        return 0.35 * math.sin(math.pi * uu) + depth

    AN.wind_shape_keys(obj, amplitude_m=0.04 * wind, direction=tuple(yv), weight=weight, wave_axis=tuple(th),
                       wavelength_m=2.5, period_s=period_s, harmonics=2, gust=0.35, seed=seed, mask=mask,
                       name="wind")
    return root


def make(mb, name, mats, coll, parent=None, bevel=0.0, smooth=False):
    obj = mb.to_object(name, list(mats), coll=coll, parent=parent, smooth=smooth)
    if bevel:
        scene_io.add_bevel(obj, bevel)
    return obj


# ---------------------------------------------------------------------------------------------------------------
# Far side: the arena
# ---------------------------------------------------------------------------------------------------------------

def build_arena(frame, sand_z, center):
    root = A.arena_tiers(
        frame, radius=RING_RADIUS_M, location=(center[0], center[1], sand_z), span_deg=(-115.0, 115.0),
        barrier_height=BARRIER_H, callejon_width=CALLEJON_W, wall_height=WALL_H, tiers=TIERS, tier_rise=TIER_RISE,
        tier_depth=TIER_DEPTH, aisles_deg=(-54.0, -36.0, -18.0, 0.0, 18.0, 36.0, 54.0),
        burladeros_deg=(-34.0, 34.0, -70.0, 70.0), gallery=True, gallery_height=GALLERY_H, gallery_depth=GALLERY_D,
        column_spacing_m=3.3, roof=True, roof_overhang=1.0, sand_floor=True, seed=11, name="arena",
        colors={"sand": "#efdcb4", "barrier": "#cf4a40", "rail": GOLD, "wall": "#f4ead2", "tiers": "#e4cca2",
                "stairs": "#f6eddb", "columns": "#fdf8ec", "arches": "#fbf3e2", "gallery_wall": "#fbf1dc",
                "roof": "#cc7a52", "ceiling": "#ddb98e"})
    two_tone(bpy.data.materials["arena_tiers"], (0.93, 0.84, 0.72))
    # Same radii as the builder (architecture.arena_tiers)
    r_tiers = RING_RADIUS_M + BARRIER_T + CALLEJON_W + 0.35 + TIERS * TIER_DEPTH
    z_gallery = WALL_H + TIERS * TIER_RISE + TIER_RISE * 0.5
    r_col = r_tiers + 0.45
    r_back = r_col + GALLERY_D
    band_top = z_gallery + GALLERY_H + 0.5
    ridge = band_top + 1.3
    coll = scene_io.collection("arena")
    t0, t1 = math.radians(-115.0), math.radians(115.0)
    seg = int(abs(t1 - t0) / math.radians(2.0))

    # Gallery parapet (balustrade wall with a gold cap) along the front edge of the gallery floor.
    mb = MeshBuilder()
    r0, r1 = r_tiers + 0.02, r_tiers + 0.24
    mb.revolve([(r0, z_gallery - 0.02), (r0, z_gallery + 0.92), (r1, z_gallery + 0.92), (r1, z_gallery - 0.02)],
               (0.0, 0.0, 0.0), theta0=t0, theta1=t1, segments=seg, mats=[0, 0, 0])
    mb.revolve([(r0 - 0.04, z_gallery + 0.92), (r0 - 0.04, z_gallery + 1.0), (r1 + 0.04, z_gallery + 1.0),
                (r1 + 0.04, z_gallery + 0.92)], (0.0, 0.0, 0.0), theta0=t0, theta1=t1, segments=seg, mats=[1, 1, 1])
    make(mb, "arena_parapet", [M.plaster("#f7eedb", seed=31, name="arena_parapet"),
                               M.painted_wood(GOLD, seed=32, name="arena_parapet_cap", grain_axis="X")],
         coll, parent=root, bevel=0.01)

    # Painted lines on the sand (tercio circles), a millimetre above the sand (no coplanar faces).
    mb = MeshBuilder()
    for rr in (RING_RADIUS_M - 7.0, RING_RADIUS_M - 9.0):
        mb.revolve([(rr - 0.06, 0.003), (rr + 0.06, 0.003)], (0.0, 0.0, 0.0), theta0=0.0, theta1=2 * math.pi,
                   segments=144)
    make(mb, "arena_sand_lines", [M.flat("#f8f2e6", name="arena_sand_lines")], coll, parent=root)

    return {"root": root, "r_tiers": r_tiers, "z_gallery": z_gallery, "r_col": r_col, "r_back": r_back,
            "band_top": band_top, "ridge": ridge}


def build_banners(frame, sand_z, center, arena, calm):
    """Festive banners hanging from the gallery parapet over the top tiers (every other column bay)."""
    roots = []
    r = arena["r_tiers"] - 0.03
    z_top = sand_z + arena["z_gallery"] + 0.98
    colors = [(RED_LIGHT, GOLD), (GOLD, RED_LIGHT), (CREAM, RED_LIGHT)]
    for k, deg in enumerate((-37.0, -26.0, -15.5, -5.0, 5.0, 15.5, 26.0, 37.0)):
        th = math.radians(deg)
        w, h = 1.2, 1.7
        p = Vector(arc(center, r, th, z_top))
        tangent = Vector((math.cos(th), -math.sin(th), 0.0))
        top_left = p - tangent * (w / 2.0)
        roots.append(P.banner(tuple(top_left), width=w, height=h, colors=colors[k % 3], rod_color=GOLD,
                              facing_deg=-deg, wind=0.35, period_s=4.2, seed=40 + k, mask=calm,
                              name=f"stand_banner_{k}"))
    return roots


def build_wall_banners(frame, sand_z, center, calm):
    """Small festival banners hung over the contrabarrera wall (top of the callejon)."""
    roots = []
    r = RING_RADIUS_M + BARRIER_T + CALLEJON_W - 0.03
    z_top = sand_z + WALL_H + 0.02
    colors = [(GOLD, RED_LIGHT), (RED_LIGHT, CREAM), (CREAM, GOLD)]
    for k, deg in enumerate((-31.0, -22.0, -13.0, -4.5, 4.5, 13.0, 22.0, 31.0)):
        th = math.radians(deg)
        w = 1.4
        p = Vector(arc(center, r, th, z_top))
        tangent = Vector((math.cos(th), -math.sin(th), 0.0))
        roots.append(P.banner(tuple(p - tangent * (w / 2.0)), width=w, height=0.95, colors=colors[k % 3],
                              rod_color=GOLD, facing_deg=-deg, wind=0.25, period_s=3.8, seed=120 + k, mask=calm,
                              name=f"wall_banner_{k}"))
    return roots


def build_barrier_door(frame, scene, sand_z, center):
    """Double gate in the far barrier (gltf slot "barrier-door"), facing the ring centre."""
    th = math.radians(DOOR_THETA_DEG)
    base = arc(center, RING_RADIUS_M - 0.06, th, sand_z)
    rot = (0.0, 0.0, -th)
    src = _slot_src(scene, "barrier-door")
    coll = scene_io.collection("arena")
    if src:
        return pixal3d.import_glb(src, 1.4, base, rot, name="barrier_door", coll=coll)
    root = scene_io.empty("barrier_door", base, rot, coll=coll)
    red = M.painted_wood("#d9573f", seed=130, name="barrier_door_leaves", grain_axis="Z")
    gold = M.painted_metal(GOLD, seed=131, name="barrier_door_iron", roughness=0.5)
    mb = MeshBuilder()
    for sx in (-1, 1):
        cx = sx * 0.555
        mb.box((1.08, 0.06, 1.38), (cx, 0.0, 0.01), mat=0, anchor="bottom")
        for zz in (0.12, 1.22):
            mb.box((1.0, 0.02, 0.07), (cx, -0.04, zz), mat=1, anchor="bottom")
        for xx in (-0.47, 0.47):
            mb.box((0.06, 0.02, 1.17), (cx + xx, -0.04, 0.12), mat=1, anchor="bottom")
        mb.box((0.05, 0.02, 1.36), (cx, -0.04, 0.68), (0.0, sx * 0.72, 0.0), mat=1)
    make(mb, "barrier_door_leaves", [red, gold], coll, parent=root, bevel=0.005)
    root["vs_slot"] = "barrier-door"
    return root


def build_masts(frame, sand_z, center, arena, calm):
    """Tall flag masts on the far roof: the flags fly well above the seam band (about +11 deg)."""
    roots = []
    r = arena["r_back"] + 0.1
    z = sand_z + arena["ridge"] - 0.12
    stripes = [(RED_LIGHT, CREAM, RED_LIGHT), (GOLD, RED_LIGHT, GOLD), (CREAM, GOLD, CREAM)]
    for k, deg in enumerate((-32.0, -14.5, 14.5, 32.0)):
        th = math.radians(deg)
        base = arc(center, r, th, z)
        roots.append(P.flag(base, pole_height=10.5, size=(2.7, 1.8), stripes=stripes[k % 3], direction_deg=12.0,
                            pole_color="#f3efe6", wind=1.0, period_s=1.6, seed=60 + k, mask=calm,
                            name=f"roof_flag_{k}"))
    return roots


# ---------------------------------------------------------------------------------------------------------------
# Far background: plane trees and the town
# ---------------------------------------------------------------------------------------------------------------

def build_trees(frame, town_z, calm):
    cy = frame.camera_center[1]
    # Tall plane trees beside the frame (their crowns cross the seam only at the image edges, damped by the
    # seam band) and two lower ones behind the centre that just peek above the arena roof.
    spots = [(-17.0, 84.0, 19.0, 6.0, 1), (16.5, 82.0, 18.0, 5.8, 2), (-25.0, 93.0, 20.0, 6.4, 3),
             (24.5, 95.0, 19.5, 6.2, 4), (-7.0, 104.0, 13.0, 5.0, 5), (7.5, 102.0, 13.5, 5.2, 6),
             (-13.5, 110.0, 12.5, 5.0, 7), (14.0, 112.0, 12.0, 5.0, 8)]
    return [P.tree((x, cy + y, town_z), height=h, crown_radius=cr, trunk_radius=0.45, leaves=950,
                   bark_color="#d6c8a8", leaf_color="#a9c67e", wind=1.0, seed=s, mask=calm, name=f"plane_tree_{s}")
            for x, y, h, cr, s in spots]


def build_town(frame, town_z):
    """Simple blocks with tiled gable roofs; only their roofs peek above the arena roof (+4..+6 deg)."""
    cy = frame.camera_center[1]
    coll = scene_io.collection("town")
    walls = [M.plaster(c, seed=70 + i, name=f"town_wall_{i}") for i, c in
             enumerate(("#f4ede0", "#f1e3c8", "#f6efe2", "#efe2cf"))]
    roofs = [M.roof_tiles(c, seed=80 + i, name=f"town_roof_{i}") for i, c in
             enumerate(("#cc7a52", "#d38a5e", "#c9784f"))]
    mb = MeshBuilder()
    rows = [(-34.0, 118.0, 12.0, 11.0), (-21.0, 124.0, 13.0, 12.6), (-8.0, 130.0, 12.0, 9.0),
            (4.0, 126.0, 11.0, 12.0), (15.0, 121.0, 12.5, 9.5), (27.0, 128.0, 12.0, 12.8),
            (39.0, 119.0, 12.0, 10.0), (-27.0, 146.0, 14.0, 12.0), (-2.0, 150.0, 15.0, 15.0),
            (21.0, 147.0, 14.0, 14.5)]
    for k, (x, y, w, h) in enumerate(rows):
        d = 10.0
        wall_m = k % len(walls)
        mb.box((w, d, h), (x, cy + y, town_z), mat=wall_m, anchor="bottom")
        rh = 2.4
        z0 = town_z + h
        y0, y1 = cy + y - d / 2 - 0.5, cy + y + d / 2 + 0.5
        x0, x1 = x - w / 2 - 0.5, x + w / 2 + 0.5
        verts = [(x0, y0, z0), (x1, y0, z0), (x1, cy + y, z0 + rh), (x0, cy + y, z0 + rh),
                 (x0, y1, z0), (x1, y1, z0)]
        faces = [(0, 1, 2, 3), (3, 2, 5, 4), (0, 3, 4), (1, 5, 2)]
        mb.add(verts, faces, mat=len(walls) + k % len(roofs))
        mb.box((0.7, 0.7, 1.2), (x + w * 0.25, cy + y + 1.5, z0 + rh * 0.4), mat=wall_m, anchor="bottom")
    return make(mb, "town_blocks", walls + roofs, coll)


# ---------------------------------------------------------------------------------------------------------------
# Near layer: the balcony
# ---------------------------------------------------------------------------------------------------------------

def railing_ornament_mesh(mb, x, z0, mat):
    """A cream iron scroll panel (stand-in for the Pixal3D railing ornament): a ring with four C-scrolls."""
    y = RAILING_Y
    rr = 0.13
    ring = [(x + rr * math.cos(a), y, z0 + 0.5 + rr * math.sin(a))
            for a in [2 * math.pi * k / 24 for k in range(25)]]
    P.tube(mb, ring, 0.011, sides=6, mat=mat)
    for sx in (-1, 1):
        for sz in (-1, 1):
            pts = []
            for k in range(13):
                a = math.pi * 1.5 * k / 12
                r = 0.075 * (1.0 - 0.45 * k / 12)
                cx, cz = x + sx * 0.21, z0 + 0.5 + sz * 0.2
                pts.append((cx + sx * r * math.cos(a), y, cz + sz * r * math.sin(a)))
            P.tube(mb, pts, 0.009, sides=5, mat=mat)
    P.sphere(mb, (x, y, z0 + 0.5), 0.035, mat=mat + 1)


def build_balcony(frame, scene, calm):
    coll = scene_io.collection("balcony")
    fz = frame.floor_z
    iron = M.painted_metal("#f3ead6", seed=90, name="railing_iron", roughness=0.55)
    gold = M.painted_metal(GOLD, seed=91, name="railing_gold", roughness=0.5)
    tiles = M.brick("#dc9a72", mortar="#ecd9c0", brick_size=(0.3, 0.3), mortar_m=0.008, name="balcony_tiles",
                    variation=0.5)
    # Floor (terracotta tiles), 2 mm below the studio floor plane
    mb = MeshBuilder()
    mb.box((7.0, RAILING_Y + 0.4, 0.2), (0.0, (RAILING_Y + 0.4) / 2.0, fz - 0.102), mat=0)
    make(mb, "balcony_floor", [tiles], coll)

    # Railing: handrail, bottom rail, square balusters, posts with gold finials
    mb = MeshBuilder()
    y = RAILING_Y
    top = fz + RAILING_HEIGHT
    mb.box((6.0, 0.07, 0.055), (0.0, y, top - 0.055), mat=0, anchor="bottom")
    mb.box((6.0, 0.05, 0.04), (0.0, y, fz + 0.1), mat=0, anchor="bottom")
    mb.box((6.0, 0.03, 0.025), (0.0, y, top - 0.2), mat=0, anchor="bottom")
    x = -3.0
    while x <= 3.0 + 1e-6:
        mb.box((0.022, 0.022, RAILING_HEIGHT - 0.2), (x, y, fz + 0.14), mat=0, anchor="bottom")
        x += 0.12
    for px in (-2.7, -0.9, 0.9, 2.7):
        mb.box((0.07, 0.07, RAILING_HEIGHT), (px, y, fz), mat=0, anchor="bottom")
        P.sphere(mb, (px, y, top + 0.045), 0.04, mat=1)
    make(mb, "balcony_railing", [iron, gold], coll, bevel=0.004)

    # Railing ornaments (gltf slot "railing-ornament": one module, repeated in the panels between the posts)
    src = _slot_src(scene, "railing-ornament")
    for k, ox in enumerate((-1.8, 0.0, 1.8)):
        if src:
            pixal3d.import_glb(src, 0.5, (ox, y, fz + 0.25), (0.0, 0.0, 0.0), name=f"railing_ornament_{k}",
                               coll=coll)
        else:
            mb = MeshBuilder()
            railing_ornament_mesh(mb, ox, fz, 0)
            make(mb, f"railing_ornament_{k}", [iron, gold], coll)

    # Post lantern on the right of the head (gltf slot "lantern")
    lx, lz = 0.47, top
    src = _slot_src(scene, "lantern")
    if src:
        pixal3d.import_glb(src, LANTERN_MODEL_H, (lx, y, lz), (0.0, 0.0, 0.0), name="post_lantern", coll=coll)
    else:
        lamp_glass = M.emissive("#ffe2ad", 1.2, name="post_lantern_glass", base="#fbeccc")
        mb = MeshBuilder()
        q = LANTERN_H / 0.47
        mb.box((0.11 * q, 0.11 * q, 0.04 * q), (lx, y, lz), mat=0, anchor="bottom")
        mb.cylinder(0.025 * q, 0.06 * q, (lx, y, lz + 0.04 * q), segments=8, mat=0)
        mb.cylinder(0.08 * q, 0.04 * q, (lx, y, lz + 0.1 * q), segments=6, mat=0)
        mb.cylinder(0.075 * q, 0.2 * q, (lx, y, lz + 0.14 * q), segments=6, radius_top=0.095 * q, mat=2,
                    cap_top=False)
        for k in range(6):
            a = 2 * math.pi * k / 6
            P.tube(mb, [(lx + 0.078 * q * math.cos(a), y + 0.078 * q * math.sin(a), lz + 0.14 * q),
                        (lx + 0.098 * q * math.cos(a), y + 0.098 * q * math.sin(a), lz + 0.34 * q)], 0.007,
                   sides=4, mat=0)
        mb.cylinder(0.12 * q, 0.09 * q, (lx, y, lz + 0.34 * q), segments=6, radius_top=0.02 * q, mat=0)
        P.sphere(mb, (lx, y, lz + 0.45 * q), 0.022 * q, mat=1)
        lantern = make(mb, "post_lantern", [gold, gold, lamp_glass], coll)
        lantern["vs_slot"] = "lantern"
        # gentle glow flicker of the glass only (no lamp: daylight); damped by the seam band
        _flicker_emission(lamp_glass, frame, calm, (lx, y, lz + 0.5 * LANTERN_H))

    # Festival drape on the left part of the railing (gltf slot "banner")
    src = _slot_src(scene, "banner")
    if src:
        drape = pixal3d.import_glb(src, DRAPE_H, (-0.72, y - 0.06, top + 0.02 - DRAPE_H), (0.0, 0.0, 0.0),
                                   name="railing_drape", coll=coll, min_lstar=DRAPE_MIN_LSTAR)
        # its deep folds shadowed themselves down to L* 9 on the TV image: no shadow casting, lighter albedo floor
        for part in drape.children_recursive:
            if part.type == "MESH":
                part.visible_shadow = False
    else:
        P.banner((-1.08, y - 0.05, top + 0.02), width=0.72, height=DRAPE_H, colors=(RED_LIGHT, GOLD), rod_color=GOLD,
                 wind=0.25, period_s=3.6, seed=95, mask=calm, name="railing_drape", coll=coll)


def _flicker_emission(mat, frame, calm, at):
    bsdf = next((nd for nd in mat.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    s0 = bsdf.inputs["Emission Strength"].default_value
    amount = 0.05 * AN.mask_value(calm, [at])
    n = frame.loop_frames
    AN.bake(mat.node_tree, f'nodes["{bsdf.name}"].inputs["Emission Strength"].default_value',
            lambda f: s0 * (1.0 + amount * AN.periodic_noise(f, n, 7, radius=3.0, octaves=3)), loop_frames=n)


def build_bunting(frame, calm):
    """Strings of pennants overhead (hung from the box's awning, out of frame): the top ~12 % of the image."""
    lines = [((-2.6, 0.55, 1.34), (2.6, 0.75, 1.31), 0.2, 0.2, 0.27, 1),
             ((-2.8, 2.1, 1.86), (2.8, 2.5, 1.95), 0.32, 0.24, 0.32, 2),
             ((-4.2, 5.6, 3.05), (4.4, 6.3, 3.2), 0.5, 0.26, 0.36, 3)]
    roots = []
    for a, b, sag, fw, fh, s in lines:
        roots.append(pennant_line(a, b, sag=sag, flag_width=fw, flag_height=fh, spacing=fw * 1.45,
                                  colors=(RED_LIGHT, CREAM, GOLD, WHITE), wind=0.9, period_s=2.5, seed=100 + s,
                                  mask=calm, name=f"bunting_{s}"))
    return roots


# ---------------------------------------------------------------------------------------------------------------
# Light and sky
# ---------------------------------------------------------------------------------------------------------------

def build_lights(frame, calm):
    coll = scene_io.collection("Lights")
    key = sky.key_light(azimuth_deg=-35.0, elevation_deg=38.0, strength=1.7, temperature_k=5200.0, angle_deg=1.5,
                        coll=coll)
    sky.physical_sky(top="#b9d5ee", bottom="#f6ecd8", weight=0.55, strength=0.85)
    sky.clouds(coverage=0.42, softness=0.14, opacity=0.8, size_m=650.0, altitude_m=1400.0, drift=(0.1, 0.03),
               seed=5, mask=calm)
    add_relight_tint(bpy.context.scene.world)
    # Shadowless sky fill from the opposite side: lifts the gallery interior and the shaded faces far away
    # (an area fill near the camera would not reach 70 m). Follows the ambient multiplier of the relight.
    _ambient_sun("SKY_FILL", 0.4, "#eef0f2", sky.direction_from_angles(40.0, 50.0), coll)
    # Warm bounce of the sunlit sand ring towards the far stands (lights the arcade and the eaves from below).
    _ambient_sun("SAND_BOUNCE", 0.6, "#f8e2bc", sky.direction_from_angles(0.0, -12.0), coll)
    return key


RELIGHT_TINT_NODE = "VS_AMBIENT_TINT"     # node name looked up by vs_blender/relight.apply_world


def add_relight_tint(world):
    """Insert the relight's ambient tint node between the sky and the world Background (identity until relit).

    Work-around: `vs_blender/relight.apply_world` creates a Mix node and addresses its sockets as
    inputs["Factor_Float"] / ["A_Color"] / ["B_Color"], which fails on Blender 5.3 (KeyError). When a node named
    VS_AMBIENT_TINT already exists it only sets inputs["B_Color"], so this scene provides one: a group node whose
    sockets carry exactly those names (Result = A x B)."""
    ng = bpy.data.node_groups.get("VS_AmbientTint") or bpy.data.node_groups.new("VS_AmbientTint", "ShaderNodeTree")
    ng.nodes.clear()
    for item in list(ng.interface.items_tree):
        ng.interface.remove(item)
    a_in = ng.interface.new_socket(name="A_Color", in_out="INPUT", socket_type="NodeSocketColor")
    b_in = ng.interface.new_socket(name="B_Color", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Result_Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    a_in.default_value = (1.0, 1.0, 1.0, 1.0)
    b_in.default_value = (1.0, 1.0, 1.0, 1.0)
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    mul = ng.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    ng.links.new(gi.outputs["A_Color"], mul.inputs[0])
    ng.links.new(gi.outputs["B_Color"], mul.inputs[1])
    ng.links.new(mul.outputs["Vector"], go.inputs["Result_Color"])
    nt = world.node_tree
    bg = nt.nodes["WORLD_BACKGROUND"]
    color = bg.inputs["Color"]
    src = color.links[0].from_socket
    node = nt.nodes.new("ShaderNodeGroup")
    node.node_tree = ng
    node.name = node.label = RELIGHT_TINT_NODE
    nt.links.new(src, node.inputs["A_Color"])
    nt.links.new(node.outputs["Result_Color"], color)
    node.inputs["B_Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    return node


def _ambient_sun(name, energy, color_hex, direction_tv, coll):
    """Shadowless SUN lamp following the relight ambient multiplier (relight_role = "ambient")."""
    data = bpy.data.lights.new(name, "SUN")
    data.energy = float(energy)
    lin = M.to_linear(M.hex_to_srgb(color_hex))
    data.color = tuple(c / max(lin) for c in lin)
    data.use_shadow = False
    data.angle = math.radians(30.0)
    obj = bpy.data.objects.new(name, data)
    scene_io.link(obj, coll)
    d = Vector(tv_to_blender(direction_tv)).normalized()
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = d.to_track_quat("Z", "Y")
    obj.location = d * 20.0
    for t in (obj, data):
        t[AUTHORED_STRENGTH] = float(energy)
    obj[RELIGHT_ROLE] = "ambient"
    return obj


def render_settings(scene):
    e = scene.eevee
    for attr, val in (("use_shadows", True), ("shadow_ray_count", 2), ("shadow_step_count", 8),
                      ("use_raytracing", True), ("use_fast_gi", True), ("fast_gi_distance", 12.0),
                      ("shadow_resolution_scale", 1.0), ("gi_diffuse_bounces", 2)):
        if hasattr(e, attr):
            try:
                setattr(e, attr, val)
            except (TypeError, AttributeError, ValueError):
                pass
    if hasattr(scene, "cycles"):
        scene.cycles.use_animated_seed = False
        scene.cycles.max_bounces = 6


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def save_blend_clean(path):
    """Save the scene and everything it uses with `bpy.data.libraries.write`: unlike `wm.save_as_mainfile`, the file
    carries no window-manager / file-browser state (that state holds the user's home folder, and this .blend is
    committed to a public repository). Opened in Blender, the file's only scene is the active one."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    bpy.data.libraries.write(path, {bpy.context.scene}, fake_user=False, compress=True)
    return path


def main():
    cfg_in, out = scene_io.load_build_args()
    extra = _extra_args()
    cfg = _build_config(cfg_in)
    scene_json = cfg["scene"]
    frame = scene_io.new_scene(cfg, name="fanfa-arena-balcony")
    expected = int(scene_json["blender"]["loop_frames"])
    if frame.loop_frames != expected:
        raise RuntimeError(f"loop_frames {frame.loop_frames} != scene.json {expected}")
    calm = AN.SeamBand.from_frame(frame)
    cam = frame.camera_center
    sand_z = cam[2] - EYE_ABOVE_SAND_M
    town_z = sand_z + TOWN_ABOVE_SAND_M
    center = (0.0, cam[1] + CENTER_DISTANCE_M, sand_z)

    build_lights(frame, calm)
    arena = build_arena(frame, sand_z, center)
    build_banners(frame, sand_z, center, arena, calm)
    build_masts(frame, sand_z, center, arena, calm)
    build_wall_banners(frame, sand_z, center, calm)
    build_barrier_door(frame, scene_json, sand_z, center)
    build_trees(frame, town_z, calm)
    build_town(frame, town_z)
    # Ground of the park / streets under the trees, starting just behind the arena (never through the stands)
    mb = MeshBuilder()
    front = center[1] + arena["r_back"] + 1.0
    mb.box((260.0, 140.0, 0.2), (0.0, front + 70.0, town_z - 0.101), mat=0)
    make(mb, "town_ground", [M.stone("#e6dcc6", seed=99, name="town_ground")], scene_io.collection("town"))
    build_balcony(frame, scene_json, calm)
    build_bunting(frame, calm)
    P.birds((0.0, cam[1] + 115.0, cam[2] + 25.5), count=5, spread=(22.0, 12.0, 3.0), wingspan=1.1,
            color="#f4f1ea", radii=(9.0, 4.0, 1.0), flap_period_s=0.4, seed=7, mask=calm, name="birds")
    render_settings(bpy.context.scene)
    scene_io.update()
    bpy.context.scene.frame_set(0)

    report = {"build_seconds": round(time.time() - T_START, 2), "loop_frames": frame.loop_frames,
              "fps": frame.fps, "camera_center": list(cam), "sand_z": sand_z,
              "elevations_deg": {
                  "far_barrier_top": elevation_deg(frame, arc(center, RING_RADIUS_M, 0.0, sand_z + BARRIER_H)),
                  "tiers_top": elevation_deg(frame, arc(center, arena["r_tiers"], 0.0,
                                                        sand_z + WALL_H + TIERS * TIER_RISE)),
                  "gallery_band_top": elevation_deg(frame, arc(center, arena["r_col"], 0.0,
                                                               sand_z + arena["band_top"])),
                  "roof_ridge": elevation_deg(frame, arc(center, arena["r_back"] + 0.3, 0.0, sand_z + arena["ridge"])),
                  "railing_top": elevation_deg(frame, (0.0, RAILING_Y, frame.floor_z + RAILING_HEIGHT)),
              }}
    if extra.get("preview"):
        t = time.time()
        scene_io.render_preview(extra["preview"], width=540, height=960, engine="BLENDER_EEVEE", samples=16)
        report["preview_seconds"] = round(time.time() - t, 2)
    if extra.get("report"):
        report["state_closure"] = checks.state_closure()
        report["motion"] = checks.motion_amplitude(list(range(0, frame.loop_frames + 1, 25)))
        report["materials"] = checks.material_palette_report()
        report["fallbacks"] = sorted(o.name for o in bpy.data.objects if o.get("vs_fallback"))
        key = bpy.data.objects["KEY_LIGHT"]
        report["key_light"] = {"type": key.data.type, "direction_tv": list(key["authored_direction_tv"]),
                               "temperature_k": float(key["authored_temperature_k"]),
                               "strength": float(key[AUTHORED_STRENGTH]), "animated": key.animation_data is not None}
        report["ambient_lights"] = sorted(o.name for o in bpy.data.objects if o.get(RELIGHT_ROLE) == "ambient")
        report["world_strength"] = float(bpy.context.scene.world[AUTHORED_STRENGTH])
        report["slots"] = {k: bool(_slot_src(scene_json, k)) for k in
                           ("railing-ornament", "lantern", "banner", "barrier-door")}
        with open(extra["report"], "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
    if out:
        save_blend_clean(out)
    print("VS_BUILD", json.dumps({k: report[k] for k in ("build_seconds", "elevations_deg")}))


main()
