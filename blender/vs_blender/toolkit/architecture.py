"""Parametric architecture builders (runs inside Blender), authored in metres in Blender axes.

Every builder returns a root Empty (placed at `location`, rotated by `rotation_z` radians about z) whose children
are merged meshes built with `scene_io.MeshBuilder` (one object per part, several material slots, box-projected
UVs in metres, bevel modifiers on hard edges). Materials come from `materials` with light default colours;
override any of them through `mats={"key": material}` (keys listed in each docstring).

Builders: `arena_tiers` (bullring stands), `facade` (south-west France / Basque house front), `street`
(paving, kerbs, sidewalks), `hemicycle` (assembly chamber), `tribune` (rostrum), `room_shell` (interior).
"""
from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

import bpy
from mathutils import Matrix, Vector

from . import materials as M
from . import scene_io
from .scene_io import MeshBuilder, to_matrix


def _mats(defaults: dict[str, Callable], overrides: Optional[dict]) -> dict:
    out = {}
    for k, make in defaults.items():
        out[k] = (overrides or {}).get(k) or make()
    return out


def _root(name: str, location, rotation_z: float, coll):
    root = scene_io.empty(name, location, (0.0, 0.0, rotation_z), coll=coll)
    root["vs_builder"] = name
    return root


def _obj(mb: MeshBuilder, name: str, mats: Sequence, root, coll, *, bevel: float = 0.0, smooth: bool = False,
         solidify: float = 0.0, orient_towards=None):
    if not mb.faces:
        return None
    obj = mb.to_object(name, list(mats), coll=coll, parent=root, smooth=smooth, orient_towards=orient_towards)
    if solidify:
        scene_io.add_solidify(obj, solidify)
    if bevel:
        scene_io.add_bevel(obj, bevel)
    return obj


def _arc_point(center, r, theta, ellipse=(1.0, 1.0), z=0.0):
    return (center[0] + r * ellipse[0] * math.sin(theta), center[1] + r * ellipse[1] * math.cos(theta),
            center[2] + z)


# ---------------------------------------------------------------------------------------------------------------
# Bullring stands
# ---------------------------------------------------------------------------------------------------------------

def arena_tiers(frame=None, *, radius: float = 11.0, barrier_distance_m: float = 4.0, ellipse=(1.0, 1.0),
                span_deg=(-80.0, 80.0), barrier_height: float = 1.35, callejon_width: float = 1.4,
                wall_height: float = 1.9, tiers: int = 10, tier_rise: float = 0.42, tier_depth: float = 0.8,
                aisles_deg: Sequence[float] = (-50.0, -20.0, 20.0, 50.0), burladeros_deg: Sequence[float] = (-28.0, 28.0),
                gallery: bool = True, gallery_height: float = 3.0, gallery_depth: float = 2.6,
                column_spacing_m: float = 3.2, roof: bool = True, roof_overhang: float = 0.9,
                sand_floor: bool = True, colors: Optional[dict] = None, mats: Optional[dict] = None,
                seed: int = 0, name: str = "arena", location=None, rotation_z: float = 0.0, coll=None):
    """Circular / elliptic bullring seen from the sand: red barrera with gold rail and burladeros, callejon,
    contrabarrera wall, stepped tiers with aisle stairs, arcaded gallery and a tiled roof canopy.

    The ring centre is placed so that the barrier's inner face crosses +y at `barrier_distance_m` behind the
    panel (override with `location`). Angles: 0 = +y (behind the TV), + towards +x. mats keys: sand, barrier,
    rail, wall, tiers, stairs, columns, arches, gallery_wall, roof, ceiling.
    """
    frame = frame or scene_io.current()
    c = {"sand": "#efdfbc", "barrier": "#c8463e", "rail": "#e7c25c", "wall": "#f2e6cc", "tiers": "#e6cda4",
         "stairs": "#efe2c8", "columns": "#f5ecdb", "arches": "#f1e2c4", "gallery_wall": "#f4e9d4",
         "roof": "#cc7a52", "ceiling": "#d9b48a"}
    c.update(colors or {})
    m = _mats({
        "sand": lambda: M.sand(c["sand"], seed=seed, name=f"{name}_sand"),
        "barrier": lambda: M.painted_wood(c["barrier"], seed=seed, name=f"{name}_barrier", grain_axis="X"),
        "rail": lambda: M.painted_wood(c["rail"], seed=seed + 1, name=f"{name}_rail", grain_axis="X"),
        "wall": lambda: M.plaster(c["wall"], seed=seed + 2, name=f"{name}_wall"),
        "tiers": lambda: M.sandstone(c["tiers"], seed=seed + 3, name=f"{name}_tiers"),
        "stairs": lambda: M.stone(c["stairs"], seed=seed + 4, name=f"{name}_stairs"),
        "columns": lambda: M.stone(c["columns"], seed=seed + 5, name=f"{name}_columns"),
        "arches": lambda: M.plaster(c["arches"], seed=seed + 6, name=f"{name}_arches"),
        "gallery_wall": lambda: M.plaster(c["gallery_wall"], seed=seed + 7, name=f"{name}_gallery_wall"),
        "roof": lambda: M.roof_tiles(c["roof"], seed=seed + 8, name=f"{name}_roof"),
        "ceiling": lambda: M.oiled_wood(c["ceiling"], seed=seed + 9, name=f"{name}_ceiling"),
    }, mats)
    coll = coll or scene_io.collection(name)
    if location is None:
        location = (0.0, barrier_distance_m - radius * ellipse[1], frame.floor_z)
    root = _root(name, location, rotation_z, coll)
    t0, t1 = (math.radians(a) for a in span_deg)
    seg = max(8, int(abs(t1 - t0) / math.radians(2.0)))
    O = (0.0, 0.0, 0.0)

    if sand_floor:
        mb = MeshBuilder()
        mb.revolve([(0.0, 0.0), (radius, 0.0)], O, theta0=0.0, theta1=2 * math.pi, segments=72, ellipse=ellipse)
        _obj(mb, f"{name}_sand", [m["sand"]], root, coll)

    # Barrier (barrera) with its rail, and the callejon floor.
    R = radius
    mb = MeshBuilder()
    bt = 0.07
    mb.revolve([(R, 0.0), (R, barrier_height), (R + bt, barrier_height), (R + bt, 0.0)], O, theta0=t0, theta1=t1,
               segments=seg, ellipse=ellipse, mats=[0, 0, 0])
    rail = [(R - 0.04, barrier_height), (R - 0.04, barrier_height + 0.07), (R + bt + 0.05, barrier_height + 0.07),
            (R + bt + 0.05, barrier_height)]
    mb.revolve(rail, O, theta0=t0, theta1=t1, segments=seg, ellipse=ellipse, mats=[1, 1, 1])
    base = [(R - 0.01, 0.0), (R - 0.01, 0.16), (R + 0.0, 0.16)]
    mb.revolve(base, O, theta0=t0, theta1=t1, segments=seg, ellipse=ellipse, mats=[1, 1])
    for a in burladeros_deg:
        th = math.radians(a)
        p = _arc_point(O, R - 0.55, th, ellipse)
        mb.box((1.9, 0.07, barrier_height + 0.25), p, (0.0, 0.0, -th), 0, anchor="bottom")
        mb.box((1.95, 0.1, 0.07), (p[0], p[1], barrier_height + 0.25), (0.0, 0.0, -th), 1, anchor="bottom")
    _obj(mb, f"{name}_barrier", [m["barrier"], m["rail"]], root, coll, bevel=0.008)

    # Callejon floor, contrabarrera, tiers (one revolved profile), gallery floor.
    rc = R + bt + callejon_width
    prof = [(R + bt, 0.0), (rc, 0.0), (rc, wall_height), (rc + 0.35, wall_height)]
    pm = [0, 1, 1]
    r, z = rc + 0.35, wall_height
    for _ in range(tiers):
        prof += [(r, z + tier_rise), (r + tier_depth, z + tier_rise)]
        pm += [2, 2]
        r += tier_depth
        z += tier_rise
    z_gallery = z + tier_rise * 0.5
    prof += [(r, z_gallery), (r + gallery_depth + 0.6, z_gallery)]
    pm += [2, 3]
    mb = MeshBuilder()
    mb.revolve(prof, O, theta0=t0, theta1=t1, segments=seg, ellipse=ellipse, mats=pm)
    # aisle stairs: half-rise steps in front of each tier riser
    for a in aisles_deg:
        th = math.radians(a)
        rr, zz = rc + 0.35, wall_height
        for _ in range(tiers):
            p = _arc_point(O, rr + tier_depth * 0.25, th, ellipse, zz)
            mb.box((1.1, tier_depth * 0.5, tier_rise * 0.5), p, (0.0, 0.0, -th), 4, anchor="bottom")
            rr += tier_depth
            zz += tier_rise
    stands = _obj(mb, f"{name}_stands", [m["sand"], m["wall"], m["tiers"], m["gallery_wall"], m["stairs"]], root,
                  coll, bevel=0.012)

    r_col = r + 0.45
    if gallery:
        # Columns
        mb = MeshBuilder()
        n_cols = max(2, int(abs(t1 - t0) * r_col / column_spacing_m))
        thetas = [t0 + (t1 - t0) * i / n_cols for i in range(n_cols + 1)]
        spring = z_gallery + gallery_height * 0.72
        top = z_gallery + gallery_height
        for th in thetas:
            p = _arc_point(O, r_col, th, ellipse, z_gallery)
            mb.cylinder(0.17, 0.25, p, segments=12, radius_top=0.15, mat=0)
            mb.cylinder(0.14, spring - z_gallery - 0.45, (p[0], p[1], p[2] + 0.25), segments=12, radius_top=0.12)
            mb.box((0.36, 0.36, 0.2), (p[0], p[1], spring - 0.2), (0.0, 0.0, -th), 0, anchor="bottom")
        _obj(mb, f"{name}_columns", [m["columns"]], root, coll, smooth=False)
        # Arch band above the columns (on the column circle), solidified
        mb = MeshBuilder()
        band_top = top + 0.5
        steps = 10
        for i in range(n_cols):
            a0, a1 = thetas[i], thetas[i + 1]
            pts_low, pts_high = [], []
            for k in range(steps + 1):
                u = k / steps
                th = a0 + (a1 - a0) * u
                arch_z = spring + (top - spring) * math.sqrt(max(0.0, 1.0 - (2 * u - 1) ** 2))
                pts_low.append(_arc_point(O, r_col, th, ellipse, arch_z))
                pts_high.append(_arc_point(O, r_col, th, ellipse, band_top))
            verts = pts_low + pts_high
            faces = [(k, k + 1, steps + 2 + k, steps + 1 + k) for k in range(steps)]
            mb.add(verts, faces, 0)
        _obj(mb, f"{name}_arches", [m["arches"]], root, coll, solidify=0.4, orient_towards=(0, 0, z_gallery))
        # Gallery back wall
        mb = MeshBuilder()
        r_back = r_col + gallery_depth
        mb.revolve([(r_back, z_gallery), (r_back, band_top + 0.9)], O, theta0=t0, theta1=t1, segments=seg,
                   ellipse=ellipse)
        _obj(mb, f"{name}_gallery_wall", [m["gallery_wall"]], root, coll)
    else:
        r_back, band_top = r_col, z_gallery + 0.6

    if roof:
        mb = MeshBuilder()
        eave = band_top - 0.15
        ridge = band_top + 0.9 + 0.4
        r_eave = r_col - roof_overhang
        mb.revolve([(r_eave, eave), (r_back + 0.3, ridge)], O, theta0=t0, theta1=t1, segments=seg, ellipse=ellipse)
        _obj(mb, f"{name}_roof", [m["roof"]], root, coll, solidify=0.06)
        mb = MeshBuilder()
        mb.revolve([(r_back + 0.3, ridge - 0.12), (r_eave + 0.02, eave - 0.1)], O, theta0=t0, theta1=t1,
                   segments=seg, ellipse=ellipse)
        # rafter ends under the eave
        n_raf = max(4, int(abs(t1 - t0) * r_col / 0.7))
        for i in range(n_raf + 1):
            th = t0 + (t1 - t0) * i / n_raf
            p = _arc_point(O, r_col - roof_overhang * 0.5, th, ellipse, eave - 0.16)
            mb.box((0.08, roof_overhang + 0.6, 0.12), p, (0.0, 0.0, -th), 0, anchor="bottom")
        _obj(mb, f"{name}_eaves", [m["ceiling"]], root, coll)
    root["vs_ring_center"] = list(location)
    root["vs_top_z"] = float(location[2] + band_top + 1.3)
    return root


# ---------------------------------------------------------------------------------------------------------------
# Facade (south-west France / Basque)
# ---------------------------------------------------------------------------------------------------------------

def facade(frame=None, *, width: float = 8.0, floors: int = 3, floor_heights: Optional[Sequence[float]] = None,
           bays: int = 3, depth: float = 6.0, wall_thickness: float = 0.4, half_timbering: bool = True,
           door_bay: Optional[int] = 1, shutters: str = "open", balcony_floor: Optional[int] = 1,
           balcony_bays: Optional[Sequence[int]] = None, roof_overhang: float = 0.85, roof_pitch_deg: float = 25.0,
           plinth_height: float = 0.55, colors: Optional[dict] = None, mats: Optional[dict] = None, seed: int = 0,
           name: str = "facade", location=(0.0, 6.0, None), rotation_z: float = 0.0, coll=None):
    """House front: lime-white walls, stone plinth, half-timbering (colombages, painted) on the upper floors,
    windows with frames, glass and lace curtains, painted shutters (open / half / closed), a balcony with a
    railing, door, tiled roof with rafter ends under deep eaves.

    Local frame: front face at y = 0 facing -y, x from -width/2 to width/2, ground at z = 0; `location` is the
    bottom centre of the front face (z defaults to the floor). mats keys: wall, plinth, timber, shutters, frames,
    glass, curtain, door, balcony, railing, roof, rafters.
    """
    frame = frame or scene_io.current()
    c = {"wall": "#f4eee2", "plinth": "#d9d0c0", "timber": "#c4514a", "shutters": "#c4514a", "frames": "#f6f3ec",
         "glass": "#eef3f2", "curtain": "#f3efe6", "door": "#c97a5c", "balcony": "#c4514a", "railing": "#c4514a",
         "roof": "#cc7a52", "rafters": "#c49a6c"}
    c.update(colors or {})
    rnd = random.Random(seed * 53 + 1)
    m = _mats({
        "wall": lambda: M.plaster(c["wall"], seed=seed, name=f"{name}_wall"),
        "plinth": lambda: M.stone(c["plinth"], seed=seed + 1, name=f"{name}_plinth"),
        "timber": lambda: M.painted_wood(c["timber"], seed=seed + 2, name=f"{name}_timber"),
        "shutters": lambda: M.painted_wood(c["shutters"], seed=seed + 3, name=f"{name}_shutters"),
        "frames": lambda: M.painted_wood(c["frames"], seed=seed + 4, name=f"{name}_frames", variation=0.2),
        "glass": lambda: M.glass(c["glass"], name=f"{name}_glass"),
        "curtain": lambda: M.fabric(c["curtain"], seed=seed + 5, name=f"{name}_curtain", glow=0.35),
        "door": lambda: M.painted_wood(c["door"], seed=seed + 6, name=f"{name}_door"),
        "balcony": lambda: M.painted_wood(c["balcony"], seed=seed + 7, name=f"{name}_balcony", grain_axis="X"),
        "railing": lambda: M.painted_wood(c["railing"], seed=seed + 8, name=f"{name}_railing"),
        "roof": lambda: M.roof_tiles(c["roof"], seed=seed + 9, name=f"{name}_roof"),
        "rafters": lambda: M.oiled_wood(c["rafters"], seed=seed + 10, name=f"{name}_rafters"),
    }, mats)
    coll = coll or scene_io.collection(name)
    loc = (location[0], location[1], frame.floor_z if location[2] is None else location[2])
    root = _root(name, loc, rotation_z, coll)
    fh = list(floor_heights) if floor_heights else [3.1] + [2.8] * (floors - 1)
    floors = len(fh)
    z_floor = [sum(fh[:i]) for i in range(floors)]
    z_top = sum(fh)
    hw = width / 2.0
    bay_w = width / bays

    # Openings
    openings, windows = [], []
    for f in range(floors):
        for b in range(bays):
            cx = -hw + bay_w * (b + 0.5)
            if f == 0 and door_bay is not None and b == door_bay:
                w, h, z0 = 1.25, 2.35, 0.0
                kind = "door"
            elif f == 0:
                w, h, z0 = 1.0, 1.45, 0.95
                kind = "window"
            else:
                w, h, z0 = 0.95, 1.4, z_floor[f] + 0.85
                kind = "window"
            openings.append((cx - w / 2 + hw, z0, cx + w / 2 + hw, z0 + h))
            windows.append((f, b, cx, z0, w, h, kind))
    mb = MeshBuilder()
    mb.wall(width, z_top, wall_thickness, openings=openings, mat=0, matrix=Matrix.Translation((-hw, 0.0, 0.0)))
    # side walls and back to make a closed volume behind the front
    # (starting behind the front slab: coplanar overlapping faces render black in Cycles / EEVEE shadows)
    side_d = depth - wall_thickness
    for sx in (-1, 1):
        mb.box((wall_thickness, side_d, z_top), (sx * (hw - wall_thickness / 2), wall_thickness + side_d / 2, 0.0),
               mat=0, anchor="bottom")
    mb.box((width, wall_thickness, z_top), (0.0, depth - wall_thickness / 2 + 0.001, 0.0), mat=0, anchor="bottom")
    _obj(mb, f"{name}_walls", [m["wall"]], root, coll)

    # Plinth (stone base), skipping the door
    mb = MeshBuilder()
    xs = [-hw]
    for (f, b, cx, z0, w, h, kind) in windows:
        if kind == "door":
            xs += [cx - w / 2 - 0.12, cx + w / 2 + 0.12]
    xs.append(hw)
    for i in range(0, len(xs), 2):
        x0, x1 = xs[i], xs[i + 1]
        if x1 - x0 > 0.05:
            mb.box((x1 - x0, 0.06, plinth_height), ((x0 + x1) / 2, -0.03, 0.0), mat=0, anchor="bottom")
    # stone door surround
    for (f, b, cx, z0, w, h, kind) in windows:
        if kind == "door":
            for sx in (-1, 1):
                mb.box((0.22, 0.08, h + 0.1), (cx + sx * (w / 2 + 0.11), -0.04, 0.0), mat=0, anchor="bottom")
            mb.box((w + 0.66, 0.1, 0.28), (cx, -0.05, h), mat=0, anchor="bottom")
    _obj(mb, f"{name}_plinth", [m["plinth"]], root, coll, bevel=0.01)

    # Half-timbering (colombages) on the upper floors
    if half_timbering and floors > 1:
        mb = MeshBuilder()
        tb, td = 0.17, 0.05
        y = -td / 2 + 0.01
        for f in range(1, floors):
            mb.box((width, td, 0.22), (0.0, y, z_floor[f] - 0.11), mat=0, anchor="bottom")
        mb.box((width, td, 0.2), (0.0, y, z_top - 0.2), mat=0, anchor="bottom")
        for f in range(1, floors):
            zf, zt = z_floor[f] + 0.11, z_floor[f] + fh[f] - 0.2
            posts = {-hw + tb / 2, hw - tb / 2}
            for b in range(1, bays):
                posts.add(-hw + bay_w * b)
            wins = [wd for wd in windows if wd[0] == f]
            for (_, _, cx, z0, w, h, _) in wins:
                posts.add(cx - w / 2 - tb / 2 - 0.02)
                posts.add(cx + w / 2 + tb / 2 + 0.02)
                mb.box((w + 2 * tb + 0.04, td, 0.14), (cx, y, z0 - 0.14), mat=0, anchor="bottom")   # sill beam
                mb.box((w + 2 * tb + 0.04, td, 0.14), (cx, y, z0 + h), mat=0, anchor="bottom")      # lintel
            for x in sorted(posts):
                mb.box((tb, td * 0.9, zt - zf), (x, y + td * 0.05, zf), mat=0, anchor="bottom")
            # braces in the solid panels between window posts
            ps = sorted(posts)
            for i in range(len(ps) - 1):
                x0, x1 = ps[i] + tb / 2, ps[i + 1] - tb / 2
                if x1 - x0 < 0.5:
                    continue
                if any(cx - w / 2 - 0.25 < (x0 + x1) / 2 < cx + w / 2 + 0.25 for (_, _, cx, _, w, _, _) in wins):
                    continue
                dx, dz = x1 - x0, zt - zf
                L = math.hypot(dx, dz)
                ang = math.atan2(dz, dx)
                sign = 1 if (i + f) % 2 == 0 else -1
                mb.box((L, td * 0.8, tb * 0.8), ((x0 + x1) / 2, y + td * 0.1, (zf + zt) / 2), (0.0, -sign * ang, 0.0), 0)
        _obj(mb, f"{name}_timber", [m["timber"]], root, coll, bevel=0.006)

    # Windows: frames, glass, curtains; shutters; door leaf
    win = MeshBuilder()   # mats: 0 frames, 1 glass, 2 curtain, 3 door
    shut = MeshBuilder()
    inset = wall_thickness * 0.45
    for (f, b, cx, z0, w, h, kind) in windows:
        if kind == "door":
            win.box((w, 0.06, h), (cx, 0.1, z0), mat=3, anchor="bottom")
            for k in range(3):
                win.box((w * 0.8, 0.02, h * 0.25), (cx, 0.1 - 0.035, z0 + 0.2 + k * h * 0.3), mat=3,
                        anchor="bottom")
            continue
        fr = 0.06
        for sx in (-1, 1):
            win.box((fr, 0.07, h), (cx + sx * (w / 2 - fr / 2), inset, z0), mat=0, anchor="bottom")
        win.box((fr * 0.7, 0.05, h - 2 * fr), (cx, inset, z0 + fr), mat=0, anchor="bottom")
        win.box((w - 2 * fr, 0.06, fr), (cx, inset, z0), mat=0, anchor="bottom")
        win.box((w - 2 * fr, 0.06, fr), (cx, inset, z0 + h - fr), mat=0, anchor="bottom")
        win.box((w - 2 * fr, 0.055, fr * 0.7), (cx, inset, z0 + h * 0.62), mat=0, anchor="bottom")
        win.box((w - 2 * fr, 0.01, h - 2 * fr), (cx, inset + 0.01, z0 + fr), mat=1, anchor="bottom")
        win.box((w + 0.05, 0.01, h + 0.05), (cx, inset + 0.12, z0 - 0.02), mat=2, anchor="bottom")
        win.box((w + 0.24, 0.09, 0.06), (cx, -0.035, z0 - 0.06), mat=0, anchor="bottom")       # sill
        # shutters: two leaves hinged on the outer jambs
        mode = shutters if shutters != "mixed" else rnd.choice(["open", "half", "open"])
        ang = {"open": math.radians(178.0), "half": math.radians(115.0), "closed": 0.0}.get(mode, math.pi)
        leaf_w = w / 2 + 0.02
        for sx in (-1, 1):
            hinge = Vector((cx + sx * (w / 2 + 0.02), -0.045, z0 - 0.02))
            rot = Matrix.Rotation(sx * ang, 4, "Z")      # swings outwards (towards -y), then flat on the wall
            leaf = MeshBuilder()
            leaf.box((leaf_w, 0.035, h + 0.04), (-sx * leaf_w / 2, -0.0175, 0.0), mat=0, anchor="bottom")
            for k in range(6):
                leaf.box((leaf_w * 0.9, 0.01, 0.025), (-sx * leaf_w / 2, -0.04, 0.12 + k * (h - 0.2) / 5), mat=0,
                         anchor="bottom")
            shut.merge(leaf, Matrix.Translation(hinge) @ rot)
    _obj(win, f"{name}_windows", [m["frames"], m["glass"], m["curtain"], m["door"]], root, coll)
    _obj(shut, f"{name}_shutters", [m["shutters"]], root, coll, bevel=0.004)

    # Balcony
    if balcony_floor is not None and 0 < balcony_floor < floors:
        mb = MeshBuilder()   # 0 balcony, 1 railing
        zb = z_floor[balcony_floor]
        bays_b = list(balcony_bays) if balcony_bays is not None else list(range(bays))
        segs = []
        for b in sorted(bays_b):
            x0, x1 = -hw + bay_w * b + 0.25, -hw + bay_w * (b + 1) - 0.25
            if segs and abs(segs[-1][1] - x0) < 0.6:
                segs[-1][1] = x1
            else:
                segs.append([x0, x1])
        bd = 0.75
        for x0, x1 in segs:
            mb.box((x1 - x0, bd, 0.12), ((x0 + x1) / 2, -bd / 2, zb - 0.12), mat=0, anchor="bottom")
            for k in range(int((x1 - x0) / 0.9) + 2):     # brackets
                x = x0 + 0.1 + k * (x1 - x0 - 0.2) / max(1, int((x1 - x0) / 0.9) + 1)
                mb.box((0.07, bd * 0.8, 0.22), (x, -bd * 0.4, zb - 0.34), mat=0, anchor="bottom")
            rail_h = 0.95
            mb.box((x1 - x0, 0.06, 0.06), ((x0 + x1) / 2, -bd + 0.03, zb + rail_h - 0.06), mat=1, anchor="bottom")
            mb.box((x1 - x0, 0.04, 0.04), ((x0 + x1) / 2, -bd + 0.03, zb + 0.08), mat=1, anchor="bottom")
            for side in (x0, x1):
                mb.box((0.06, bd, 0.06), (side, -bd / 2, zb + rail_h - 0.06), mat=1, anchor="bottom")
            n_bal = int((x1 - x0) / 0.12)
            for k in range(n_bal + 1):
                x = x0 + (x1 - x0) * k / max(1, n_bal)
                mb.box((0.025, 0.025, rail_h - 0.1), (x, -bd + 0.03, zb + 0.04), mat=1, anchor="bottom")
        _obj(mb, f"{name}_balcony", [m["balcony"], m["railing"]], root, coll, bevel=0.004)

    # Roof: front slope with deep eaves, rafter ends, fascia
    mb = MeshBuilder()   # 0 roof, 1 rafters
    pitch = math.radians(roof_pitch_deg)
    run = depth / 2 + roof_overhang
    L = run / math.cos(pitch)
    roof_w = width + 2 * 0.35
    eave_z = z_top - roof_overhang * math.tan(pitch)
    slope = Matrix.Translation((0.0, -roof_overhang, eave_z)) @ Matrix.Rotation(pitch, 4, "X")
    mb.box((roof_w, L, 0.08), (0.0, L / 2, 0.04), mat=0, matrix=slope)
    raf_len = roof_overhang / math.cos(pitch) + 0.3
    n_raf = int(roof_w / 0.6)
    for k in range(n_raf + 1):
        x = -roof_w / 2 + 0.1 + k * (roof_w - 0.2) / n_raf
        mb.box((0.08, raf_len, 0.12), (x, raf_len / 2, -0.06), mat=1, matrix=slope)
    mb.box((roof_w, 0.03, 0.2), (0.0, -0.015, -0.12), mat=1, matrix=slope)
    _obj(mb, f"{name}_roof", [m["roof"], m["rafters"]], root, coll)
    root["vs_top_z"] = float(loc[2] + z_top + depth / 2 * math.tan(pitch))
    return root


# ---------------------------------------------------------------------------------------------------------------
# Street
# ---------------------------------------------------------------------------------------------------------------

def street(frame=None, *, length: float = 30.0, width: float = 5.0, sidewalk_width: float = 1.5,
           kerb_height: float = 0.12, kerb_width: float = 0.16, gutter_width: float = 0.25, start_y: float = -3.0,
           colors: Optional[dict] = None, mats: Optional[dict] = None, seed: int = 0, name: str = "street",
           location=None, rotation_z: float = 0.0, coll=None):
    """Old-town street running along +y from `start_y`: cobbled carriageway, stone gutters, kerbs and paved
    sidewalks on both sides. mats keys: cobbles, gutter, kerb, sidewalk."""
    frame = frame or scene_io.current()
    c = {"cobbles": "#d3c9b6", "gutter": "#d9d1c2", "kerb": "#dcd5c7", "sidewalk": "#e2dacb"}
    c.update(colors or {})
    m = _mats({
        "cobbles": lambda: M.cobblestones(c["cobbles"], seed=seed, name=f"{name}_cobbles"),
        "gutter": lambda: M.stone(c["gutter"], seed=seed + 1, name=f"{name}_gutter"),
        "kerb": lambda: M.stone(c["kerb"], seed=seed + 2, name=f"{name}_kerb"),
        "sidewalk": lambda: M.cobblestones(c["sidewalk"], seed=seed + 3, stone_m=0.45, bump=0.3,
                                           name=f"{name}_sidewalk"),
    }, mats)
    coll = coll or scene_io.collection(name)
    loc = location or (0.0, 0.0, frame.floor_z)
    root = _root(name, loc, rotation_z, coll)
    y0, y1 = start_y, start_y + length
    cy = (y0 + y1) / 2
    mb = MeshBuilder()
    mb.box((width - 2 * gutter_width, length, 0.1), (0.0, cy, -0.1), mat=0, anchor="bottom")
    for s in (-1, 1):
        x_g = s * (width / 2 - gutter_width / 2)
        mb.box((gutter_width, length, 0.1), (x_g, cy, -0.115), mat=1, anchor="bottom")
        x_k = s * (width / 2 + kerb_width / 2)
        mb.box((kerb_width, length, kerb_height + 0.1), (x_k, cy, -0.1), mat=2, anchor="bottom")
        x_s = s * (width / 2 + kerb_width + sidewalk_width / 2)
        mb.box((sidewalk_width, length, kerb_height + 0.1), (x_s, cy, -0.1), mat=3, anchor="bottom")
    _obj(mb, f"{name}_paving", [m["cobbles"], m["gutter"], m["kerb"], m["sidewalk"]], root, coll, bevel=0.01)
    root["vs_house_line_x"] = float(width / 2 + kerb_width + sidewalk_width)
    root["vs_kerb_z"] = float(loc[2] + kerb_height)
    return root


# ---------------------------------------------------------------------------------------------------------------
# Assembly hemicycle and tribune
# ---------------------------------------------------------------------------------------------------------------

def tribune(frame=None, *, width: float = 3.2, location=(0.0, 1.0, None), rotation_z: float = 0.0,
            colors: Optional[dict] = None, mats: Optional[dict] = None, seed: int = 0, name: str = "tribune",
            coll=None):
    """Speaker's rostrum in front of a raised president's desk (perchoir), panelled light wood, facing -y.
    mats keys: wood, panel, top."""
    frame = frame or scene_io.current()
    c = {"wood": "#c9a27a", "panel": "#e3cfae", "top": "#b98a5e"}
    c.update(colors or {})
    m = _mats({
        "wood": lambda: M.oiled_wood(c["wood"], seed=seed, name=f"{name}_wood"),
        "panel": lambda: M.oiled_wood(c["panel"], seed=seed + 1, name=f"{name}_panel", variation=0.4),
        "top": lambda: M.oiled_wood(c["top"], seed=seed + 2, name=f"{name}_top"),
    }, mats)
    coll = coll or scene_io.collection(name)
    loc = (location[0], location[1], frame.floor_z if location[2] is None else location[2])
    root = _root(name, loc, rotation_z, coll)
    mb = MeshBuilder()
    mb.box((width + 1.2, 1.6, 0.45), (0.0, 1.4, 0.0), mat=0, anchor="bottom")            # platform
    mb.box((width + 0.8, 0.9, 1.15), (0.0, 1.6, 0.45), mat=0, anchor="bottom")           # president's desk
    mb.box((width + 0.9, 1.0, 0.05), (0.0, 1.6, 1.6), mat=2, anchor="bottom")
    for k in range(5):
        x = -width / 2 + k * width / 4
        mb.box((width / 4 - 0.12, 0.02, 0.8), (x, 1.14, 0.62), mat=1, anchor="bottom")
    mb.box((1.3, 0.75, 1.1), (0.0, 0.0, 0.0), mat=0, anchor="bottom")                    # rostrum
    mb.box((1.4, 0.85, 0.05), (0.0, 0.0, 1.1), (math.radians(-8), 0.0, 0.0), mat=2, anchor="bottom")
    mb.box((1.0, 0.02, 0.7), (0.0, -0.385, 0.2), mat=1, anchor="bottom")
    _obj(mb, f"{name}_body", [m["wood"], m["panel"], m["top"]], root, coll, bevel=0.01)
    return root


def hemicycle(frame=None, *, radius_inner: float = 3.8, rows: int = 7, row_rise: float = 0.3,
              row_depth: float = 1.1, span_deg=(-80.0, 80.0), aisles_deg: Sequence[float] = (-45.0, 0.0, 45.0),
              aisle_width: float = 1.0, seats: bool = True, seat_spacing: float = 0.68, desks: bool = True,
              public_gallery: bool = True, gallery_clearance: float = 2.6, ceiling_height: Optional[float] = None,
              skylight_radius: float = 3.0, ribs: int = 12, interior_light_w: float = 1500.0,
              rostrum: bool = False, colors: Optional[dict] = None,
              mats: Optional[dict] = None, seed: int = 0, name: str = "hemicycle", location=None,
              rotation_z: float = 0.0, coll=None):
    """Assembly chamber: semicircular tiered rows (light wood) with curved desks and upholstered seats, central
    and side aisles (lavender carpet), a public gallery balcony with a balustrade, a pilastered back wall and a
    ribbed ceiling ring around a glass skylight. Centre at `location` (default (0, 0, floor)); the rows arc
    around it on the far side (theta 0 = +y). `rostrum=True` adds a `tribune` at the centre facing the rows.
    mats keys: floor, rows, desks, seats, aisle, gallery, balustrade, wall, pilasters, ceiling, ribs, glass,
    skylight.
    """
    frame = frame or scene_io.current()
    c = {"floor": "#d8c3a2", "rows": "#d9b98f", "desks": "#c99f74", "seats": "#c98a92", "aisle": "#b9a8d0",
         "gallery": "#e9dcc6", "balustrade": "#f1e8d8", "wall": "#f2eadb", "pilasters": "#f6efe2",
         "ceiling": "#f4eee4", "ribs": "#e7dac3", "glass": "#eef3f2", "skylight": "#fbf7ee"}
    c.update(colors or {})
    m = _mats({
        "floor": lambda: M.oiled_wood(c["floor"], seed=seed, name=f"{name}_floor", planks=(0.12, 1.1)),
        "rows": lambda: M.oiled_wood(c["rows"], seed=seed + 1, name=f"{name}_rows", planks=(0.12, 1.4)),
        "desks": lambda: M.oiled_wood(c["desks"], seed=seed + 2, name=f"{name}_desks"),
        "seats": lambda: M.fabric(c["seats"], seed=seed + 3, velvet=True, name=f"{name}_seats"),
        "aisle": lambda: M.fabric(c["aisle"], seed=seed + 4, name=f"{name}_aisle"),
        "gallery": lambda: M.plaster(c["gallery"], seed=seed + 5, name=f"{name}_gallery"),
        "balustrade": lambda: M.stone(c["balustrade"], seed=seed + 6, name=f"{name}_balustrade"),
        "wall": lambda: M.plaster(c["wall"], seed=seed + 7, name=f"{name}_wall"),
        "pilasters": lambda: M.stone(c["pilasters"], seed=seed + 8, name=f"{name}_pilasters"),
        "ceiling": lambda: M.plaster(c["ceiling"], seed=seed + 9, name=f"{name}_ceiling"),
        "ribs": lambda: M.plaster(c["ribs"], seed=seed + 10, name=f"{name}_ribs"),
        "glass": lambda: M.glass(c["glass"], name=f"{name}_glass"),
        "skylight": lambda: M.emissive(c["skylight"], 4.0, name=f"{name}_skylight"),
    }, mats)
    coll = coll or scene_io.collection(name)
    loc = location or (0.0, 0.0, frame.floor_z)
    root = _root(name, loc, rotation_z, coll)
    O = (0.0, 0.0, 0.0)
    t0, t1 = (math.radians(a) for a in span_deg)
    seg = max(8, int(abs(t1 - t0) / math.radians(2.0)))
    r_last = radius_inner + rows * row_depth
    z_last = rows * row_rise

    mb = MeshBuilder()
    mb.revolve([(0.0, 0.0), (r_last + 2.0, 0.0)], O, theta0=0.0, theta1=2 * math.pi, segments=72)
    _obj(mb, f"{name}_floor", [m["floor"]], root, coll)

    # Rows (stepped platforms)
    prof = [(radius_inner, 0.0)]
    r, z = radius_inner, 0.0
    for _ in range(rows):
        prof += [(r, z + row_rise), (r + row_depth, z + row_rise)]
        r += row_depth
        z += row_rise
    mb = MeshBuilder()
    mb.revolve(prof, O, theta0=t0, theta1=t1, segments=seg)
    _obj(mb, f"{name}_rows", [m["rows"]], root, coll, bevel=0.01)

    # Aisles (carpet strips and half steps), angular gaps for desks / seats
    ang = sorted(aisles_deg)
    spacing_deg = min([b_ - a_ for a_, b_ in zip(ang, ang[1:])] or [180.0])

    def gap_ok(th, r_):
        return all(abs((th - math.radians(a)) * r_) > aisle_width / 2 + 0.15 for a in aisles_deg)

    mb = MeshBuilder()
    for a in aisles_deg:
        th = math.radians(a)
        rr, zz = radius_inner, 0.0
        r_start = min(radius_inner - 0.3, (aisle_width + 0.3) / max(0.2, 2 * math.sin(math.radians(spacing_deg) / 2)))
        mb.box((aisle_width, radius_inner - r_start, 0.012),
               _arc_point(O, (radius_inner + r_start) / 2, th, z=0.001), (0.0, 0.0, -th), 0, anchor="bottom")
        for _ in range(rows):
            mb.box((aisle_width, row_depth * 0.5, row_rise * 0.5 + 0.012),
                   _arc_point(O, rr - row_depth * 0.25, th, z=zz), (0.0, 0.0, -th), 0, anchor="bottom")
            mb.box((aisle_width, row_depth, 0.012), _arc_point(O, rr + row_depth * 0.5, th, z=zz + row_rise),
                   (0.0, 0.0, -th), 0, anchor="bottom")
            rr += row_depth
            zz += row_rise
    _obj(mb, f"{name}_aisles", [m["aisle"]], root, coll)

    # Desks (curved front panel + top) and seats on each row, broken at the aisles
    if desks or seats:
        dk = MeshBuilder()
        st = MeshBuilder()
        for k in range(rows):
            rr = radius_inner + k * row_depth
            zz = (k + 1) * row_rise
            r_desk = rr + 0.22
            n_steps = max(8, int(abs(t1 - t0) * r_desk / 0.25))
            run = []
            for i in range(n_steps + 1):
                th = t0 + (t1 - t0) * i / n_steps
                if gap_ok(th, r_desk):
                    run.append(th)
                elif len(run) > 1:
                    if desks:
                        _desk_run(dk, O, run, r_desk, zz)
                    run = []
                else:
                    run = []
            if desks and len(run) > 1:
                _desk_run(dk, O, run, r_desk, zz)
            if seats:
                r_seat = rr + 0.78
                n_seats = int(abs(t1 - t0) * r_seat / seat_spacing)
                for i in range(n_seats + 1):
                    th = t0 + (t1 - t0) * (i + 0.5) / (n_seats + 1)
                    if not gap_ok(th, r_seat):
                        continue
                    p = _arc_point(O, r_seat, th, z=zz)
                    rot = (0.0, 0.0, -th)
                    mm = to_matrix(p, rot)
                    st.box((0.52, 0.5, 0.12), (0.0, 0.0, 0.42), mat=0, matrix=mm, anchor="bottom")    # cushion
                    st.box((0.52, 0.1, 0.55), (0.0, 0.24, 0.5), (math.radians(-8), 0, 0), mat=0, matrix=mm,
                           anchor="bottom")                                                          # back
                    st.box((0.08, 0.08, 0.42), (0.0, 0.0, 0.0), mat=1, matrix=mm, anchor="bottom")  # pedestal
        _obj(dk, f"{name}_desks", [m["desks"]], root, coll, bevel=0.006)
        _obj(st, f"{name}_seats", [m["seats"], m["desks"]], root, coll, bevel=0.015)

    # Back wall with pilasters, public gallery, ceiling ring, skylight
    r_wall = r_last + (2.2 if public_gallery else 0.4)
    z_gallery = z_last + gallery_clearance
    H = ceiling_height if ceiling_height is not None else z_gallery + 3.2
    mb = MeshBuilder()
    mb.revolve([(r_last, z_last), (r_wall, z_last)], O, theta0=t0, theta1=t1, segments=seg)
    mb.revolve([(r_wall, z_last), (r_wall, H)], O, theta0=t0, theta1=t1, segments=seg)
    _obj(mb, f"{name}_wall", [m["wall"]], root, coll)
    mb = MeshBuilder()
    n_pil = max(3, int(abs(t1 - t0) * r_wall / 2.6))
    for i in range(n_pil + 1):
        th = t0 + (t1 - t0) * i / n_pil
        p = _arc_point(O, r_wall - 0.12, th, z=z_last)
        mb.box((0.45, 0.24, H - z_last), p, (0.0, 0.0, -th), 0, anchor="bottom")
    _obj(mb, f"{name}_pilasters", [m["pilasters"]], root, coll, bevel=0.01)
    if public_gallery:
        mb = MeshBuilder()   # 0 gallery slab, 1 balustrade
        r_front = r_last + 0.3
        mb.revolve([(r_front, z_gallery - 0.25), (r_front, z_gallery), (r_wall, z_gallery)], O, theta0=t0,
                   theta1=t1, segments=seg, mats=[0, 0])
        mb.revolve([(r_wall, z_gallery - 0.25), (r_front, z_gallery - 0.25)], O, theta0=t0, theta1=t1,
                   segments=seg, mats=[0])
        mb.revolve([(r_front - 0.05, z_gallery), (r_front - 0.05, z_gallery + 0.95),
                    (r_front + 0.15, z_gallery + 0.95)], O, theta0=t0, theta1=t1, segments=seg, mats=[1, 1])
        n_bal = int(abs(t1 - t0) * r_front / 0.32)
        for i in range(n_bal + 1):
            th = t0 + (t1 - t0) * i / n_bal
            p = _arc_point(O, r_front - 0.12, th, z=z_gallery - 0.32)
            mb.cylinder(0.05, 0.3, p, segments=8, mat=1, radius_top=0.035)
        _obj(mb, f"{name}_gallery", [m["gallery"], m["balustrade"]], root, coll)
    # Ceiling ring (facing down) with radial ribs, skylight glass + bright panel above
    mb = MeshBuilder()
    mb.revolve([(r_wall + 0.3, H), (skylight_radius, H)], O, theta0=0.0, theta1=2 * math.pi, segments=72)
    _obj(mb, f"{name}_ceiling", [m["ceiling"]], root, coll)
    mb = MeshBuilder()
    for i in range(ribs):
        th = 2 * math.pi * i / ribs
        rm = (skylight_radius + r_wall) / 2
        p = _arc_point(O, rm, th, z=H - 0.28)
        mb.box((0.3, r_wall - skylight_radius, 0.28), p, (0.0, 0.0, -th), 0, anchor="bottom")
    mb.revolve([(skylight_radius, H), (skylight_radius, H - 0.3), (skylight_radius + 0.3, H - 0.3)], O,
               theta0=0.0, theta1=2 * math.pi, segments=72, mats=[0, 0])
    _obj(mb, f"{name}_ribs", [m["ribs"]], root, coll)
    mb = MeshBuilder()   # 0 glass, 1 mullions
    mb.revolve([(0.0, H + 0.6), (skylight_radius, H)], O, theta0=0.0, theta1=2 * math.pi, segments=48)
    gl = _obj(mb, f"{name}_skylight_glass", [m["glass"]], root, coll)
    mb = MeshBuilder()
    for i in range(16):
        th = 2 * math.pi * i / 16
        mb.box((0.05, skylight_radius, 0.06), _arc_point(O, skylight_radius / 2, th, z=H + 0.3), (
            math.atan2(0.6, skylight_radius), 0.0, -th), 0)
    _obj(mb, f"{name}_mullions", [m["ribs"]], root, coll)
    mb = MeshBuilder()
    mb.revolve([(0.0, H + 1.4), (skylight_radius + 0.2, H + 1.4)], O, theta0=0.0, theta1=2 * math.pi, segments=48)
    _obj(mb, f"{name}_skylight", [m["skylight"]], root, coll, orient_towards=(0, 0, 0))
    if interior_light_w > 0:
        ld = bpy.data.lights.new(f"{name}_skylight_light", "AREA")
        ld.shape = "DISK"
        ld.size = 2 * skylight_radius
        ld.energy = interior_light_w
        ld.color = M.to_linear(M.hex_to_srgb(c["skylight"]))
        lo = bpy.data.objects.new(f"{name}_skylight_light", ld)
        scene_io.link(lo, coll)
        scene_io.parent_to(lo, root)
        lo.location = (0.0, 0.0, H - 0.05)
        lo["relight_role"] = "ambient"
        lo["authored_strength"] = float(interior_light_w)
        ld["authored_strength"] = float(interior_light_w)
    if rostrum:
        tribune(frame, location=(loc[0], loc[1] + 0.5, loc[2]), rotation_z=math.pi + rotation_z, seed=seed,
                coll=coll)
    root["vs_ceiling_z"] = float(loc[2] + H)
    return root


def _desk_run(mb: MeshBuilder, O, thetas, r, z) -> None:
    """Curved desk along a run of angles: front panel (0.75 m) and a top (0.45 m deep)."""
    n = len(thetas)
    front_lo = [_arc_point(O, r, th, z=z) for th in thetas]
    front_hi = [_arc_point(O, r, th, z=z + 0.75) for th in thetas]
    back_hi = [_arc_point(O, r + 0.45, th, z=z + 0.75) for th in thetas]
    top_hi = [_arc_point(O, r + 0.45, th, z=z + 0.79) for th in thetas]
    front_top = [_arc_point(O, r - 0.02, th, z=z + 0.79) for th in thetas]
    verts = front_lo + front_hi + front_top + top_hi + back_hi
    faces = []
    for i in range(n - 1):
        faces.append((i, i + 1, n + i + 1, n + i))                       # front panel
        faces.append((n + i, n + i + 1, 2 * n + i + 1, 2 * n + i))       # front lip
        faces.append((2 * n + i, 2 * n + i + 1, 3 * n + i + 1, 3 * n + i))   # top
        faces.append((3 * n + i, 3 * n + i + 1, 4 * n + i + 1, 4 * n + i))   # back lip
    mb.add(verts, faces, 0)


# ---------------------------------------------------------------------------------------------------------------
# Room shell
# ---------------------------------------------------------------------------------------------------------------

def room_shell(frame=None, *, width: float = 4.6, depth: float = 2.8, height: float = 2.5, front_y: float = -0.6,
               windows: Sequence[dict] = (), beams: int = 4, beam_size=(0.18, 0.22), cornice: bool = True,
               skirting: bool = True, floor_kind: str = "wood", colors: Optional[dict] = None,
               mats: Optional[dict] = None, seed: int = 0, name: str = "room", location=None,
               rotation_z: float = 0.0, coll=None):
    """Interior open towards the camera: floor, back and side walls (lime plaster) with window / door openings,
    cornice moulding, skirting, ceiling with exposed beams. Walls span y in [front_y, depth], x in
    [-width/2, width/2], floor at the studio floor.

    windows: [{"wall": "back"|"left"|"right", "x": centre along the wall (m, from its left end as seen from
    inside), "z": sill height, "w": width, "h": height, "outside": "#hex" (bright view), "door": bool}].
    mats keys: walls, floor, ceiling, beams, cornice, skirting, frames, glass, outside.
    """
    frame = frame or scene_io.current()
    c = {"walls": "#f3ebdc", "floor": "#c79a6c" if floor_kind == "wood" else "#d58a62", "ceiling": "#f5efe4",
         "beams": "#c9a074", "cornice": "#f6f0e6", "skirting": "#d2b48c", "frames": "#f4f0e8", "glass": "#eef3f2",
         "outside": "#f7f1e2"}
    c.update(colors or {})
    m = _mats({
        "walls": lambda: M.plaster(c["walls"], seed=seed, name=f"{name}_walls"),
        "floor": (lambda: M.oiled_wood(c["floor"], seed=seed + 1, name=f"{name}_floor", planks=(0.14, 1.3)))
        if floor_kind == "wood"
        else (lambda: M.brick(c["floor"], mortar="#e6d9c4", brick_size=(0.3, 0.3), name=f"{name}_floor")),
        "ceiling": lambda: M.plaster(c["ceiling"], seed=seed + 2, name=f"{name}_ceiling"),
        "beams": lambda: M.oiled_wood(c["beams"], seed=seed + 3, name=f"{name}_beams"),
        "cornice": lambda: M.plaster(c["cornice"], seed=seed + 4, name=f"{name}_cornice", variation=0.2),
        "skirting": lambda: M.painted_wood(c["skirting"], seed=seed + 5, name=f"{name}_skirting"),
        "frames": lambda: M.painted_wood(c["frames"], seed=seed + 6, name=f"{name}_frames", variation=0.2),
        "glass": lambda: M.glass(c["glass"], name=f"{name}_glass"),
        "outside": lambda: M.emissive(c["outside"], 1.2, name=f"{name}_outside"),
    }, mats)
    coll = coll or scene_io.collection(name)
    loc = location or (0.0, 0.0, frame.floor_z)
    root = _root(name, loc, rotation_z, coll)
    hw = width / 2
    run = depth - front_y
    t = 0.25
    # wall(): local x along the wall, front face (local -y) towards the room interior
    walls_spec = {
        "back": (width, Matrix.Translation((-hw, depth, 0.0))),
        "left": (run, Matrix.Translation((-hw, front_y, 0.0)) @ Matrix.Rotation(math.pi / 2, 4, "Z")),
        "right": (run, Matrix.Translation((hw, depth, 0.0)) @ Matrix.Rotation(-math.pi / 2, 4, "Z")),
    }
    wmb = MeshBuilder()      # 0 walls
    fmb = MeshBuilder()      # 0 frames, 1 glass, 2 outside
    for wall_name, (wlen, mtx) in walls_spec.items():
        ops = []
        for wd in windows:
            if wd.get("wall", "back") != wall_name:
                continue
            x, z0, w, h = float(wd["x"]), float(wd.get("z", 0.9)), float(wd.get("w", 1.0)), float(wd.get("h", 1.3))
            if wd.get("door"):
                z0 = 0.0
            ops.append((x - w / 2, z0, x + w / 2, z0 + h))
            fr = 0.07
            local = MeshBuilder()
            local.box((w + 0.12 - 2 * fr, 0.054, fr), (x, -0.02, z0 - fr), mat=0, anchor="bottom")
            local.box((w + 0.12 - 2 * fr, 0.054, fr), (x, -0.02, z0 + h), mat=0, anchor="bottom")
            for sx in (-1, 1):
                local.box((fr, 0.05, h + 2 * fr), (x + sx * (w / 2 + 0.06 - fr / 2), -0.02, z0 - fr), mat=0,
                          anchor="bottom")
            if not wd.get("door"):
                local.box((fr * 0.7, 0.04, h), (x, t * 0.5, z0), mat=0, anchor="bottom")
                for sx in (-1, 1):
                    local.box((w / 2 - fr * 0.35, 0.044, fr * 0.7), (x + sx * (w / 4 + fr * 0.175), t * 0.5, z0 + h * 0.6),
                              mat=0, anchor="bottom")
                local.box((w, 0.01, h), (x, t * 0.5 + 0.03, z0), mat=1, anchor="bottom")
            local.box((w + 3.0, 0.02, h + 3.0), (x, t + 1.2, z0 - 1.5), mat=2, anchor="bottom")
            fmb.merge(local, mtx)
        wmb.wall(wlen, height, t, openings=ops, mat=0, matrix=mtx)
    _obj(wmb, f"{name}_walls", [m["walls"]], root, coll)
    _obj(fmb, f"{name}_windows", [m["frames"], m["glass"], m["outside"]], root, coll)

    mb = MeshBuilder()
    mb.box((width + 0.6, run + 0.6, 0.05), (0.0, (front_y + depth) / 2, -0.05), mat=0, anchor="bottom")
    _obj(mb, f"{name}_floor", [m["floor"]], root, coll)
    mb = MeshBuilder()
    mb.box((width + 0.6, run + 0.6, 0.08), (0.0, (front_y + depth) / 2, height), mat=0, anchor="bottom")
    _obj(mb, f"{name}_ceiling", [m["ceiling"]], root, coll)
    if beams > 0:
        mb = MeshBuilder()
        bw, bh = beam_size
        for k in range(beams):
            y = front_y + run * (k + 0.5) / beams
            mb.box((width, bw, bh), (0.0, y, height - bh), mat=0, anchor="bottom")
        _obj(mb, f"{name}_beams", [m["beams"]], root, coll, bevel=0.01)
    if cornice or skirting:
        mb = MeshBuilder()   # 0 cornice, 1 skirting
        segs = [((-hw, depth), (hw, depth)), ((-hw, front_y), (-hw, depth)), ((hw, front_y), (hw, depth))]
        for (x0, y0), (x1, y1) in segs:
            L = math.hypot(x1 - x0, y1 - y0)
            ang = math.atan2(y1 - y0, x1 - x0)
            mid = ((x0 + x1) / 2, (y0 + y1) / 2)
            if cornice:
                for k, (dd, hh) in enumerate(((0.05, 0.16), (0.1, 0.08), (0.14, 0.04))):
                    mb.box((L + 0.3, dd * 2, hh), (mid[0], mid[1], height - hh - 0.0 * k), (0.0, 0.0, ang), 0,
                           anchor="bottom")
            if skirting:
                mb.box((L, 0.04, 0.14), (mid[0], mid[1], 0.0), (0.0, 0.0, ang), 1, anchor="bottom")
        _obj(mb, f"{name}_mouldings", [m["cornice"], m["skirting"]], root, coll, bevel=0.005)
    root["vs_ceiling_z"] = float(loc[2] + height)
    return root
