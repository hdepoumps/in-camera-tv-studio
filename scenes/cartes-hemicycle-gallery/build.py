"""Blender build script of `cartes-hemicycle-gallery` (runs INSIDE Blender, see blender/README.md).

An empty, light parliament chamber (generic hemicycle about 30 m wide, inspired by an assembly chamber, not a
replica) seen from a gallery on the rostrum side: the presenter's own gallery parapet in the near layer, the tiers
of light-oak desks and rose velvet seats rising in front towards the opposite public gallery, its cream parapet on
the seam, a colonnade and an entablature above, and a glowing glass roof (laylight) at the top of the extension.

Life (exactly periodic, period = blender.loop_frames): slow daylight variation of the glass roof and of the
daylight it sheds, a gentle flicker and a tiny sway of the pendant lamps, dust motes drifting in the air between the
galleries. Nothing moves near the seam (animation.SeamBand). KEY_LIGHT (sun through the glass roof) and the world
strength are never animated (relight convention, ARCHITECTURE.md §13).

Run by the studio (`BlenderEngine.ensure_blend`, build mode of vs_blender/job.py) or by hand:

    blender -b --factory-startup --python-exit-code 1 --python scenes/cartes-hemicycle-gallery/build.py -- \
        --config cfg.json --out scenes/cartes-hemicycle-gallery/scene.blend

Pixal3D props: a gltf slot of scene.json whose `src` points to an existing .glb replaces the procedural geometry
(seat: the armchair at every place of the rows, in front of the toolkit's desks; pendant-lamp: the two lamps;
gallery-railing: the near parapet, one module stretched across the visible width). An optional
`models/rostrum.glb` replaces the toolkit's rostrum (below the frame from this viewpoint).
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_BLENDER_DIR = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "blender")
if _BLENDER_DIR not in sys.path:
    sys.path.insert(0, _BLENDER_DIR)

import bmesh  # noqa: E402
import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from vs_blender.toolkit import (AUTHORED_COLOR, AUTHORED_STRENGTH, RELIGHT_ROLE, WORLD_BACKGROUND_NODE,  # noqa: E402
                                animation as AN, architecture as A, materials as M, pixal3d, props as P, scene_io,
                                sky)
from vs_blender.toolkit.scene_io import MeshBuilder, to_matrix  # noqa: E402

SCENE_ID = "cartes-hemicycle-gallery"

# ---------------------------------------------------------------------------------------------------------------
# Layout (metres, Blender axes: x right, y away from the camera, z up; the panel is y = 0)
# ---------------------------------------------------------------------------------------------------------------
O_Y = 3.0              # hemicycle centre (rostrum), just beyond the presenter's gallery
Z_F = -4.6             # hemicycle floor (the presenter's gallery floor is the studio floor, 3.6 m higher)
R_IN, ROWS, ROW_DEPTH, ROW_RISE = 4.0, 11, 1.0, 0.45     # rows: r 4..15 m, top row at z = Z_F + 4.95
SPAN_DEG = (-80.0, 80.0)
AISLES_DEG = (-36.0, -12.0, 12.0, 36.0)                   # the two inner aisles frame the camera view
Z_GALLERY = 2.45       # floor of the opposite public gallery; its parapet carries the seam (about 21 m away)
H = 5.6                # wall top / ceiling (coffered ring) height
R_SKY = 16.0           # radius of the glass roof (laylight)
R_COL = 16.6           # colonnade of the upper gallery
Z_ENTABLATURE = 5.0
NEAR_PARAPET_Y = (0.45, 0.75)                             # the presenter's gallery parapet (behind the panel)
NEAR_PARAPET_H = 0.75                                     # stone body; velvet rail on top (+0.06)
BACK_WALL_Y = -4.5                                        # wall behind the presenter's gallery (behind the camera)
HALF_WIDTH = 17.5
# Width of the Pixal3D parapet module (stretched along x). At the parapet depth the camera sees about +-0.5 m and
# the panel (with its guard band) about +-1.15 m from the axis: 3.2 m keeps the module's rounded ends out of view.
RAILING_MODEL_SPAN = 3.2
AISLE_WIDTH = 1.0
SEAT_SPACING = 0.68     # toolkit seat grid along each row
SEAT_MODEL_H = 1.10     # gltf slot "seat": armchair height (top of the back; the blockout backs reached 1.05 m)
# Yaw added to every seat instance. The seat model is imported without straightening: it already faces glTF +Z
# (Blender -y), so 0 makes every armchair face the rostrum. Check it on the preview after each new seat model.
SEAT_MODEL_YAW = 0.0
SEAT_MIN_LSTAR = 50.0   # albedo floor of the seat model (above the scene's 30): its folds stay light under shading
SEAT_MIN_ROUGHNESS = 0.85   # velvet, not leather: no glossy highlights on the seat model
SEAT_WIDTH_M = 0.62     # seat model width (armrest to armrest), below the seat pitch next to the desks
LEVEL_TOP_BAND_M = 0.05 # parapet model: top band (from its highest point) used to level it along x
GLOBE_SEARCH_M = 0.35   # pendant-lamp model: the globe is measured in this band above the model's lowest point
GLOBE_SHELL = 1.08      # emissive shell radius / measured globe radius (covers the matte globe of the model)

LAMPS = ((1.9, 12.5, 3.7), (-1.9, 12.5, 3.7))            # (x, y, globe centre z): in the extension, off-axis
ROOF_RINGS = (4.0, 7.0, 10.0, 13.0, 15.2)                 # iron frame under the glass roof (radii)
ROOF_RIBS = 48
CURTAIN_WIDTH, CURTAIN_HALF_SPAN_M, CURTAIN_SWAY_M = 1.5, 8.0, 0.03   # drapes of the upper gallery

COLORS = {
    "floor": "#dcc8a8", "rows": "#dcc29c", "desks": "#d6b48a", "seats": "#dca7a0", "aisle": "#c9b6ea",
    "stone": "#ece3d1", "wall": "#f2eadb", "pilasters": "#f3ece0", "ceiling": "#f4eee4", "ribs": "#efe6d6",
    "panelling": "#e2cfae", "column": "#f3ece0", "entablature": "#efe6d6", "laylight": "#fbf6ec",
    "laylight_base": "#f4efe6", "near_stone": "#e9dfcc", "velvet": "#c9b6ea", "globe": "#ffe7c4",
    "brass": "#d8c08a", "roof_frame": "#e9e1d0", "curtain": "#d9cdf0", "dust": "#fff6e6", "rostrum_wall": "#efe6d6",
}

# Light (authored values; the relight multiplies KEY_LIGHT and the world, ARCHITECTURE.md §13)
KEY_AZIMUTH_DEG, KEY_ELEVATION_DEG, KEY_STRENGTH, KEY_TEMPERATURE_K = -30.0, 50.0, 2.2, 5200.0
KEY_ANGLE_DEG = 6.0                                       # soft sun: light diffused by the glass roof
WORLD_COLOR, WORLD_STRENGTH = "#e9ebea", 0.5                # sky seen through the roof (ambient)
LAYLIGHT_STRENGTH = 0.95                                  # emission of the glass roof seen in the extension
SKYLIGHT_W = 330.0                                        # daylight shed by the glass roof (area light, ambient)
DRIFT_W = 110.0                                           # animated part of that daylight (slow variation)
DAYLIGHT_VARIATION = 0.09                                 # relative amplitude of the roof glow variation
UNDER_GALLERY_W = 60.0                                    # concealed light under the far gallery (ambient)
UPPER_GALLERY_W = 60.0                                    # soft light inside the upper gallery (ambient)
LAMP_W, LAMP_FLICKER, LAMP_SWAY_DEG = 35.0, 0.03, 0.25
DUST_COUNT, DUST_RADIUS_M, DUST_DRIFT_M, DUST_GLOW = 30, 0.0035, (0.06, 0.04, 0.05), 0.9


# ---------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------

def _scene_json() -> dict:
    with open(os.path.join(_HERE, "scene.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _build_config(cfg):
    """The studio config (if given) wrapped with this scene's scene.json, so loop_frames / fps always come from
    the scene's blender section, even when the build is run by hand or by a job without the scene."""
    scene = _scene_json()
    if not cfg:
        return {"scene": scene}
    if "config" in cfg or "scene" in cfg:          # already a wrapper (hand run with a wrapper, or a build job)
        return {**cfg, "scene": cfg.get("scene") or scene}
    return {"config": cfg, "scene": scene}         # a plain Config dump


def _slot_model(scene: dict, slot_id: str):
    """Path of the .glb of a gltf slot when its `src` is set and the file exists, else None."""
    stack = list(scene.get("objects") or [])
    while stack:
        o = stack.pop()
        if not isinstance(o, dict):
            continue
        stack.extend(o.get("children") or [])
        if o.get("type") == "gltf" and o.get("id") == slot_id and o.get("src"):
            p = os.path.join(_HERE, o["src"])
            return p if os.path.isfile(p) else None
    return None


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------

def _arc(r: float, theta: float, z: float) -> tuple[float, float, float]:
    """Point of the hemicycle at radius r, angle theta (0 = +y, positive towards +x), absolute height z."""
    return (r * math.sin(theta), O_Y + r * math.cos(theta), z)


def _instance(template_root, name: str, location, rot_z: float, coll):
    """Linked copy (shared meshes) of an imported prop root at a new place."""
    root = scene_io.empty(name, location, (0.0, 0.0, rot_z), coll=coll)
    for child in template_root.children:
        dup = child.copy()
        scene_io.link(dup, coll)
        scene_io.parent_to(dup, root)
    return root


def _no_shadow(obj) -> None:
    """Let the sun and the sky through (glass roof, its frame): no stripes of shadow, calm seam."""
    if obj is not None:
        obj.visible_shadow = False


def _remove_hanging_balusters(obj, r_front: float, z_gallery_local: float) -> None:
    """The toolkit's gallery hangs small balusters under the slab edge, just below the seam band: remove them
    (a plain fascia keeps the seam calm)."""
    if obj is None:
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    doomed = [v for v in bm.verts
              if r_front - 0.19 <= math.hypot(v.co.x, v.co.y) <= r_front - 0.05 and v.co.z < z_gallery_local - 0.005]
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _remove_orphan_seats(obj, aisle_width: float) -> int:
    """The toolkit cuts the desk runs and the seats at the aisles with the same LINEAR margin but at different
    radii, so the last seat next to an aisle stands beside the end of its desk. Remove the seat parts (cushion,
    back, pedestal: separate islands) that have no desk in front of them. Returns the number of removed islands."""
    if obj is None:
        return 0
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    seen, doomed, removed = set(), set(), 0
    margin = aisle_width / 2 + 0.15 + 0.25           # desk margin of the toolkit + one desk step (0.25 m)
    for f in bm.faces:
        if f.index in seen:
            continue
        island, stack = [], [f]
        seen.add(f.index)
        while stack:
            g = stack.pop()
            island.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        verts = {v for g in island for v in g.verts}
        cx = sum(v.co.x for v in verts) / len(verts)
        cy = sum(v.co.y for v in verts) / len(verts)
        th, r = math.atan2(cx, cy), math.hypot(cx, cy)
        r_desk = R_IN + math.floor((r - R_IN) / ROW_DEPTH) * ROW_DEPTH + 0.22
        if any(abs(th - math.radians(a)) * r_desk <= margin for a in AISLES_DEG):
            doomed |= verts
            removed += 1
    bmesh.ops.delete(bm, geom=list(doomed), context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return removed


def _area_light(name: str, *, location, toward, energy: float, color_hex: str, size=(1.0, 1.0), role="ambient",
                coll=None):
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "RECTANGLE"
    data.size, data.size_y = float(size[0]), float(size[1])
    data.energy = float(energy)
    lin = M.to_linear(M.hex_to_srgb(color_hex))
    data.color = tuple(c / max(lin) for c in lin)
    obj = bpy.data.objects.new(name, data)
    scene_io.link(obj, coll)
    obj.location = location
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (Vector(location) - Vector(toward)).to_track_quat("Z", "Y")
    obj[RELIGHT_ROLE] = role
    obj[AUTHORED_STRENGTH] = float(energy)
    data[AUTHORED_STRENGTH] = float(energy)
    return obj


# ---------------------------------------------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------------------------------------------

def build_lights(frame):
    coll = scene_io.collection("Lights")
    sky.key_light(azimuth_deg=KEY_AZIMUTH_DEG, elevation_deg=KEY_ELEVATION_DEG, strength=KEY_STRENGTH,
                  temperature_k=KEY_TEMPERATURE_K, angle_deg=KEY_ANGLE_DEG, coll=coll)
    uniform_world(WORLD_COLOR, WORLD_STRENGTH)
    return coll


def uniform_world(color_hex: str, strength: float):
    """Plain sky colour on the world Background (no texture upstream). The chamber is closed, so the camera never
    sees the world: it only lights the room through the glass roof. A plain colour also keeps the relight on its
    simple path (vs_blender.relight scales the Background colour and strength directly)."""
    world = bpy.context.scene.world
    bg = world.node_tree.nodes[WORLD_BACKGROUND_NODE]
    rgb = M.lift_to_lstar(color_hex, scene_io.current().min_lstar + 15.0)
    lin = M.to_linear(rgb)
    bg.inputs["Color"].default_value = (*lin, 1.0)
    bg.inputs["Strength"].default_value = float(strength)
    world[AUTHORED_STRENGTH] = float(strength)
    world[AUTHORED_COLOR] = list(lin)
    world["vs_palette"] = [M.srgb_to_hex(rgb)]
    return world


def build_hemicycle(frame, scene, laylight):
    stone = M.stone(COLORS["stone"], seed=21, name="gallery_stone", variation=0.25)
    seat_glb = _slot_model(scene, "seat")
    rostrum_glb = os.path.join(_HERE, "models", "rostrum.glb")
    gallery_clearance = (Z_GALLERY - Z_F) - ROWS * ROW_RISE
    root = A.hemicycle(
        frame, radius_inner=R_IN, rows=ROWS, row_rise=ROW_RISE, row_depth=ROW_DEPTH, span_deg=SPAN_DEG,
        aisles_deg=AISLES_DEG, aisle_width=AISLE_WIDTH, seats=seat_glb is None, seat_spacing=SEAT_SPACING,
        desks=True,
        public_gallery=True, gallery_clearance=gallery_clearance, ceiling_height=H - Z_F, skylight_radius=R_SKY,
        ribs=24, interior_light_w=SKYLIGHT_W, rostrum=not os.path.isfile(rostrum_glb),
        colors={k: COLORS[k] for k in ("floor", "rows", "desks", "seats", "aisle", "wall", "pilasters", "ceiling",
                                       "ribs")},
        mats={"gallery": stone, "balustrade": stone, "glass": laylight, "skylight": laylight},
        seed=3, name="hemicycle", location=(0.0, O_Y, Z_F))
    # The toolkit caps the roof with an opaque glowing disc: remove it (the glass roof itself glows) and let the
    # sun and the sky through the roof and its frame.
    cap = bpy.data.objects.get("hemicycle_skylight")
    if cap is not None:
        bpy.data.objects.remove(cap, do_unlink=True)
    for nm in ("hemicycle_skylight_glass", "hemicycle_mullions"):
        _no_shadow(bpy.data.objects.get(nm))
    roof = bpy.data.objects.get("hemicycle_skylight_glass")
    if roof is not None:
        # The glowing roof is what the camera sees; the daylight it stands for is shed by the (relightable) world
        # seen through it and the skylight area lamps, so it must not light the room a second time.
        for attr in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
            setattr(roof, attr, False)
    r_front = R_IN + ROWS * ROW_DEPTH + 0.3
    _remove_hanging_balusters(bpy.data.objects.get("hemicycle_gallery"), r_front, Z_GALLERY - Z_F)
    _remove_orphan_seats(bpy.data.objects.get("hemicycle_seats"), 1.0)
    coll = root.users_collection[0]
    if seat_glb:
        _seat_instances(seat_glb, coll)
    if os.path.isfile(rostrum_glb):
        pixal3d.import_glb(rostrum_glb, 1.9, (0.0, O_Y - 0.6, Z_F), (0.0, 0.0, math.pi), name="rostrum", coll=coll)
    return root, stone, r_front


def _seat_instances(path, coll):
    """One imported armchair, instanced (shared meshes) at every seat place of the toolkit's rows: same radius
    (row + 0.78 m), same angular grid and aisle gaps, minus the places with no desk in front of them (the rule of
    `_remove_orphan_seats`). The toolkit's desks stay; each seat faces the rostrum."""
    t0, t1 = (math.radians(a) for a in SPAN_DEG)
    # The seat model comes from a straight front view (multi-view generation): it already faces glTF +Z (Blender
    # -y). Squaring it up by its footprint would turn it 90 degrees (the armchair is deeper than it is wide).
    template = pixal3d.import_glb(path, SEAT_MODEL_H, (0.0, -50.0, Z_F), (0.0, 0.0, 0.0), name="seat", coll=coll,
                                  straighten=False, min_lstar=SEAT_MIN_LSTAR, min_roughness=SEAT_MIN_ROUGHNESS)
    # The fold between backrest and cushion, just above each desk, rendered below L* 30 on the TV image: the seats
    # cast no shadow (on each other and on the desks) and their velvet albedo floor is raised.
    meshes = [part for part in template.children_recursive if part.type == "MESH"]
    for part in meshes:
        _no_shadow(part)
    # Scaled to SEAT_MODEL_H the armchair would be 0.69 m wide, more than the seat pitch near the desks (0.63 m on
    # the lower rows): narrow it to SEAT_WIDTH_M (the meshes are shared by every instance).
    xs = [v.co.x for part in meshes for v in part.data.vertices]
    sx = SEAT_WIDTH_M / max(1e-6, max(xs) - min(xs))
    for part in meshes:
        part.data.transform(Matrix.Diagonal((sx, 1.0, 1.0, 1.0)))
        part.data.update()
    seat_gap = AISLE_WIDTH / 2 + 0.15                 # toolkit gap_ok margin
    desk_gap = seat_gap + 0.25                        # + one desk step: the seat needs a desk in front
    count = 0
    for k in range(ROWS):
        rr = R_IN + k * ROW_DEPTH
        r_seat, r_desk = rr + 0.78, rr + 0.22
        z = Z_F + (k + 1) * ROW_RISE
        n = int(abs(t1 - t0) * r_seat / SEAT_SPACING)
        for i in range(n + 1):
            th = t0 + (t1 - t0) * (i + 0.5) / (n + 1)
            if any(abs((th - math.radians(a)) * r_seat) <= seat_gap or abs((th - math.radians(a)) * r_desk) <= desk_gap
                   for a in AISLES_DEG):
                continue
            _instance(template, f"seat_{k}_{i}", _arc(r_seat, th, z), -th + SEAT_MODEL_YAW, coll)
            count += 1
    for child in list(template.children):
        bpy.data.objects.remove(child, do_unlink=True)
    bpy.data.objects.remove(template, do_unlink=True)
    return count


def build_far_gallery(stone, r_front):
    """Coping of the far parapet, wood panelling under the gallery, colonnade and entablature of the upper
    gallery (revolved around the hemicycle centre, theta 0 = +y)."""
    coll = scene_io.collection("far_gallery")
    t0, t1 = (math.radians(a) for a in SPAN_DEG)
    seg = int(abs(t1 - t0) / math.radians(1.0))
    r_wall = R_IN + ROWS * ROW_DEPTH + 2.2
    z_top_row = Z_F + ROWS * ROW_RISE
    centre = (0.0, O_Y, 0.0)

    mb = MeshBuilder()   # coping: front, underside of the overhang, top (absolute z)
    zc0, zc1 = Z_GALLERY + 0.93, Z_GALLERY + 1.08
    mb.revolve([(r_front - 0.05, zc0), (r_front - 0.12, zc0), (r_front - 0.12, zc1), (r_front + 0.22, zc1)],
               centre, theta0=t0, theta1=t1, segments=seg)
    coping = mb.to_object("far_parapet_coping", [stone], coll=coll)
    scene_io.add_bevel(coping, 0.01)

    mb = MeshBuilder()   # light wood panelling on the wall under the gallery (lit by a concealed light)
    mb.revolve([(r_wall - 0.03, z_top_row + 0.002), (r_wall - 0.03, Z_GALLERY - 0.27)], centre, theta0=t0,
               theta1=t1, segments=seg)
    panel = M.oiled_wood(COLORS["panelling"], seed=31, name="under_gallery_panelling", grain_axis="Z", variation=0.4)
    mb.to_object("under_gallery_panelling", [panel], coll=coll)

    col_mat = M.stone(COLORS["column"], seed=33, name="colonnade_stone", variation=0.2)
    mb = MeshBuilder()   # colonnade: base, shaft, capital; spacing ~2.3 m, none on the axis above the head
    n_cols = int(abs(t1 - t0) * R_COL / 2.3)
    step = (t1 - t0) / n_cols
    for i in range(n_cols):
        th = (i - n_cols / 2 + 0.5) * step
        if not t0 < th < t1:
            continue
        x, y, _ = _arc(R_COL, th, 0.0)
        rot = (0.0, 0.0, -th)
        mb.box((0.56, 0.56, 0.22), (x, y, Z_GALLERY + 0.001), rot, anchor="bottom")
        mb.cylinder(0.22, Z_ENTABLATURE - 0.2 - (Z_GALLERY + 0.22), (x, y, Z_GALLERY + 0.22), segments=20,
                    radius_top=0.19)
        mb.box((0.6, 0.6, 0.2), (x, y, Z_ENTABLATURE - 0.2), rot, anchor="bottom")
    cols = mb.to_object("colonnade", [col_mat], coll=coll)
    scene_io.add_bevel(cols, 0.01)

    ent_mat = M.plaster(COLORS["entablature"], seed=35, name="entablature_plaster", variation=0.25)
    mb = MeshBuilder()   # entablature with a small cornice lip, facing the centre
    mb.revolve([(R_COL + 0.3, Z_ENTABLATURE), (R_COL - 0.3, Z_ENTABLATURE), (R_COL - 0.3, Z_ENTABLATURE + 0.42),
                (R_COL - 0.4, Z_ENTABLATURE + 0.47), (R_COL - 0.4, H - 0.002)], centre, theta0=t0, theta1=t1,
               segments=seg)
    mb.to_object("entablature", [ent_mat], coll=coll)
    return coll


def build_curtains(calm):
    """Light lavender drapes hanging in the bays of the upper gallery (between the columns, in front of its back
    wall), slowly stirred by a draft: travelling waves, top edge fixed, exactly periodic, frozen near the seam."""
    coll = scene_io.collection("curtains")
    mat = M.fabric(COLORS["curtain"], seed=61, name="gallery_curtains", variation=0.3)
    t0, t1 = (math.radians(a) for a in SPAN_DEG)
    n_cols = int(abs(t1 - t0) * R_COL / 2.3)
    step = (t1 - t0) / n_cols
    r_c = R_IN + ROWS * ROW_DEPTH + 2.2 - 0.3
    z_top, z_bot = Z_ENTABLATURE - 0.08, Z_GALLERY + 0.06
    h = z_top - z_bot
    width = CURTAIN_WIDTH
    nx, ny = 30, 14
    made = []
    for i in range(n_cols - 1):
        th_m = (i - n_cols / 2 + 1) * step
        if abs(r_c * math.sin(th_m)) > CURTAIN_HALF_SPAN_M:
            continue
        verts, faces = [], []
        for j in range(ny + 1):
            z = z_top - h * j / ny
            for k in range(nx + 1):
                u = k / nx
                th = th_m + (u - 0.5) * width / r_c
                r = r_c + 0.035 * math.sin(2 * math.pi * u * width / 0.28) * (0.6 + 0.4 * j / ny)
                verts.append(_arc(r, th, z))
        for j in range(ny):
            for k in range(nx):
                a = j * (nx + 1) + k
                faces.append((a, a + 1, a + nx + 2, a + nx + 1))
        mb = MeshBuilder()
        mb.add(verts, faces)
        obj = mb.to_object(f"curtain_{i:02d}", [mat], coll=coll, smooth=True,
                           orient_towards=(0.0, O_Y, Z_GALLERY + 1.0))
        made.append(obj)
        radial = (math.sin(th_m), math.cos(th_m), 0.0)
        tangent = (math.cos(th_m), -math.sin(th_m), 0.0)
        if scene_io.current().loop_frames > 1:
            AN.wind_shape_keys(obj, amplitude_m=CURTAIN_SWAY_M, direction=radial, wave_axis=tangent,
                               weight=lambda co: max(0.0, (z_top - co[2]) / h) ** 1.5, wavelength_m=1.3,
                               period_s=7.0, harmonics=2, gust=0.4, seed=90 + i, mask=calm, name="draft")
    return made


def _roof_z(r: float) -> float:
    """Height of the toolkit's glass roof (a flat cone: H at R_SKY, H + 0.6 at the centre)."""
    return H + 0.6 * (1.0 - r / R_SKY)


def build_roof_frame():
    """Light painted iron frame just under the glowing glass roof (rings and radial ribs): it is what makes the
    white band at the top of the extension read as a verriere. No shadows (calm light on the tiers and the seam)."""
    coll = scene_io.collection("roof_frame")
    mat = M.painted_metal(COLORS["roof_frame"], seed=55, name="roof_frame_paint", roughness=0.6)
    centre = (0.0, O_Y, 0.0)
    mb = MeshBuilder()
    for r in ROOF_RINGS:
        z = _roof_z(r)
        mb.revolve([(r + 0.05, z - 0.03), (r + 0.05, z - 0.15), (r - 0.05, z - 0.15), (r - 0.05, z - 0.03)],
                   centre, theta0=0.0, theta1=2 * math.pi, segments=144)
    slope = math.atan2(0.6, R_SKY)
    r0, r1 = ROOF_RINGS[0], R_SKY
    for i in range(ROOF_RIBS):
        th = 2 * math.pi * i / ROOF_RIBS
        rm = (r0 + r1) / 2
        x, y, _ = _arc(rm, th, 0.0)
        mb.box((0.07, r1 - r0, 0.11), (x, y, _roof_z(rm) - 0.09), (-slope, 0.0, -th))
    obj = mb.to_object("roof_frame", [mat], coll=coll)
    _no_shadow(obj)
    return obj


def build_near_gallery(frame, scene):
    """The presenter's gallery: floor slab, parapet with a velvet rail (gltf slot gallery-railing), the wall
    below it (behind the rostrum) and the wall behind the camera."""
    coll = scene_io.collection("near_gallery")
    floor = frame.floor_z
    y0, y1 = NEAR_PARAPET_Y
    wall_mat = M.plaster(COLORS["rostrum_wall"], seed=41, name="near_walls", variation=0.3)
    mb = MeshBuilder()
    mb.box((2 * HALF_WIDTH, y0 - BACK_WALL_Y, 0.3), (0.0, (y0 + BACK_WALL_Y) / 2, floor - 0.3), anchor="bottom")
    mb.box((2 * HALF_WIDTH, y1 - y0, floor - 0.002 - Z_F), (0.0, (y0 + y1) / 2, Z_F), anchor="bottom")
    mb.box((2 * HALF_WIDTH, 0.3, H + 1.0 - Z_F), (0.0, BACK_WALL_Y - 0.15, Z_F), anchor="bottom")
    mb.to_object("near_gallery_shell", [wall_mat], coll=coll)

    glb = _slot_model(scene, "gallery-railing")
    spans = [(-HALF_WIDTH, HALF_WIDTH)]
    if glb:
        # A Pixal3D module has rounded ends: copies side by side read as separate benches. One module, centred
        # on the camera axis and stretched along x to RAILING_MODEL_SPAN, covers everything seen through the
        # panel at this depth; the procedural parapet continues beyond it, where neither view reaches.
        prop = pixal3d.import_glb(glb, NEAR_PARAPET_H + 0.06, (0.0, (y0 + y1) / 2, floor), name="gallery_railing",
                                  coll=coll)
        _level_long_axis(prop)
        lo, hi = _x_extent(prop)
        prop.scale = (RAILING_MODEL_SPAN / max(0.1, hi - lo), 1.0, 1.0)
        half = RAILING_MODEL_SPAN / 2 - 0.05   # the procedural pieces tuck under the module's rounded ends
        spans = [(-HALF_WIDTH, -half), (half, HALF_WIDTH)]
    stone = M.stone(COLORS["near_stone"], seed=43, name="near_parapet_stone", variation=0.25)
    velvet = M.fabric(COLORS["velvet"], seed=45, velvet=True, name="near_parapet_velvet")
    mb = MeshBuilder()
    for a, b in spans:
        w, cx = b - a, (a + b) / 2
        mb.box((w, y1 - y0, NEAR_PARAPET_H - 0.05), (cx, (y0 + y1) / 2, floor + 0.05), mat=0, anchor="bottom")
        mb.box((w, y1 - y0 + 0.04, 0.06), (cx, (y0 + y1) / 2, floor), mat=0, anchor="bottom")   # base
        mb.box((w, y1 - y0 - 0.04, 0.06), (cx, (y0 + y1) / 2, floor + NEAR_PARAPET_H + 0.001), mat=1,
               anchor="bottom")
    obj = mb.to_object("near_parapet", [stone, velvet], coll=coll)
    scene_io.add_bevel(obj, 0.012, segments=3)
    return coll


def _level_long_axis(root) -> float:
    """Roll a prop's meshes about Y so that its top runs level along X (the single-view parapet model came out
    about 1 degree off). Least-squares slope of z over x of the vertices in the top band of the model. Returns the
    applied angle (radians)."""
    meshes = [o for o in root.children_recursive if o.type == "MESH"]
    co = [v.co for o in meshes for v in o.data.vertices]
    z_top = max(c.z for c in co)
    band = [c for c in co if c.z > z_top - LEVEL_TOP_BAND_M]
    n = len(band)
    mx = sum(c.x for c in band) / n
    mz = sum(c.z for c in band) / n
    sxx = sum((c.x - mx) ** 2 for c in band)
    slope = sum((c.x - mx) * (c.z - mz) for c in band) / max(sxx, 1e-12)
    angle = math.atan(slope)
    rot = Matrix.Rotation(angle, 4, "Y")   # rotating about +Y by atan(dz/dx) brings the +x end down
    for o in meshes:
        o.data.transform(rot)
        o.data.update()
    root["vs_level_roll_deg"] = math.degrees(angle)
    return angle


def _x_extent(root):
    bpy.context.view_layer.update()
    xs = [(o.matrix_world @ v.co).x for o in root.children_recursive if o.type == "MESH" for v in o.data.vertices]
    return (min(xs), max(xs)) if xs else (0.0, 1.0)


def build_daylight(frame, laylight, calm):
    """Slow, periodic daylight variation: the glow of the glass roof and a small daylight lamp breathe together
    (one smooth noise sampled on a circle in time, a few percent). KEY_LIGHT and the world stay fixed."""
    n = frame.loop_frames
    coll = scene_io.collection("Lights")
    sky_light = bpy.data.objects.get("hemicycle_skylight_light")
    if sky_light is not None:            # the toolkit's daylight area lamp under the roof: soft, wide
        sky_light.data.energy = SKYLIGHT_W
        sky_light.data.size = 2 * R_SKY * 0.8
        sky_light[AUTHORED_STRENGTH] = SKYLIGHT_W
        sky_light.data[AUTHORED_STRENGTH] = SKYLIGHT_W
        sky_light.visible_camera = False     # the camera sees the glowing glass roof, not the lamp
    drift = bpy.data.lights.new("DAYLIGHT_DRIFT", "AREA")
    drift.shape = "DISK"
    drift.size = 2 * R_SKY * 0.8
    lin = M.to_linear(M.hex_to_srgb(COLORS["laylight"]))
    drift.color = tuple(c / max(lin) for c in lin)
    drift.energy = DRIFT_W
    dobj = bpy.data.objects.new("DAYLIGHT_DRIFT", drift)
    scene_io.link(dobj, coll)
    dobj.location = (0.0, O_Y, H - 0.1)
    dobj.visible_camera = False
    # animated: not scaled by the relight (only its small mean would be); documented in NOTES.md
    dobj[RELIGHT_ROLE] = "fixed"
    dobj[AUTHORED_STRENGTH] = DRIFT_W

    def breath(f):
        return AN.periodic_noise(f, n, 17, radius=0.8, octaves=2)

    if n > 1:
        AN.bake(drift, "energy", lambda f: DRIFT_W * (1.0 + 0.9 * breath(f)), loop_frames=n)
        bsdf = next(nd for nd in laylight.node_tree.nodes if nd.type == "BSDF_PRINCIPLED")
        AN.bake(laylight.node_tree, f'nodes["{bsdf.name}"].inputs["Emission Strength"].default_value',
                lambda f: LAYLIGHT_STRENGTH * (1.0 + DAYLIGHT_VARIATION * breath(f)), loop_frames=n)
    # concealed lights under the far gallery (segments along the arc): keep the recess behind the top row light
    r_front = R_IN + ROWS * ROW_DEPTH + 0.3
    r_wall = R_IN + ROWS * ROW_DEPTH + 2.2
    z_top_row = Z_F + ROWS * ROW_RISE
    seg_len = 4.0
    count = 7
    for k in range(count):
        th = (k - (count - 1) / 2) * seg_len / (r_front + 0.3)
        lo = _area_light(f"UNDER_GALLERY_LIGHT_{k}", location=_arc(r_front + 0.3, th, Z_GALLERY - 0.33),
                         toward=_arc(r_wall, th, z_top_row + 0.3), energy=UNDER_GALLERY_W / count * 1.0,
                         color_hex="#ffe9cf", size=(seg_len * 0.95, 0.3), coll=coll)
        lo.visible_camera = False       # radial aim with local Y up: the long side follows the arc
    # soft light inside the upper gallery, between the colonnade and its back wall (shaded by the ceiling ring)
    for k in range(count):
        th = (k - (count - 1) / 2) * seg_len / R_COL
        lo = _area_light(f"UPPER_GALLERY_LIGHT_{k}", location=_arc(R_COL - 0.7, th, Z_ENTABLATURE - 0.25),
                         toward=_arc(r_wall, th, Z_GALLERY + 0.8), energy=UPPER_GALLERY_W / count,
                         color_hex="#fff0dc", size=(seg_len * 0.95, 0.3), coll=coll)
        lo.visible_camera = False


def build_lamps(frame, scene, calm):
    """Two pendant lamps with opaline globes hanging from the roof frame, in the extension (well above the seam
    band), with a gentle flicker and a tiny sway."""
    coll = scene_io.collection("lamps")
    glb = _slot_model(scene, "pendant-lamp")
    brass = M.painted_metal(COLORS["brass"], seed=51, name="lamp_brass", roughness=0.5)
    n = frame.loop_frames
    for i, (x, y, zg) in enumerate(LAMPS):
        r = math.hypot(x, y - O_Y)
        hook_z = H + 0.6 * (1.0 - r / R_SKY) - 0.02        # under the glass roof (cone of the toolkit)
        root = scene_io.empty(f"lamp_{i}", (x, y, hook_z), coll=coll)
        glow = M.emissive(COLORS["globe"], 3.0, base=COLORS["globe"], name=f"lamp_glow_{i}")
        if glb:
            prop = pixal3d.import_glb(glb, hook_z - (zg - 0.25), (x, y, zg - 0.25), name=f"lamp_model_{i}",
                                      coll=coll)
            scene_io.parent_to(prop, root)
            prop.location = (0.0, 0.0, zg - 0.25 - hook_z)
            for part in prop.children_recursive:
                _no_shadow(part)
            # The import makes every prop matte and non-emissive: the model's opaline globe would read as a dull
            # ball. An emissive sphere fitted on it (measured on the model) gives back the glow and its flicker.
            bpy.context.view_layer.update()
            pts = [part.matrix_world @ v.co for part in prop.children_recursive if part.type == "MESH"
                   for v in part.data.vertices]
            z_low = min(p.z for p in pts)
            band = [p for p in pts if p.z < z_low + GLOBE_SEARCH_M]
            gx = 0.5 * (min(p.x for p in band) + max(p.x for p in band))
            gy = 0.5 * (min(p.y for p in band) + max(p.y for p in band))
            radius = 0.5 * max(max(p.x for p in band) - min(p.x for p in band),
                               max(p.y for p in band) - min(p.y for p in band))
            mb = MeshBuilder()
            P.sphere(mb, (gx - x, gy - y, z_low + radius - hook_z), radius * GLOBE_SHELL, segments=24, rings=14,
                     mat=0)
            shell = mb.to_object(f"lamp_globe_{i}", [glow], coll=coll, smooth=True)
            scene_io.parent_to(shell, root)
            _no_shadow(shell)
        else:
            mb = MeshBuilder()
            mb.cylinder(0.09, 0.06, (0.0, 0.0, -0.06), segments=16, mat=0)                       # canopy
            P.tube(mb, [(0.0, 0.0, -0.06), (0.0, 0.0, zg - hook_z + 0.22)], 0.012, sides=8, mat=0)  # rod
            mb.cylinder(0.08, 0.06, (0.0, 0.0, zg - hook_z + 0.2), segments=16, radius_top=0.05, mat=0)  # gallery
            P.sphere(mb, (0.0, 0.0, zg - hook_z), 0.25, segments=24, rings=14, mat=1)                # globe
            obj = mb.to_object(f"lamp_body_{i}", [brass, glow], coll=coll, smooth=True)
            scene_io.parent_to(obj, root)
            _no_shadow(obj)          # a swaying lamp must not drag a sun shadow across the tiers
        ld = bpy.data.lights.new(f"lamp_light_{i}", "POINT")
        ld.energy = LAMP_W
        lin = M.to_linear(M.hex_to_srgb(COLORS["globe"]))
        ld.color = tuple(c / max(lin) for c in lin)
        ld.shadow_soft_size = 0.2
        lo = bpy.data.objects.new(f"lamp_light_{i}", ld)
        scene_io.link(lo, coll)
        scene_io.parent_to(lo, root)
        lo.location = (0.0, 0.0, zg - hook_z)
        lo[RELIGHT_ROLE] = "fixed"
        lo[AUTHORED_STRENGTH] = LAMP_W
        bpy.context.view_layer.update()
        if n > 1:
            AN.light_flicker(lo, amount=LAMP_FLICKER, speed=2.5, seed=60 + i, mask=calm,
                             emissive_materials=[glow], loop_frames=n)
            AN.sway_rotation(root, axis=0, amplitude_deg=LAMP_SWAY_DEG, period_s=5.0, seed=70 + i, mask=calm,
                             loop_frames=n)
            AN.sway_rotation(root, axis=1, amplitude_deg=LAMP_SWAY_DEG * 0.7, period_s=6.2, seed=80 + i, mask=calm,
                             loop_frames=n)
    return coll


def build_dust(frame, calm):
    """Dust motes catching the daylight in the air between the galleries (mid layer, 1 to 7 m behind the panel),
    each on a closed periodic drift; none in the seam band (they would move there)."""
    coll = scene_io.collection("dust")
    n = frame.loop_frames
    mat = M.emissive(COLORS["dust"], DUST_GLOW, name="dust_glow")
    rnd = random.Random(7)
    made, tries = 0, 0
    while made < DUST_COUNT and tries < DUST_COUNT * 50:
        tries += 1
        p = (rnd.uniform(-1.4, 1.4), rnd.uniform(1.0, 7.0), rnd.uniform(-1.2, 2.4))
        if calm(p) < 1.0:
            continue
        mb = MeshBuilder()
        P.sphere(mb, (0.0, 0.0, 0.0), DUST_RADIUS_M * rnd.uniform(0.7, 1.3), segments=8, rings=5)
        obj = mb.to_object(f"dust_{made:02d}", [mat], coll=coll, smooth=True)
        obj.location = p
        obj.visible_shadow = False
        if n > 1:
            seed = 100 + made

            def pos(f, p=p, seed=seed):
                return tuple(c + a * AN.periodic_noise(f, n, seed * 3 + k, radius=0.7, octaves=2)
                             for k, (c, a) in enumerate(zip(p, DUST_DRIFT_M)))

            AN.bake(obj, "location", pos, loop_frames=n)
        made += 1
    return coll


def scrub_ui_paths() -> None:
    """The factory start-up UI keeps a file browser (Shading workspace) whose folder history holds the user's home
    folder, and Blender writes it into the .blend. Drop the workspaces that contain a file browser (the backdrop
    needs no UI) so no machine path lands in the public repository."""
    doomed = [ws for ws in bpy.data.workspaces
              if any(sp.type == "FILE_BROWSER" for sc in ws.screens for area in sc.areas for sp in area.spaces)]
    if doomed:
        bpy.data.batch_remove(doomed)


def render_settings(scene) -> None:
    """EEVEE drafts closer to the Cycles look (screen-space ray tracing + fast GI); Cycles keeps its defaults."""
    ee = scene.eevee
    for attr, value in (("use_raytracing", True), ("use_fast_gi", True), ("use_shadows", True)):
        if hasattr(ee, attr):
            setattr(ee, attr, value)
    if hasattr(ee, "fast_gi_method"):
        ee.fast_gi_method = "GLOBAL_ILLUMINATION"


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def build(cfg=None):
    scene_def = _scene_json()
    frame = scene_io.new_scene(_build_config(cfg), name=SCENE_ID)
    calm = AN.SeamBand.from_frame(frame)
    build_lights(frame)
    laylight = M.emissive(COLORS["laylight"], LAYLIGHT_STRENGTH, base=COLORS["laylight_base"], name="laylight")
    _, stone, r_front = build_hemicycle(frame, scene_def, laylight)
    build_far_gallery(stone, r_front)
    build_roof_frame()
    build_curtains(calm)
    build_near_gallery(frame, scene_def)
    build_daylight(frame, laylight, calm)
    build_lamps(frame, scene_def, calm)
    build_dust(frame, calm)
    render_settings(bpy.context.scene)
    bpy.context.preferences.filepaths.save_version = 0     # no scene.blend1 backup next to the committed file
    scrub_ui_paths()
    bpy.context.scene["vs_scene_id"] = SCENE_ID
    bpy.context.scene.frame_set(0)
    return frame


if __name__ == "__main__":
    _cfg, _out = scene_io.load_build_args()
    build(_cfg)
    if _out:
        scene_io.save_blend(_out)
