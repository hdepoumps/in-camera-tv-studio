"""Blender toolkit (blender/vs_blender/toolkit): builders, periodic animation, relight convention, checks, glb import.

Most tests run Blender headless twice (one build process, one process that reopens the saved .blend without the
toolkit) and assert on the JSON reports they write; they are skipped when Blender is missing. A few pure-Python
tests of the periodic helpers run without Blender.
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from studio.config import load_config

ROOT = Path(__file__).resolve().parents[1]
BLENDER_DIR = ROOT / "blender"
LOOP_FRAMES = 12
TIMEOUT_S = 900


def _blender_executable() -> str | None:
    cfg = load_config()      # the local override holds the Blender path on this machine
    exe = cfg.render.blender.executable
    if Path(exe).is_file():
        return exe
    return shutil.which(exe)


def _run_blender(exe: str, args: list[str], log: Path) -> None:
    """Run Blender and stop only that process on timeout (never by name)."""
    proc = subprocess.Popen([exe, "-b", "--factory-startup", "--python-exit-code", "1", *args],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace")
    try:
        out, _ = proc.communicate(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        log.write_text(out or "", encoding="utf-8")
        pytest.fail(f"Blender timed out after {TIMEOUT_S} s (log: {log})")
    log.write_text(out or "", encoding="utf-8")
    if proc.returncode != 0:
        pytest.fail(f"Blender failed ({proc.returncode}):\n{(out or '')[-4000:]}")


BUILD_SCRIPT = r'''
import json, math, os, sys, traceback
sys.path.insert(0, BLENDER_DIR)
import bpy
import numpy as np
from mathutils import Vector
from vs_blender.toolkit import (scene_io, sky, architecture as A, props as P, materials as M, animation as AN,
                                checks, pixal3d, KEY_LIGHT_NAME, AUTHORED_STRENGTH, WORLD_BACKGROUND_NODE)

cfg, out = scene_io.load_build_args()
rep = {}
fr = scene_io.new_scene(cfg)
N = fr.loop_frames
sc = bpy.context.scene
rep["scene"] = {"frame_start": sc.frame_start, "frame_end": sc.frame_end, "fps": sc.render.fps / sc.render.fps_base,
                "view_transform": sc.view_settings.view_transform, "look": sc.view_settings.look,
                "unit_scale": sc.unit_settings.scale_length, "floor_z": fr.floor_z, "loop_frames": N,
                "camera_center": list(fr.camera_center)}

# --- materials (default colours, plus a dark input that must be lifted)
mats = [M.plaster(), M.stone(), M.sandstone(), M.brick(), M.roof_tiles(), M.painted_wood(),
        M.oiled_wood(planks=(0.14, 1.2)), M.fabric(), M.fabric(velvet=True), M.painted_metal(), M.cobblestones(),
        M.sand(), M.foliage(), M.glass(), M.emissive(), M.flat("#202020", name="dark_input")]
rep["materials"] = checks.material_palette_report(mats=mats)
rep["kinds"] = sorted({m["vs_kind"] for m in mats})

# --- sky, key light, clouds (static in the seam band), fill
band = AN.SeamBand.from_frame(fr)
sky.daylight_rig(fr, azimuth_deg=-35.0, elevation_deg=35.0, physical=True, with_clouds=True, bounce=True)
key = bpy.data.objects.get(KEY_LIGHT_NAME)
w = sc.world
rep["key_light"] = {"exists": key is not None, "type": key.data.type if key else None,
                    "authored_strength_obj": key.get(AUTHORED_STRENGTH) if key else None,
                    "authored_strength_data": key.data.get(AUTHORED_STRENGTH) if key else None,
                    "energy": key.data.energy if key else None, "color": list(key.data.color) if key else None,
                    "gain": sky.blackbody_gain(key.get("authored_temperature_k", 5200.0)) if key else None,
                    "direction_tv": list(key.get("authored_direction_tv", [])) if key else None,
                    "z_axis_world": list(key.matrix_world.to_quaternion() @ Vector((0, 0, 1))) if key else None,
                    "animated": bool(AN.iter_fcurves(key) or AN.iter_fcurves(key.data)) if key else None}
bg = w.node_tree.nodes.get(WORLD_BACKGROUND_NODE)
world_paths = [fc.data_path for fc in AN.iter_fcurves(w.node_tree)]
rep["world"] = {"background_node": bg is not None, "authored_strength": w.get(AUTHORED_STRENGTH),
                "strength": bg.inputs["Strength"].default_value if bg else None,
                "strength_animated": any("Strength" in p or ".inputs[1]" in p and "WORLD" in p for p in world_paths),
                "cloud_channels": len(world_paths)}

# --- one of each builder family (spread out so they do not overlap)
A.arena_tiers(fr, radius=8.0, tiers=3, span_deg=(-40.0, 40.0), gallery=True)
A.street(fr, location=(60.0, 0.0, fr.floor_z))
A.facade(fr, location=(60.0, 30.0, None), shutters="mixed", seed=1)
A.hemicycle(fr, location=(-60.0, 0.0, fr.floor_z), rows=3, rostrum=True)
A.room_shell(fr, location=(0.0, -60.0, fr.floor_z),
             windows=[{"wall": "back", "x": 2.3, "z": 0.9, "w": 1.0, "h": 1.2},
                      {"wall": "left", "x": 1.4, "door": True, "w": 0.9, "h": 2.1}])
P.bunting((-1.2, 1.2, 0.95), (1.2, 1.3, 1.0), sag=0.15, mask=band)
P.flag((0.9, 2.2, fr.floor_z), pole_height=2.2, size=(0.8, 0.5), mask=band)
P.banner((-1.2, 2.4, 1.4), height=1.0, mask=band)
P.lantern((-0.4, 1.8, 1.6), mask=band)
P.string_lights((-1.0, 2.6, 1.8), (1.0, 2.6, 1.8), bulbs=6)
P.potted_plant((-0.9, 1.6, fr.floor_z), mask=band)
P.tree((1.8, 5.0, fr.floor_z), leaves=60, mask=band)
P.chair((0.3, 1.5, fr.floor_z)); P.music_stand((-0.2, 1.5, fr.floor_z))
P.drum((60.0, 3.0, fr.floor_z)); P.drum((60.5, 3.0, fr.floor_z), kind="snare")
P.brass((61.0, 3.0, fr.floor_z)); P.brass((61.5, 3.0, fr.floor_z), kind="trumpet")
P.birds((0.0, 60.0, 15.0), count=3, mask=band)
fallback = pixal3d.import_glb(os.path.join(out, "missing.glb"), 1.2, (-62.0, 3.0, fr.floor_z))
rep["fallback"] = {"vs_fallback": bool(fallback.get("vs_fallback")), "height": pixal3d.world_height(fallback)}
rep["builders"] = sorted({o.get("vs_builder") for o in bpy.data.objects if o.get("vs_builder")})
rep["props"] = sorted({o.get("vs_prop") for o in bpy.data.objects if o.get("vs_prop")})
rep["object_count"] = len(bpy.data.objects)

# --- damping masks: a mesh half inside a box mask moves only outside it
mb = scene_io.MeshBuilder()
mb.grid(2.0, 1.0, 8, 4, matrix=scene_io.to_matrix((70.0, 10.0, 2.0)))
probe = mb.to_object("mask_probe", [M.plaster()], merge_distance=None)
box = AN.BoxMask((69.0, 9.0, 0.0), (71.0, 11.0, 5.0), falloff_m=0.3)   # covers x in [69, 71]: the left half
AN.wind_shape_keys(probe, amplitude_m=0.2, direction=(0, 1, 0), mask=box, period_s=0.2, seed=3)
dg = bpy.context.evaluated_depsgraph_get()
moved_in, moved_out = 0.0, 0.0
rest = [v.co.copy() for v in probe.data.vertices]
for f in (1, 2, 3, 5):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    me = probe.evaluated_get(dg).to_mesh()
    for v, r in zip(me.vertices, rest):
        d = (v.co - r).length
        wx = 70.0 + r.x
        if wx <= 70.6:
            moved_in = max(moved_in, d)
        elif wx >= 71.4:
            moved_out = max(moved_out, d)
    probe.evaluated_get(dg).to_mesh_clear()
sc.frame_set(0)
on_seam = Vector(fr.camera_center) + (Vector((0.0, 0.0, fr.panel_top_z)) - Vector(fr.camera_center)) * 6.0
rep["masks"] = {"moved_inside_box": moved_in, "moved_outside_box": moved_out,
                "seam_factor_on_seam": band(tuple(on_seam)),
                "seam_factor_far_above": band((0.0, 30.0, 25.0)),
                "seam_factor_sky_horizontal": band.direction_factor((0.0, 1.0, 0.0)),
                "half_angle_deg": math.degrees(band.half_angle)}

# --- periodic noise
pn = [AN.periodic_noise(f, N, 7, radius=2.0) for f in range(N + 1)]
rep["periodic_noise"] = {"closure": abs(pn[0] - pn[N]), "span": max(pn) - min(pn)}

# --- loop closure: state, then renders (Cycles CPU, static seed: frame N must equal frame 0)
rep["state_closure"] = checks.state_closure(0, N, tol=1e-6)
rep["motion"] = checks.motion_amplitude(range(0, 4))
rep["render_closure"] = checks.render_loop_closure(out, width=48, height=80, samples=4)
mid = scene_io.render_still(os.path.join(out, "mid.png"), frame_number=N // 2, width=48, height=80, samples=4)
rep["render_motion"] = checks.image_difference(rep["render_closure"]["paths"][0], mid)
rep["luminance_frame0"] = checks.luminance_report(rep["render_closure"]["paths"][0])
half = np.zeros((10, 10, 3), dtype=np.float32); half[:, 5:] = 1.0
rep["dark_fraction_synthetic"] = checks.dark_fraction(half, 30.0)
ee = scene_io.render_still(os.path.join(out, "eevee.png"), frame_number=0, width=32, height=48, samples=2,
                           engine="BLENDER_EEVEE")
rep["eevee"] = checks.luminance_report(ee)

# --- glb round trip: a 0.4 x 0.6 x 2.0 dark cube exported by Blender, imported at 1.5 m (and decimated)
src_mat = bpy.data.materials.new("glb_dark")
src_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.01, 0.01, 0.01, 1.0)
src_mat.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
mb = scene_io.MeshBuilder(); mb.box((0.4, 0.6, 2.0), (0.0, 0.0, 0.0))
cube = mb.to_object("glb_cube", [src_mat])
for o in bpy.context.view_layer.objects:
    o.select_set(False)
cube.select_set(True)
bpy.context.view_layer.objects.active = cube
glb = os.path.join(out, "cube.glb")
bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True)
bpy.data.objects.remove(cube)
root = pixal3d.import_glb(glb, 1.5, (65.0, 5.0, fr.floor_z), (0.0, 0.0, 0.3), name="glb_prop")
root2 = pixal3d.import_glb(glb, 0.8, (66.0, 5.0, fr.floor_z), decimate_ratio=0.5, name="glb_prop_decimated")
bpy.context.view_layer.update()
children = [o for o in root.children if o.type == "MESH"]
zs = [(c.matrix_world @ v.co).z for c in children for v in c.data.vertices]
imported_mats = [s.material for c in children for s in c.material_slots if s.material]
bsdf = [n for n in imported_mats[0].node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0] if imported_mats else None
rep["glb"] = {"height": pixal3d.world_height(root), "height_decimated": pixal3d.world_height(root2),
              "bottom_z": min(zs) if zs else None, "floor_z": fr.floor_z,
              "object_scale": [list(c.scale) for c in children], "fallback": bool(root.get("vs_fallback")),
              "palette_lstar": [M.lstar(h) for m in imported_mats for h in m.get("vs_palette", [])],
              "metallic": bsdf.inputs["Metallic"].default_value if bsdf else None,
              "mesh_count": len(children)}

rep["palette_all"] = checks.material_palette_report()
blend = scene_io.save_blend(os.path.join(out, "scene.blend"))
rep["blend"] = blend

# --- colour path: a gradient sky read back through Standard / sRGB (8-bit PNG), looking at zenith and nadir
scene_io.new_scene(cfg)
sky.gradient_world("#bcd8ee", "#f4ead6")
cam = bpy.data.objects.new("updown", bpy.data.cameras.new("updown"))
scene_io.link(cam)
cam.data.lens = 200.0
cam.location = (0.0, 0.0, 0.0)
readback = {}
for tag, rot in (("top", (math.pi, 0.0, 0.0)), ("bottom", (0.0, 0.0, 0.0))):
    cam.rotation_euler = rot
    p = scene_io.render_still(os.path.join(out, f"sky_{tag}.png"), width=8, height=8, samples=4, camera=cam)
    arr, _ = checks.read_image(p)
    readback[tag] = arr.reshape(-1, 3).mean(axis=0).tolist()
rep["colour_path"] = {"top": readback["top"], "bottom": readback["bottom"],
                      "top_expected": list(M.hex_to_srgb("#bcd8ee")), "bottom_expected": list(M.hex_to_srgb("#f4ead6"))}

# --- clouds are static along the seam ray (shader mask), drifting elsewhere
fr = scene_io.new_scene(cfg)
sky.gradient_world("#bcd8ee", "#f4ead6")
band = AN.SeamBand.from_frame(fr)
sky.clouds(mask=band, coverage=0.55, drift=(0.25, 0.1))
cam = bpy.data.objects.new("probe_cam", bpy.data.cameras.new("probe_cam"))
scene_io.link(cam)
cam.data.lens = 2000.0                        # about 1 degree: inside the band's half angle
cam.location = fr.camera_center
cam.rotation_mode = "QUATERNION"
clouds_diff = {}
for tag, target in (("seam", Vector((0.0, 0.0, fr.panel_top_z))), ("sky", Vector(fr.camera_center) + Vector((0.0, 0.6, 0.8)))):
    d = (target - Vector(fr.camera_center)).normalized()
    cam.rotation_quaternion = (-d).to_track_quat("Z", "Y")
    a = scene_io.render_still(os.path.join(out, f"clouds_{tag}_a.png"), frame_number=0, width=16, height=16, samples=4, camera=cam)
    b = scene_io.render_still(os.path.join(out, f"clouds_{tag}_b.png"), frame_number=N // 2, width=16, height=16, samples=4, camera=cam)
    clouds_diff[tag] = checks.image_difference(a, b)["max_abs"]
rep["clouds_seam"] = clouds_diff

# --- a static backdrop (loop of one frame) with animated helpers still closes
cfg1 = dict(cfg or {}); cfg1["loop_frames"] = 1
fr1 = scene_io.new_scene(cfg1)
sky.daylight_rig(fr1)
P.bunting((-1.0, 2.0, 1.0), (1.0, 2.0, 1.0)); P.lantern((0.0, 2.0, 1.5)); P.birds((0.0, 40.0, 10.0), count=2)
P.tree((2.0, 6.0, fr1.floor_z), leaves=20)
rep["static_loop"] = {"closure": checks.state_closure(), "frame_end": bpy.context.scene.frame_end}
with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1, default=str)
'''

REOPEN_SCRIPT = r'''
import json, os, sys
import bpy
out = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
N = int(sc["vs_loop_frames"])

def snap(f):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    vals = {}
    for o in sc.objects:
        ev = o.evaluated_get(dg)
        vals["m:" + o.name] = [c for r in ev.matrix_world for c in r]
        if o.type == "LIGHT":
            vals["e:" + o.name] = [ev.data.energy]
        if o.type == "MESH" and o.data.shape_keys is not None:
            me = ev.to_mesh()
            vals["v:" + o.name] = [c for v in me.vertices for c in v.co]
            ev.to_mesh_clear()
    return vals

a, b, c = snap(0), snap(N), snap(N // 2)
def diff(x, y):
    return max((max((abs(p - q) for p, q in zip(x[k], y[k])), default=0.0) for k in x), default=0.0)
rep = {"loop_frames": N, "closure": diff(a, b), "mid_motion": diff(a, c),
       "shape_key_objects": sum(1 for o in sc.objects if o.type == "MESH" and o.data.shape_keys is not None),
       "frame_end": sc.frame_end, "view_transform": sc.view_settings.view_transform,
       "preview_camera_left": "VS_PREVIEW_CAMERA" in bpy.data.objects, "scene_camera": bool(sc.camera)}
with open(os.path.join(out, "reopen.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f)
'''


@pytest.fixture(scope="module")
def blender_exe():
    exe = _blender_executable()
    if not exe:
        pytest.skip("Blender not found (set render.blender.executable in config/local.yaml)")
    return exe


@pytest.fixture(scope="module")
def reports(blender_exe, tmp_path_factory):
    out = tmp_path_factory.mktemp("blender_toolkit")
    cfg = load_config()
    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps({"config": cfg.model_dump(mode="json"), "loop_frames": LOOP_FRAMES, "fps": 25}),
                        encoding="utf-8")
    script = out / "build_toolkit_test.py"
    script.write_text(f"BLENDER_DIR = {str(BLENDER_DIR)!r}\n" + BUILD_SCRIPT, encoding="utf-8")
    _run_blender(blender_exe, ["--python", str(script), "--", "--config", str(cfg_path), "--out", str(out)],
                 out / "build.log")
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    reopen = out / "reopen.py"
    reopen.write_text(REOPEN_SCRIPT, encoding="utf-8")
    _run_blender(blender_exe, [str(out / "scene.blend"), "--python", str(reopen), "--", str(out)],
                 out / "reopen.log")
    rep["reopen"] = json.loads((out / "reopen.json").read_text(encoding="utf-8"))
    return rep


# ---------------------------------------------------------------------------------------------------------------
# Blender tests
# ---------------------------------------------------------------------------------------------------------------

def test_scene_settings(reports):
    s = reports["scene"]
    assert s["frame_start"] == 0 and s["frame_end"] == LOOP_FRAMES - 1
    assert s["loop_frames"] == LOOP_FRAMES
    assert s["fps"] == pytest.approx(25.0)
    assert s["view_transform"] == "Standard" and s["look"] == "None"
    assert s["unit_scale"] == 1.0
    cfg = load_config(use_local=False)
    tv = cfg.hardware.tv
    assert s["floor_z"] == pytest.approx(-(tv.active_bottom_height_m + tv.active_area_m[1] / 2))
    assert s["camera_center"][1] < 0          # camera at y < 0, backdrop at y > 0


def test_every_builder_family_builds(reports):
    assert set(reports["builders"]) >= {"arena", "street", "facade", "hemicycle", "room", "tribune"}
    assert set(reports["props"]) >= {"bunting", "flag", "banner", "lantern", "string_lights", "plant", "tree", "chair",
                                     "music_stand", "drum", "brass", "birds"}
    assert reports["object_count"] > 60


def test_material_base_colours_are_light(reports):
    mat = reports["materials"]
    assert mat["ok"], mat["failures"]
    assert not mat["failures"] and not mat["unchecked"]
    assert min(mat["materials"].values()) >= 30.0
    assert mat["materials"]["dark_input"] >= 30.0       # a dark hex input is lifted to L* 30
    assert set(reports["kinds"]) >= {"plaster", "stone", "sandstone", "brick", "roof_tiles", "painted_wood",
                                     "oiled_wood", "fabric", "velvet", "painted_metal", "cobblestones", "sand",
                                     "foliage", "glass"}
    assert all(v >= 30.0 for v in mat["worlds"].values())


def test_key_light_relight_convention(reports):
    k = reports["key_light"]
    assert k["exists"] and k["type"] == "SUN"
    assert k["authored_strength_obj"] == pytest.approx(2.5) and k["authored_strength_data"] == pytest.approx(2.5)
    # energy = authored x blackbody gain (colour max-normalised), the formula of vs_blender.relight
    assert k["energy"] == pytest.approx(2.5 * k["gain"], rel=1e-6) and k["gain"] >= 1.0
    assert max(k["color"]) == pytest.approx(1.0)
    assert not k["animated"]
    # local +Z of the sun points towards the light: Blender (x, y, z) = (X_tv, -Z_tv, Y_tv)
    d = k["direction_tv"]
    assert k["z_axis_world"] == pytest.approx([d[0], -d[2], d[1]], abs=1e-5)
    assert d[2] > 0 and d[0] < 0                # azimuth -35: from the camera side, on the left
    w = reports["world"]
    assert w["background_node"] and w["authored_strength"] == pytest.approx(w["strength"])
    assert not w["strength_animated"] and w["cloud_channels"] > 0


def test_loop_closes_exactly(reports):
    st = reports["state_closure"]
    assert st["ok"], st
    assert st["max_diff"] <= 1e-6 and st["animated_channels"] > 20
    assert reports["motion"]["moving_channels"] > 10
    r = reports["render_closure"]
    assert r["frame_b"] == LOOP_FRAMES
    assert r["max_abs"] <= 1.0 / 255.0 and r["changed_fraction"] == 0.0
    # and something actually moves in the image between frame 0 and mid-loop
    assert reports["render_motion"]["max_abs"] > 0.0


def test_animation_survives_reopen_without_toolkit(reports):
    ro = reports["reopen"]
    assert ro["loop_frames"] == LOOP_FRAMES and ro["frame_end"] == LOOP_FRAMES - 1
    assert ro["view_transform"] == "Standard"
    assert ro["shape_key_objects"] >= 5
    assert ro["closure"] <= 1e-6
    assert ro["mid_motion"] > 1e-3


def test_clouds_static_in_seam_band(reports):
    cs = reports["clouds_seam"]
    assert cs["seam"] == 0.0             # rays along the seam see static clouds
    assert cs["sky"] > 1.0 / 255.0       # elsewhere the clouds drift


def test_static_backdrop_loop(reports):
    st = reports["static_loop"]
    assert st["frame_end"] == 0 and st["closure"]["ok"] and st["closure"]["max_diff"] == 0.0


def test_checks_leave_no_state(reports):
    ro = reports["reopen"]
    assert not ro["preview_camera_left"] and not ro["scene_camera"]


def test_seam_damping_masks(reports):
    m = reports["masks"]
    assert m["moved_inside_box"] <= 1e-6
    assert m["moved_outside_box"] > 0.02
    assert m["seam_factor_on_seam"] == pytest.approx(0.0, abs=1e-9)
    assert m["seam_factor_far_above"] == pytest.approx(1.0)
    assert 0.5 < m["half_angle_deg"] < 2.0


def test_periodic_noise_in_blender(reports):
    pn = reports["periodic_noise"]
    assert pn["closure"] == 0.0 and pn["span"] > 0.2


def test_luminance_checks(reports):
    assert reports["dark_fraction_synthetic"] == pytest.approx(0.5)
    lum = reports["luminance_frame0"]
    assert lum["mean_lstar"] > 45.0
    assert reports["eevee"]["mean_lstar"] > 45.0        # materials and sky also compile and stay light in EEVEE


def test_colour_path_hex_to_png(reports):
    cp = reports["colour_path"]
    assert cp["top"] == pytest.approx(cp["top_expected"], abs=1.01 / 255)
    assert cp["bottom"] == pytest.approx(cp["bottom_expected"], abs=1.01 / 255)
    pal = reports["palette_all"]
    assert pal["ok"], pal["failures"]
    assert pal["worlds"] and min(pal["worlds"].values()) >= 30.0


def test_glb_round_trip(reports):
    g = reports["glb"]
    assert not g["fallback"] and g["mesh_count"] >= 1
    assert g["height"] == pytest.approx(1.5, abs=1e-4)
    assert g["height_decimated"] == pytest.approx(0.8, abs=1e-3)
    assert g["bottom_z"] == pytest.approx(g["floor_z"], abs=1e-4)
    assert all(s == pytest.approx([1.0, 1.0, 1.0]) for s in g["object_scale"])    # scale applied to the mesh
    assert g["palette_lstar"] and min(g["palette_lstar"]) >= 30.0                 # dark base colour lifted
    assert g["metallic"] <= 0.2 + 1e-6                                            # matte fix-up
    fb = reports["fallback"]
    assert fb["vs_fallback"] and fb["height"] == pytest.approx(1.2, abs=1e-4)


# ---------------------------------------------------------------------------------------------------------------
# Pure-Python tests of the periodic helpers (no Blender needed)
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def animation_module():
    spec = importlib.util.spec_from_file_location("vs_toolkit_animation",
                                                  BLENDER_DIR / "vs_blender" / "toolkit" / "animation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("period", [1, 7, 25, 250])
def test_periodic_noise_exact_period(animation_module, period):
    an = animation_module
    for seed in (0, 3, 11):
        assert an.periodic_noise(period, period, seed) == an.periodic_noise(0, period, seed)
        assert an.periodic_noise(period + 3, period, seed, radius=2.5) == an.periodic_noise(3, period, seed, radius=2.5)
        assert -1.0 <= an.periodic_noise(period / 3, period, seed) <= 1.0


def test_periodic_noise_varies_and_is_deterministic(animation_module):
    an = animation_module
    vals = [an.periodic_noise(f, 250, 5, radius=2.0) for f in range(250)]
    assert max(vals) - min(vals) > 0.5
    assert vals == [an.periodic_noise(f, 250, 5, radius=2.0) for f in range(250)]
    assert vals != [an.periodic_noise(f, 250, 6, radius=2.0) for f in range(250)]
    steps = [abs(a - b) for a, b in zip(vals, vals[1:])]
    assert max(steps) < 0.25                     # smooth: slow ambient motion


def test_periodic_sines_and_cycles(animation_module):
    an = animation_module
    terms = [(3, 1.0, 0.4), (7, 0.5, 1.1)]
    assert an.periodic_sines(250, 250, terms) == an.periodic_sines(0, 250, terms)
    assert an.cycles_per_loop(250, 100) == 2
    assert an.cycles_per_loop(250, 10_000) == 1


def test_seam_band_geometry(animation_module):
    an = animation_module
    cfg = load_config(use_local=False)
    h = cfg.hardware.tv.active_area_m[1]
    eye = (0.0, -2.35, 0.15)
    band = an.SeamBand(eye, (-0.83, 0.0, h / 2), (0.83, 0.0, h / 2), math.atan(60 / 3200), falloff=3.0)
    # any point on the ray from the eye through the seam line is frozen, well above / below moves freely
    for t in (2.0, 5.0, 40.0):
        p = tuple(e + (s - e) * t for e, s in zip(eye, (0.3, 0.0, h / 2)))
        assert band(p) == pytest.approx(0.0, abs=1e-9)
    assert band((0.0, 10.0, 8.0)) == 1.0 and band((0.0, 10.0, -3.0)) == 1.0
    mid = band((0.0, 10.0, eye[2] + (h / 2 - eye[2]) * (12.35 / 2.35) + 0.3))
    assert 0.0 < mid < 1.0
    box = an.BoxMask((0, 0, 0), (1, 1, 1), falloff_m=0.5)
    assert box((0.5, 0.5, 0.5)) == 0.0 and box((3, 3, 3)) == 1.0 and 0 < box((1.25, 0.5, 0.5)) < 1
    combined = an.resolve_mask([box, band])
    assert combined((0.5, 0.5, 0.5)) == 0.0
