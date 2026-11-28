"""Scene `cartes-hemicycle-gallery`: gallery mockup (scenes/check_scenes.py), Blender section, previews, and the
Blender scene itself (build reproducibility, seamless loop, relight convention, seam calm).

The Blender tests run the real Blender (path from config/local.yaml) and are skipped when it is missing. Renders
are tiny (preview preset, about 5 % of the window) so the suite stays fast. Only the Blender processes started here
are ever stopped (by their own Popen object / BlenderEngine's guard), never by name.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from studio.config import load_config
from studio.geometry.calculator import pose_from_assumptions
from studio.image_io import read_image, srgb_to_linear, to_float

ROOT = Path(__file__).resolve().parents[1]
SCENE_ID = "cartes-hemicycle-gallery"
FOLDER = ROOT / "scenes" / SCENE_ID
BLENDER_DIR = ROOT / "blender"
BLENDER_KEYS = {"blend", "build", "loop_frames", "fps", "relight", "preview", "status"}
RELIGHT_KEYS = {"key_light", "world", "azimuth_range_deg", "elevation_range_deg", "color_temperature_range_k"}
TIMEOUT_S = 900
FRAME_DIFF_TOL = 2.0 / 255.0       # EEVEE frame N vs frame 0 (same state; TAA is deterministic)


def _load_checker():
    if "check_scenes" in sys.modules:        # already loaded by another test module
        return sys.modules["check_scenes"]
    spec = importlib.util.spec_from_file_location("check_scenes", ROOT / "scenes" / "check_scenes.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_scenes"] = mod        # needed before exec: dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


cs = _load_checker()


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def scene():
    return json.loads((FOLDER / "scene.json").read_text(encoding="utf-8"))


def _lstar(rgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    return np.where(y > 216.0 / 24389.0, 116.0 * np.cbrt(y) - 16.0, 24389.0 / 27.0 * y)


# ---------------------------------------------------------------------------
# Gallery mockup and Blender section (no Blender needed)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def report(cfg):
    """check_scenes report of the committed scene.json (the checker validates its `blender` section too)."""
    return cs.check_scene(FOLDER / "scene.json", cfg, step_px=8.0)


def test_mockup_passes_the_checker(report):
    assert report.ok, [(i.path, i.message) for i in report.errors()]
    assert not report.warnings(), [(i.path, i.message) for i in report.warnings()]
    m = report.metrics
    assert m["camera_mean_lstar"] >= 55 and m["tv_mean_lstar"] >= 55
    assert m["camera_dark_fraction"] < 0.01 and m["tv_dark_fraction"] < 0.01
    assert m["band_image_fraction"] > 0.2 and m["band_min_lstar"] >= 35
    assert m["content_y_max_m"] >= 0.467 + 1.0
    assert any(v > 0.005 for v in m["slot_camera_share"].values())


def test_mockup_content(scene):
    assert scene["id"] == FOLDER.name and scene["brand"] == "cartes"
    assert scene["translations"]["fr"]["name"] and scene["translations"]["fr"]["description"]
    assert scene["constraints"]["min_lstar"] >= 35
    assert 3200 <= scene["key_light"]["color_temperature_k"] <= 5600
    slots = [o for _, o, _ in cs.walk_objects(scene["objects"]) if isinstance(o, dict) and o.get("type") == "gltf"]
    assert {o["id"] for o in slots} >= {"seat", "pendant-lamp", "gallery-railing"}
    for o in slots:
        brief = o["pixal3d"]["brief"]
        assert o["fallback"] and o["target_height_m"] > 0 and "neutral" in brief
        assert "three-quarter" in brief or "straight front view" in brief   # single-view or multi-view source
    assert len(cs.flatten_shapes(scene["objects"])) <= 70
    names = " ".join(f"{o.get('id', '')} {o.get('name', '')}" for _, o, _ in cs.walk_objects(scene["objects"])
                     if isinstance(o, dict)).lower()
    for word in ("flag", "emblem", "logo", "party", "text"):     # neutral: no flags, emblems, slogans
        assert word not in names, word
    assert not [o for _, o, _ in cs.walk_objects(scene["objects"]) if isinstance(o, dict) and o.get("type") == "text"]


def test_blender_section(cfg, scene):
    b = scene["blender"]
    assert set(b) <= BLENDER_KEYS and set(b["relight"]) <= RELIGHT_KEYS
    assert b["blend"] == "scene.blend" and b["build"] == "build.py" and b["preview"] == "preview.png"
    assert (FOLDER / b["build"]).is_file() and (FOLDER / b["blend"]).is_file() and (FOLDER / b["preview"]).is_file()
    assert isinstance(b["loop_frames"], int) and b["loop_frames"] > 1
    assert b["fps"] == cfg.hardware.camera.fps
    assert b["status"] in ("blockout", "draft", "final")
    r = b["relight"]
    assert r["key_light"] == "KEY_LIGHT" and r["world"] is True
    # the authored key light (scene key_light) lies inside the allowed relight ranges
    x, y, z = scene["key_light"]["direction"]
    az, el = math.degrees(math.atan2(x, z)), math.degrees(math.asin(y / math.sqrt(x * x + y * y + z * z)))
    assert r["azimuth_range_deg"][0] <= az <= r["azimuth_range_deg"][1]
    assert r["elevation_range_deg"][0] <= el <= r["elevation_range_deg"][1]
    assert -90 <= r["azimuth_range_deg"][0] < r["azimuth_range_deg"][1] <= 90       # light from the camera side
    assert 0 < r["elevation_range_deg"][0] < r["elevation_range_deg"][1] < 90       # from above (glass roof)
    lo, hi = r["color_temperature_range_k"]
    assert lo <= scene["key_light"]["color_temperature_k"] <= hi


def test_build_script_is_clean():
    src = (FOLDER / "build.py").read_text(encoding="utf-8")
    ast.parse(src)
    for forbidden in ("C:\\Users", "C:/Users", "D:\\", "D:/", "taskkill", "pkill"):
        assert forbidden not in src, forbidden
    assert "KEY_LIGHT" in src or "key_light(" in src
    assert not (FOLDER / "scene.blend1").exists()
    for text in (FOLDER / "NOTES.md").read_text(encoding="utf-8"), json.dumps(json.loads(
            (FOLDER / "scene.json").read_text(encoding="utf-8"))):
        for forbidden in ("C:\\Users", "C:/Users", "D:\\AI"):
            assert forbidden not in text


@pytest.mark.parametrize("name, shape", [("preview.png", (1920, 1080)), ("tv_preview.png", (1080, 1920))])
def test_previews(cfg, name, shape):
    """Previews rendered by BlenderEngine (camera view and TV view): no dark area (TV reflections)."""
    img = to_float(read_image(FOLDER / name))
    assert img.shape[:2] == shape
    L = _lstar(img)
    assert (L < cfg.scenes.min_lstar).mean() < cfg.scenes.max_dark_fraction
    assert L.mean() >= cfg.scenes.min_mean_lstar


def test_preview_composition(cfg):
    """Seam band and caption area of the camera preview: calm, light, no edge across the seam."""
    img = to_float(read_image(FOLDER / "preview.png"))
    L = _lstar(img)
    camera, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    K = np.asarray(camera.K)
    C = pose.camera_center_tv()
    h_tv = cfg.hardware.tv.active_area_m[1]
    seam = int(round(K[1, 2] - K[1, 1] * (h_tv / 2 - C[1]) / C[2]))
    band = int(cfg.animation.seam_calm_band_px)
    above, below = L[seam - band:seam].mean(axis=0), L[seam:seam + band].mean(axis=0)
    assert np.percentile(np.abs(above - below), 95) < 5.0
    assert L[seam - band:seam + band].std() < 6.0                  # a plain surface carries the seam
    assert L[seam - band:seam + band].min() > 45.0


# ---------------------------------------------------------------------------
# Blender
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def blender_cfg():
    c = load_config()            # the local override holds the Blender path on this machine
    from studio.render.blender import find_blender
    if find_blender(c) is None:
        pytest.skip(f"Blender not found ({c.render.blender.executable})")
    return c


def _run_blender(exe: str, args: list[str], log: Path) -> None:
    """Run Blender headless; on timeout stop only this process (never by name)."""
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


REPORT_SCRIPT = r'''
import json, sys
sys.path.insert(0, BLENDER_DIR)
import bpy
from vs_blender.toolkit import checks, scene_io, KEY_LIGHT_NAME, AUTHORED_STRENGTH, WORLD_BACKGROUND_NODE
from vs_blender.toolkit.animation import iter_fcurves
sc = bpy.context.scene
n = int(sc["vs_loop_frames"])
scene_io._CURRENT = scene_io.frame_from_config({"loop_frames": n})
key = bpy.data.objects.get(KEY_LIGHT_NAME)
world = sc.world
def animated(idb):
    return [fc.data_path for fc in iter_fcurves(idb)]
rep = {
    "objects": sorted(o.name for o in bpy.data.objects),
    "loop_frames": n, "frame_start": sc.frame_start, "frame_end": sc.frame_end, "fps": sc.render.fps / sc.render.fps_base,
    "view_transform": sc.view_settings.view_transform,
    "closure": checks.state_closure(0, n),
    "amplitude": checks.motion_amplitude(),
    "palette": checks.material_palette_report(),
    "key": None if key is None else {"type": key.data.type, "authored_strength": key.get(AUTHORED_STRENGTH),
            "direction_tv": list(key.get("authored_direction_tv", [])), "animated": animated(key) + animated(key.data)},
    "world": {"authored_strength": world.get(AUTHORED_STRENGTH), "has_bg": WORLD_BACKGROUND_NODE in world.node_tree.nodes,
              "color_linked": world.node_tree.nodes[WORLD_BACKGROUND_NODE].inputs["Color"].is_linked,
              "animated": animated(world) + animated(world.node_tree)},
    "fallbacks": sorted(o.name for o in bpy.data.objects if o.get("vs_fallback")),
    "workspaces": sorted(w.name for w in bpy.data.workspaces),
}
bpy.ops.wm.save_as_mainfile(filepath=RAW, compress=False, copy=True)
raw = open(RAW, "rb").read()
rep["machine_paths"] = [k.decode() for k in (b"C:\\Users", b"C:/Users") if k in raw]
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(rep, f)
'''


def _report(exe: str, blend: Path, tmp: Path, name: str) -> dict:
    out = tmp / f"{name}.json"
    script = tmp / f"{name}_report.py"
    raw = tmp / f"{name}_raw.blend"
    script.write_text(f"BLENDER_DIR = {str(BLENDER_DIR)!r}\nOUT = {str(out)!r}\nRAW = {str(raw)!r}\n" + REPORT_SCRIPT,
                      encoding="utf-8")
    _run_blender(exe, [str(blend), "--python", str(script)], tmp / f"{name}.log")
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def blender_reports(blender_cfg, tmp_path_factory):
    """Reports of the committed scene.blend and of a fresh build of build.py (with the committed config)."""
    from studio.render.blender import find_blender
    exe = find_blender(blender_cfg)
    tmp = tmp_path_factory.mktemp("hemicycle_blender")
    cfg_json = tmp / "cfg.json"
    cfg_json.write_text(load_config(use_local=False).model_dump_json(), encoding="utf-8")
    fresh = tmp / "fresh.blend"
    _run_blender(exe, ["--python", str(FOLDER / "build.py"), "--", "--config", str(cfg_json), "--out", str(fresh)],
                 tmp / "build.log")
    assert fresh.is_file() and not (tmp / "fresh.blend1").exists()
    return _report(exe, FOLDER / "scene.blend", tmp, "committed"), _report(exe, fresh, tmp, "fresh")


def test_blend_matches_build_script(blender_reports, scene):
    committed, fresh = blender_reports
    assert committed["objects"] == fresh["objects"]
    assert committed["closure"]["animated_channels"] == fresh["closure"]["animated_channels"]
    assert committed["loop_frames"] == scene["blender"]["loop_frames"]
    assert committed["frame_start"] == 0 and committed["frame_end"] == scene["blender"]["loop_frames"] - 1
    assert committed["fps"] == scene["blender"]["fps"]
    assert committed["view_transform"] == "Standard"
    assert committed["machine_paths"] == [] and fresh["machine_paths"] == []   # public repository


def test_studio_build_path(blender_cfg, tmp_path, blender_reports):
    """BlenderEngine.ensure_blend (vs_blender/job.py build mode, no config in the job) rebuilds the same scene from a
    copy of the folder without scene.blend: 250-frame loop from scene.json, same objects."""
    import shutil
    from studio.render.blender import BlenderEngine, find_blender

    scenes = tmp_path / "scenes"
    (scenes / SCENE_ID).mkdir(parents=True)
    for name in ("scene.json", "build.py"):
        shutil.copy2(FOLDER / name, scenes / SCENE_ID / name)
    if (FOLDER / "models").is_dir():   # Pixal3D props referenced by the gltf slots
        shutil.copytree(FOLDER / "models", scenes / SCENE_ID / "models")
    cfg = blender_cfg.model_copy(update={"scenes": blender_cfg.scenes.model_copy(update={"folder": str(scenes)})})
    blend = BlenderEngine(cfg).ensure_blend(SCENE_ID, tmp_path / "logs")
    assert blend is not None and blend.is_file()
    rep = _report(find_blender(blender_cfg), blend, tmp_path, "studio")
    committed, _ = blender_reports
    assert rep["objects"] == committed["objects"] and rep["loop_frames"] == committed["loop_frames"]
    assert rep["closure"]["ok"] and rep["machine_paths"] == []


def test_seamless_loop_state(blender_reports):
    committed, _ = blender_reports
    c = committed["closure"]
    assert c["ok"] and c["max_diff"] <= 1e-5
    assert c["animated_channels"] > 20                       # lamps, curtains, dust, daylight
    assert committed["amplitude"]["moving_channels"] > 20


def test_relight_convention_and_palette(blender_reports):
    committed, _ = blender_reports
    key, world = committed["key"], committed["world"]
    assert key is not None and key["type"] == "SUN" and key["authored_strength"] > 0
    assert len(key["direction_tv"]) == 3 and not key["animated"]
    assert world["has_bg"] and world["authored_strength"] > 0 and not world["animated"]
    assert not world["color_linked"]          # plain colour: the relight's tint path is not needed
    assert committed["palette"]["ok"], committed["palette"]["failures"]
    assert committed["fallbacks"] == []       # the props are procedural until Pixal3D models exist


def test_render_loop_closure_and_seam_calm(blender_cfg, scene, tmp_path):
    """Tiny EEVEE renders through BlenderEngine: frame N equals frame 0, the scene does change within the loop,
    and the seam band stays calm between consecutive frames (wrap included)."""
    from studio.render import window as win
    from studio.render.blender import BlenderEngine
    from studio.render.loops import check_seam_motion

    n = scene["blender"]["loop_frames"]
    camera, pose = pose_from_assumptions(blender_cfg.setup_assumptions, blender_cfg)
    eng = BlenderEngine(blender_cfg)
    frames = [0, 1, 25, 150, n - 1, n]
    r = eng.render_window_sequence(SCENE_ID, camera, pose, frames=frames, preset="preview", out_folder=tmp_path,
                                   margin_px=0, scale=0.06, timeout_s=TIMEOUT_S)
    wins = [eng.load_window_frame(r, k)[0] for k in range(len(frames))]
    f = dict(zip(frames, wins))
    assert np.abs(f[0] - f[n]).max() <= FRAME_DIFF_TOL
    assert np.abs(f[25] - f[150]).mean() > 1e-4               # daylight drift: the loop is alive
    cams = {k: np.clip(win.camera_view_from_window(v, r.window, camera, pose, blender_cfg), 0, 1) for k, v in f.items()}
    K = np.asarray(camera.K)
    C = pose.camera_center_tv()
    seam = K[1, 2] - K[1, 1] * (blender_cfg.hardware.tv.active_area_m[1] / 2 - C[1]) / C[2]
    for a, b in ((0, 1), (n - 1, n)):
        rep = check_seam_motion([cams[a], cams[b]], float(seam), blender_cfg)
        assert rep.ok, (a, b, rep)
    L = _lstar(cams[0])
    assert (L < blender_cfg.scenes.min_lstar).mean() < blender_cfg.scenes.max_dark_fraction
