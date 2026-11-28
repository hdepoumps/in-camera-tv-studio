"""Scene fanfa-arena-balcony: gallery mockup (scenes/check_scenes.py), Blender section, previews, and (with Blender)
a rebuild of scene.blend with a seamless-loop check (state and render) and a seam-band motion check.

The Blender tests build into a temporary copy of the scene folder (the committed scene.blend is never touched) and
are skipped when Blender is missing. Renders stay tiny (preview preset, reduced scale).
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from studio.config import load_config
from studio.image_io import read_image, srgb_to_linear, to_float

ROOT = Path(__file__).resolve().parents[1]
SCENE_ID = "fanfa-arena-balcony"
FOLDER = ROOT / "scenes" / SCENE_ID
BUILD_TIMEOUT_S = 900
SLOTS = {"railing-ornament", "lantern", "banner", "barrier-door"}


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_scenes_arena_balcony", ROOT / "scenes" / "check_scenes.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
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
    y = srgb_to_linear(rgb[..., :3]) @ np.array([0.2126, 0.7152, 0.0722])
    return 116.0 * np.cbrt(np.maximum(y, 216.0 / 24389.0)) - 16.0


# ---------------------------------------------------------------------------
# Mockup and scene.json
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def report(cfg):
    """check_scenes report of the committed scene.json (the checker validates its `blender` section too)."""
    return cs.check_scene(FOLDER / "scene.json", cfg, step_px=8.0)


def test_mockup_passes_checker(report):
    assert report.ok, [(i.path, i.message) for i in report.errors()]
    assert not report.warnings(), [(i.path, i.message) for i in report.warnings()]


def test_checker_validates_the_blender_section(cfg, scene, tmp_path):
    """The committed section passes; a broken one (loop length, unknown key, inverted range) is reported."""
    assert not [i for i in cs.validate_structure(scene, FOLDER) if i.path.startswith("blender")]
    bad = json.loads(json.dumps(scene))
    bad["blender"]["loop_frames"] = 0
    bad["blender"]["relight"]["azimuth_range_deg"] = [70, -70]
    bad["blender"]["typo"] = 1
    paths = {i.path for i in cs.validate_structure(bad) if i.level == "error"}
    assert {"blender.loop_frames", "blender.relight.azimuth_range_deg", "blender.typo"} <= paths, paths


def test_mockup_metrics(report):
    m = report.metrics
    assert m["camera_mean_lstar"] >= 55 and m["tv_mean_lstar"] >= 55
    assert m["camera_dark_fraction"] < 0.01 and m["tv_dark_fraction"] < 0.01
    assert m["content_y_max_m"] >= 0.467 + 1.0
    assert m["head_zone_std_lstar"] <= 12.0
    assert m["primitive_count"] <= 70
    assert m["ring_light_side"] == "left"
    assert any(v > 0.005 for v in m["slot_camera_share"].values())


def test_blender_section(scene):
    b = scene["blender"]
    assert b["blend"] == "scene.blend" and b["build"] == "build.py" and (FOLDER / b["build"]).is_file()
    assert b["loop_frames"] == 250 and b["fps"] == 25
    assert b["status"] in ("blockout", "draft", "final")
    r = b["relight"]
    assert r["key_light"] == "KEY_LIGHT" and r["world"] is True
    assert r["azimuth_range_deg"] == [-70, 70] and r["elevation_range_deg"] == [15, 60]
    assert r["color_temperature_range_k"] == [3800, 5800]
    # the authored key light lies inside the relight range
    x, y, z = scene["key_light"]["direction"]
    az, el = math.degrees(math.atan2(x, z)), math.degrees(math.asin(y / math.sqrt(x * x + y * y + z * z)))
    assert r["azimuth_range_deg"][0] <= az <= r["azimuth_range_deg"][1]
    assert r["elevation_range_deg"][0] <= el <= r["elevation_range_deg"][1]
    assert r["color_temperature_range_k"][0] <= scene["key_light"]["color_temperature_k"] <= \
        r["color_temperature_range_k"][1]


def test_pixal3d_slots(scene):
    slots = {o["id"]: o for _, o, _ in cs.walk_objects(scene["objects"]) if isinstance(o, dict)
             and o.get("type") == "gltf"}
    assert set(slots) == SLOTS
    for o in slots.values():
        assert o["fallback"] and o["target_height_m"] > 0
        brief = o["pixal3d"]["brief"]
        assert "three-quarter" in brief and "neutral" in brief and "single object" in brief


# ---------------------------------------------------------------------------
# Previews (rendered by BlenderEngine, committed)
# ---------------------------------------------------------------------------

def test_previews_exist_and_are_light(scene):
    prev = to_float(read_image(FOLDER / scene["blender"]["preview"]))
    assert prev.shape[:2] == (1920, 1080)
    L = _lstar(prev)
    assert (L < 30.0).mean() < 0.01
    assert L.mean() >= 55.0
    tv = to_float(read_image(FOLDER / "tv_preview.png"))
    assert tv.shape[1] / tv.shape[0] == pytest.approx(16 / 9, rel=0.01)
    assert (_lstar(tv) < 30.0).mean() < 0.01


def test_build_script_is_english_and_self_contained():
    text = (FOLDER / "build.py").read_text(encoding="utf-8")
    assert "import studio" not in text and "from studio" not in text      # Blender's Python cannot import studio
    assert "KEY_LIGHT" in text or "key_light(" in text


# ---------------------------------------------------------------------------
# Blender (skipped when missing)
# ---------------------------------------------------------------------------

def _blender() -> str | None:
    exe = load_config().render.blender.executable        # the local override holds the path on this machine
    if Path(exe).is_file():
        return exe
    return shutil.which(exe)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Rebuild scene.blend from build.py into a temporary copy of the scene folder; returns (folder, report)."""
    exe = _blender()
    if exe is None:
        pytest.skip("Blender not found (set render.blender.executable in config/local.yaml)")
    root = tmp_path_factory.mktemp("arena_balcony")
    scenes = root / "scenes"
    folder = scenes / SCENE_ID
    folder.mkdir(parents=True)
    for name in ("scene.json", "build.py"):
        shutil.copy2(FOLDER / name, folder / name)
    if (FOLDER / "models").is_dir():
        shutil.copytree(FOLDER / "models", folder / "models")
    rep_path = root / "report.json"
    cmd = [exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(FOLDER / "build.py"), "--",
           "--out", str(folder / "scene.blend"), "--report", str(rep_path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", cwd=str(ROOT))
    try:
        out, _ = proc.communicate(timeout=BUILD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()                                       # our own process only
        out, _ = proc.communicate()
        pytest.fail(f"Blender build timed out after {BUILD_TIMEOUT_S} s:\n{(out or '')[-3000:]}")
    if proc.returncode != 0:
        pytest.fail(f"Blender build failed ({proc.returncode}):\n{(out or '')[-4000:]}")
    return scenes, json.loads(rep_path.read_text(encoding="utf-8"))


def test_build_report(built, scene):
    _, rep = built
    assert rep["loop_frames"] == 250 and rep["fps"] == 25
    assert rep["state_closure"]["ok"] and rep["state_closure"]["max_diff"] <= 1e-5
    assert rep["state_closure"]["animated_channels"] > 50          # pennants, banners, flags, trees, clouds, birds
    assert rep["motion"]["moving_channels"] > 50
    assert not rep["materials"]["failures"], rep["materials"]["failures"]
    k = rep["key_light"]
    assert k["type"] == "SUN" and not k["animated"]
    assert np.degrees(np.arccos(np.clip(np.dot(k["direction_tv"], scene["key_light"]["direction"]), -1, 1))) < 1.0
    assert k["temperature_k"] == scene["key_light"]["color_temperature_k"]
    assert {"SKY_FILL", "SAND_BOUNCE"} <= set(rep["ambient_lights"])
    e = rep["elevations_deg"]
    seam = math.degrees(math.atan2(0.467 - 0.153, 2.35))
    assert e["roof_ridge"] < seam - 3.0                              # the seam band is plain sky
    assert -8.0 < e["far_barrier_top"] < e["tiers_top"] < e["gallery_band_top"] < e["roof_ridge"]


def test_loop_closure_and_seam_band(built, tmp_path):
    from studio.geometry.calculator import pose_from_assumptions
    from studio.geometry.seam import compute_seam
    from studio.render import window as win
    from studio.render.blender import BlenderEngine
    from studio.render.loops import check_loop_closure, check_seam_motion

    scenes, _ = built
    cfg = load_config(overrides={"scenes": {"folder": str(scenes)}})
    cam, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    eng = BlenderEngine(cfg)
    frames = [0, 1, 2, 3, 250]
    r = eng.render_window_sequence(SCENE_ID, cam, pose, frames=frames, preset="preview", out_folder=tmp_path,
                                   margin_px=0, scale=0.2)
    views = []
    for i in range(len(frames)):
        rgb, _ = eng.load_window_frame(r, i)
        views.append(win.camera_view_from_window(rgb, r.window, cam, pose, cfg))
    closure = check_loop_closure([views[0]], cfg, closing_frame=views[-1])
    assert closure.ok, closure.as_dict()
    motion = check_seam_motion(views[:4], compute_seam(cam, pose, cfg), cfg).as_dict(with_pairs=True)
    consecutive_motion = motion["per_pair_motion"][:-1]               # the last pair is the artificial 3 -> 0 wrap
    consecutive_luma = motion["per_pair_luma"][:-1]
    assert max(consecutive_motion) <= cfg.animation.seam_max_motion_px_per_frame, motion
    assert max(consecutive_luma) <= cfg.animation.seam_max_luma_change_per_frame, motion
    assert (_lstar(views[0]) < 30.0).mean() < 0.01
