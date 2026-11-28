"""Tests of studio.render.blender (BlenderEngine, OpenEXR reader) and of the Blender-side relight.

Most tests run a Python stand-in for Blender (same command line, same job file, outputs rendered with the planar
reference into the window), so the engine logic (job, process, log, progress, timeout, build, outputs, views) is
tested without Blender. The relight / build test runs the real Blender (skipped when it is missing).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import Config, RelightParams
from studio.geometry.calculator import pose_from_assumptions
from studio.image_io import srgb_to_linear
from studio.render.blender import (TEXT_FAILED, TEXT_NO_BLEND, TEXT_NO_SECTION, TEXT_NOT_FOUND, TEXT_TIMEOUT,
                                   TEXT_UNKNOWN_PRESET, BlenderEngine, BlenderError, find_blender, read_exr,
                                   read_position_exr, write_exr)
from studio.render.planar import render_planar_scene

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_render_window import SMALL_CAMERA, SMALL_TV, camera_and_pose, scene_with_planes, smooth_mask  # noqa: E402
from vs_blender.relight import blackbody_rgb, light_color_and_gain  # noqa: E402

FAKE_BLENDER = r'''
"""Stand-in for Blender: same command line and job file; renders the planar scene of scene.json into the window."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, {root!r})
args = sys.argv[1:]
job = json.loads(Path(args[args.index("--") + 1]).read_text(encoding="utf-8"))
behaviour = os.environ.get("VS_FAKE_BLENDER", "render")
print("fake blender", " ".join(args[:4]), flush=True)
if behaviour == "sleep":
    time.sleep(120)
if behaviour == "fail":
    print("Traceback (most recent call last): boom", flush=True)
    sys.exit(1)
if job["mode"] == "build":
    Path(job["blend"]).write_bytes(b"BLENDER fake")
    Path(job["result_path"]).write_text(json.dumps({{"mode": "build", "blend": job["blend"]}}), encoding="utf-8")
    sys.exit(0)
import numpy as np
from studio.config import load_config
from studio.contracts import WindowGeometry
from studio.geometry.pose import pose_from_rt
from studio.image_io import write_image
from studio.render.blender import write_exr
from studio.render.window import render_planar_window
tv = job["tv"]
cfg = load_config(use_local=False, overrides={{"hardware": {{"tv": {{"resolution_px": tv["resolution_px"],
                                                              "active_area_m": tv["active_area_m"]}}}}}})
folder = Path(job["scene_folder"])
scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
C = np.asarray(job["eye_tv"])
R = np.diag([1.0, -1.0, -1.0])
pose = pose_from_rt(R, -R @ C)
g = WindowGeometry(**job["window"])
out = Path(job["output_folder"])
frames = job["frames"]
for k, i in enumerate(frames):
    rgb, pos = render_planar_window(scene, pose, g, cfg, folder=folder, size=tuple(job["render_size"]))
    write_image(out / f"frame_{{i:05d}}.png", np.clip(np.rint(rgb * 65535), 0, 65535).astype(np.uint16))
    write_exr(out / f"frame_{{i:05d}}_position.exr", {{"X": pos[..., 0], "Y": pos[..., 1], "Z": pos[..., 2]}})
    print("VS_PROGRESS " + json.dumps({{"done": k + 1, "total": len(frames), "index": i, "seconds": 0.0}}), flush=True)
Path(job["result_path"]).write_text(json.dumps({{"mode": "render", "frames": frames}}), encoding="utf-8")
'''


@pytest.fixture(scope="module")
def small_cfg() -> Config:
    return load_config(use_local=False, overrides={"hardware": {"tv": {"resolution_px": list(SMALL_TV)},
                                                                "camera": {"resolution_px": list(SMALL_CAMERA)}}})


@pytest.fixture()
def fake(tmp_path, small_cfg):
    """A scenes folder with a planar scene that has a Blender section, and an engine running the stand-in."""
    script = tmp_path / "fake_blender.py"
    script.write_text(FAKE_BLENDER.format(root=str(ROOT)), encoding="utf-8")
    scenes = tmp_path / "scenes"
    (scenes / "planes").mkdir(parents=True)
    scene = scene_with_planes()
    scene["blender"] = {"blend": "scene.blend", "build": "build.py", "loop_frames": 2, "fps": 25,
                        "relight": {"key_light": "KEY_LIGHT", "world": True}}
    (scenes / "planes" / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    (scenes / "planes" / "build.py").write_text("# built by the stand-in\n", encoding="utf-8")
    (scenes / "static").mkdir()
    (scenes / "static" / "scene.json").write_text(json.dumps({"id": "static", "objects": []}), encoding="utf-8")
    (scenes / "noblend").mkdir()
    (scenes / "noblend" / "scene.json").write_text(json.dumps({"blender": {"blend": "x.blend"}}), encoding="utf-8")
    cfg = small_cfg.model_copy(update={
        "scenes": small_cfg.scenes.model_copy(update={"folder": str(scenes)}),
        "animation": small_cfg.animation.model_copy(update={"backdrops_folder": str(tmp_path / "backdrops")})})
    progress = []
    eng = BlenderEngine(cfg, command=[sys.executable, str(script)], on_progress=lambda d, t: progress.append((d, t)))
    return dict(cfg=cfg, engine=eng, scenes=scenes, scene=scene, progress=progress, tmp=tmp_path)


# ---------------------------------------------------------------------------
# OpenEXR reader
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("compression", ["NONE", "RLE", "ZIPS", "ZIP"])
@pytest.mark.parametrize("pixel", ["FLOAT", "HALF"])
def test_exr_round_trip(tmp_path, compression, pixel):
    """write_exr / read_exr (the OpenCV 5.1 wheel has no OpenEXR codec). Blender-written files are read by the
    Blender tests (tests/test_blender_cameras.py)."""
    rng = np.random.default_rng(1)
    img = rng.normal(0, 3, (37, 29, 3)).astype(np.float32)       # 37 rows: a partial 16-row ZIP block
    img[5:9] = 1.5                                               # runs for RLE
    path = tmp_path / f"t_{compression}_{pixel}.exr"
    write_exr(path, {"X": img[..., 0], "Y": img[..., 1], "Z": img[..., 2]}, pixel, compression)
    ch = read_exr(path)
    assert sorted(ch) == ["X", "Y", "Z"]
    ref = img if pixel == "FLOAT" else img.astype(np.float16).astype(np.float32)
    assert np.array_equal(read_position_exr(path), ref)
    data = path.read_bytes()
    assert data[:4] == bytes([0x76, 0x2F, 0x31, 0x01])
    smooth = np.full((37, 29), 0.25, np.float32)
    write_exr(tmp_path / "s.exr", {"Y": smooth}, pixel, compression)
    assert np.array_equal(read_exr(tmp_path / "s.exr")["Y"], smooth.astype(np.float16).astype(np.float32)
                          if pixel == "HALF" else smooth)
    if compression != "NONE":       # a constant image is really compressed (not stored raw)
        assert (tmp_path / "s.exr").stat().st_size < smooth.size * (4 if pixel == "FLOAT" else 2)


def test_position_channel_names(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_exr(tmp_path / "p.exr", {"ViewLayer.Position.X": a, "ViewLayer.Position.Y": a + 1,
                                   "ViewLayer.Position.Z": a + 2})
    assert np.array_equal(read_position_exr(tmp_path / "p.exr")[..., 2], a + 2)
    write_exr(tmp_path / "c.exr", {"R": a, "G": a, "B": a})
    assert read_position_exr(tmp_path / "c.exr").shape == (3, 4, 3)
    write_exr(tmp_path / "n.exr", {"A": a})
    with pytest.raises(ValueError):
        read_position_exr(tmp_path / "n.exr")


def test_read_exr_rejects_other_files(tmp_path):
    p = tmp_path / "x.exr"
    p.write_bytes(b"not an exr file at all")
    with pytest.raises(ValueError):
        read_exr(p)


# ---------------------------------------------------------------------------
# Engine with the stand-in
# ---------------------------------------------------------------------------

def test_sequence_job_outputs_and_build(fake):
    eng, cfg = fake["engine"], fake["cfg"]
    camera, pose = camera_and_pose(cfg, rotation=(0.01, -0.02, 0.0))
    relight = RelightParams(key_direction_tv=[0.3, 0.5, 0.8], key_color_temperature_k=4200, key_intensity=1.3)
    out = fake["tmp"] / "out"
    r = eng.render_window_sequence("planes", camera, pose, preset="draft", relight=relight, out_folder=out,
                                   margin_px=5)
    assert (fake["scenes"] / "planes" / "scene.blend").exists(), "the missing .blend is built first"
    assert r.frames == 2 and len(r.color_paths) == 2 and len(r.position_paths) == 2
    assert r.fps == 25 and r.preset == "draft" and r.relight == relight and r.pose == pose
    assert r.render_seconds > 0
    assert fake["progress"][-1] == (2, 2)
    job = json.loads((out / "job.json").read_text(encoding="utf-8"))
    assert job["frames"] == [0, 1] and job["window"] == r.window.model_dump()
    assert job["eye_tv"] == pytest.approx(pose.camera_center_tv().tolist())
    assert job["preset"]["engine"] == cfg.render.blender.presets["draft"]["engine"]
    assert job["relight"]["key_intensity"] == 1.3 and job["relight_section"]["key_light"] == "KEY_LIGHT"
    assert job["device"] == cfg.render.blender.device and not job["clear_scene"]
    log = (out / "blender.log").read_text(encoding="utf-8")
    assert "fake blender" in log and "VS_PROGRESS" in log and "--python-exit-code" in log
    assert json.loads((out / "sequence.json").read_text(encoding="utf-8"))["frames"] == 2
    rgb, pos = eng.load_window_frame(r, 1)
    assert rgb.shape == (r.window.height, r.window.width, 3) and pos.shape == rgb.shape
    # A second render reuses the .blend.
    mtime = (fake["scenes"] / "planes" / "scene.blend").stat().st_mtime_ns
    eng.render_window_sequence("planes", camera, pose, frames=[1], out_folder=fake["tmp"] / "out2", margin_px=5)
    assert (fake["scenes"] / "planes" / "scene.blend").stat().st_mtime_ns == mtime


def test_scaled_preset_render_size(fake):
    eng, cfg = fake["engine"], fake["cfg"]
    camera, pose = camera_and_pose(cfg)
    r = eng.render_window_sequence("planes", camera, pose, frames=[0], preset="preview",
                                   out_folder=fake["tmp"] / "prev", margin_px=0)
    job = json.loads((fake["tmp"] / "prev" / "job.json").read_text(encoding="utf-8"))
    s = cfg.render.blender.presets["preview"]["scale"]
    assert job["render_size"] == [round(r.window.width * s), round(r.window.height * s)]
    rgb, _ = eng.load_window_frame(r, 0)
    assert rgb.shape[:2] == (job["render_size"][1], job["render_size"][0])


def test_render_protocol_views_match_planar(fake):
    """render() (RenderEngine protocol): one window render serves both views, equal to the planar views."""
    eng, cfg = fake["engine"], fake["cfg"]
    camera, pose = camera_and_pose(cfg, rotation=(0.015, -0.02, 0.01))
    scene = fake["scene"]
    m = 4
    rgb_tv, depth_tv = asyncio.run(eng.render("planes", "tv", camera, pose, margin_px=m))
    ref_tv, ref_depth_tv = render_planar_scene(scene, camera, pose, "tv", cfg, margin_px=m)
    assert rgb_tv.shape == ref_tv.shape
    assert np.abs(rgb_tv - ref_tv).max() < 1 / 65535 + 1e-4          # 16-bit PNG quantisation
    fg = ref_depth_tv < cfg.render.infinite_depth_m
    assert np.abs(depth_tv[fg] - ref_depth_tv[fg]).max() < 1e-3
    n_runs = len(fake["progress"])
    rgb_cam, depth_cam = asyncio.run(eng.render("planes", "camera", camera, pose, margin_px=m))
    assert len(fake["progress"]) == n_runs, "the camera view reuses the cached window render"
    ref_cam, ref_depth = render_planar_scene(scene, camera, pose, "camera", cfg)
    mask = smooth_mask(ref_cam, ref_depth)
    assert np.abs(rgb_cam - ref_cam)[mask].mean() < 1 / 255
    rel = np.abs(depth_cam - ref_depth)[mask] / ref_depth[mask]
    assert np.median(rel) < 1e-3


def test_timeout_kills_own_process(fake, monkeypatch):
    monkeypatch.setenv("VS_FAKE_BLENDER", "sleep")
    eng, cfg = fake["engine"], fake["cfg"]
    (fake["scenes"] / "planes" / "scene.blend").write_bytes(b"x")
    camera, pose = camera_and_pose(cfg)
    t0 = time.monotonic()
    with pytest.raises(BlenderError) as e:
        eng.render_window_sequence("planes", camera, pose, frames=[0], out_folder=fake["tmp"] / "t",
                                   margin_px=0, timeout_s=3)
    assert e.value.text in (TEXT_TIMEOUT,)
    assert time.monotonic() - t0 < 30, "the stand-in (and the interpreter the venv launcher started) was stopped"
    log = next((fake["tmp"] / "t").glob("blender*.log")).read_text(encoding="utf-8")
    assert "killed" in log


def test_failure_is_reported(fake, monkeypatch):
    monkeypatch.setenv("VS_FAKE_BLENDER", "fail")
    eng, cfg = fake["engine"], fake["cfg"]
    (fake["scenes"] / "planes" / "scene.blend").write_bytes(b"x")
    camera, pose = camera_and_pose(cfg)
    with pytest.raises(BlenderError) as e:
        eng.render_window_sequence("planes", camera, pose, frames=[0], out_folder=fake["tmp"] / "f", margin_px=0)
    assert e.value.text == TEXT_FAILED and e.value.params["code"] == 1


def test_scene_errors(fake):
    eng, cfg = fake["engine"], fake["cfg"]
    camera, pose = camera_and_pose(cfg)
    with pytest.raises(BlenderError) as e:
        eng.render_window_sequence("static", camera, pose)
    assert e.value.text == TEXT_NO_SECTION
    with pytest.raises(BlenderError) as e:
        eng.render_window_sequence("noblend", camera, pose, out_folder=fake["tmp"] / "nb")
    assert e.value.text == TEXT_NO_BLEND
    with pytest.raises(BlenderError) as e:
        eng.render_window_sequence("planes", camera, pose, preset="nope")
    assert e.value.text == TEXT_UNKNOWN_PRESET
    with pytest.raises(BlenderError):
        eng.scene_section("missing-scene")


def test_missing_executable(small_cfg):
    cfg = small_cfg.model_copy(update={"render": small_cfg.render.model_copy(update={
        "blender": small_cfg.render.blender.model_copy(update={"executable": "no-such-blender-exe-xyz"})})})
    assert find_blender(cfg) is None
    eng = BlenderEngine(cfg)
    assert not eng.available()
    with pytest.raises(BlenderError) as e:
        eng._command()
    assert e.value.text == TEXT_NOT_FOUND
    assert e.value.translated("fr") != str(e.value)


def test_errors_are_translated():
    e = BlenderError(TEXT_TIMEOUT, seconds="5")
    assert "5" in e.translated("fr") and e.translated("fr") != str(e)


def test_default_folders_stay_out_of_the_project(fake):
    """Renders without out_folder go to animation.backdrops_folder (here a temporary folder)."""
    eng, cfg = fake["engine"], fake["cfg"]
    camera, pose = camera_and_pose(cfg)
    r = eng.render_window_sequence("planes", camera, pose, frames=[0], margin_px=0)
    assert Path(r.folder).is_relative_to(fake["tmp"] / "backdrops" / "planes" / "renders")
    assert (fake["tmp"] / "backdrops" / "planes" / "renders").exists()
    assert not list((fake["scenes"] / "planes").glob("*.log")), "no log in the scene folder"


# ---------------------------------------------------------------------------
# Real Blender: build script + relight
# ---------------------------------------------------------------------------

BUILD_SCRIPT = r'''
import bpy
scene = bpy.context.scene
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.3, 0.1), rotation=(1.5707963267948966, 0.0, 0.0))
plane = bpy.context.active_object
plane.scale = (0.8, 0.8, 1.0)
mat = bpy.data.materials.new("GREY")
nt = mat.node_tree
nt.nodes.clear()
bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
bsdf.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
out = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
plane.data.materials.append(mat)
plane.keyframe_insert("location", frame=scene.frame_start)        # loop index 0
plane.location = (0.0, 0.5, 0.1)
plane.keyframe_insert("location", frame=scene.frame_start + 1)    # loop index 1: 20 cm further back
sun = bpy.data.lights.new("KEY_LIGHT", "SUN")
sun.energy = 2.0
sun.angle = 0.0
obj = bpy.data.objects.new("KEY_LIGHT", sun)
scene.collection.objects.link(obj)
world = bpy.data.worlds.new("WORLD")
scene.world = world
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.2, 0.3, 0.4, 1.0)
bg.inputs["Strength"].default_value = 0.5
'''


@pytest.fixture(scope="module")
def blender_cfg(tmp_path_factory):
    c = load_config()
    if find_blender(c) is None:
        pytest.skip(f"Blender not found ({c.render.blender.executable})")
    root = tmp_path_factory.mktemp("relight_scenes")
    (root / "relit").mkdir()
    (root / "relit" / "build.py").write_text(BUILD_SCRIPT, encoding="utf-8")
    (root / "relit" / "scene.json").write_text(json.dumps({"blender": {
        "blend": "scene.blend", "build": "build.py", "loop_frames": 2, "fps": 25,
        "relight": {"key_light": "KEY_LIGHT", "world": True}}}), encoding="utf-8")
    (root / "broken").mkdir()
    (root / "broken" / "build.py").write_text(BUILD_SCRIPT, encoding="utf-8")
    (root / "broken" / "scene.json").write_text(json.dumps({"blender": {
        "blend": "scene.blend", "build": "build.py", "loop_frames": 1,
        "relight": {"key_light": "NO_SUCH_LIGHT"}}}), encoding="utf-8")
    return c.model_copy(update={"scenes": c.scenes.model_copy(update={"folder": str(root)})}), root


def test_blender_build_and_relight(blender_cfg):
    cfg, root = blender_cfg
    camera, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    eng = BlenderEngine(cfg)

    def run(name, **kw):
        params = dict(key_direction_tv=[0.0, 0.0, 1.0], key_color_temperature_k=6504.0, key_intensity=1.0,
                      ambient_intensity=1.0)
        params.update(kw)
        r = eng.render_window_sequence("relit", camera, pose, frames=[0], preset="preview",
                                       relight=RelightParams(**params), out_folder=root / name, margin_px=0,
                                       scale=0.05)
        rgb, _ = eng.load_window_frame(r, 0)
        info = json.loads((root / name / "result.json").read_text(encoding="utf-8"))
        lin = srgb_to_linear(rgb)
        h, w = lin.shape[:2]
        centre = lin[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3].reshape(-1, 3).mean(0)
        corner = lin[1:4, 1:4].reshape(-1, 3).mean(0)          # world background (above the plane)
        return centre, corner, info

    base, sky, info = run("base")
    assert (root / "relit" / "scene.blend").exists()
    gain = light_color_and_gain(6504.0)[1]
    assert info["relight"]["energy"] == pytest.approx(2.0 * gain, rel=1e-6)
    ambient_only, _, _ = run("ambient_only", key_intensity=0.0)
    double, _, info2 = run("double", key_intensity=2.0)
    assert info2["relight"]["energy"] == pytest.approx(4.0 * gain, rel=1e-6)
    key = base - ambient_only
    assert np.all(key > 0.05)
    assert (double - ambient_only).mean() / key.mean() == pytest.approx(2.0, rel=0.03)
    grazing, _, _ = run("sixty", key_direction_tv=[0.0, np.sin(np.radians(60)), np.cos(np.radians(60))])
    assert (grazing - ambient_only).mean() / key.mean() == pytest.approx(0.5, rel=0.04)
    warm, _, _ = run("warm", key_color_temperature_k=3000.0)
    k = warm - ambient_only
    bb = blackbody_rgb(3000.0)
    assert k[0] / k[2] == pytest.approx(bb[0] / bb[2], rel=0.04)
    _, sky2, _ = run("ambient", ambient_intensity=2.0, ambient_rgb_lin=[1.0, 0.5, 1.0])
    assert sky2 / sky == pytest.approx([2.0, 1.0, 2.0], rel=0.03)


def test_blender_sequence_frames(blender_cfg):
    """Two loop indices through real Blender (Cycles, persistent data): loop index i = Blender frame
    frame_start + i, one PNG + Position EXR per frame, the keyed plane really moves between them."""
    cfg, root = blender_cfg
    camera, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    eng = BlenderEngine(cfg)
    r = eng.render_window_sequence("relit", camera, pose, preset="final", out_folder=root / "seq", margin_px=0,
                                   scale=0.05)
    assert r.frames == 2 and all(Path(p).exists() for p in r.color_paths + r.position_paths)
    ys = []
    for k in range(2):
        _, pos = eng.load_window_frame(r, k)
        h, w = pos.shape[:2]
        ys.append(float(np.median(pos[h // 2 - 1:h // 2 + 2, w // 2 - 1:w // 2 + 2, 1])))
    assert ys == pytest.approx([0.3, 0.5], abs=1e-4)


def test_blender_python_error_fails_the_render(blender_cfg):
    """A Python exception inside Blender (relight on a missing key light) exits non-zero (--python-exit-code)
    instead of leaving old frames behind."""
    cfg, root = blender_cfg
    camera, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    eng = BlenderEngine(cfg)
    out = root / "broken-out"
    out.mkdir()
    (out / "frame_00000.png").write_bytes(b"old")
    (out / "frame_00000_position.exr").write_bytes(b"old")
    relight = RelightParams(key_direction_tv=[0, 0, 1], key_color_temperature_k=5000, key_intensity=1)
    with pytest.raises(BlenderError) as e:
        eng.render_window_sequence("broken", camera, pose, preset="preview", relight=relight, out_folder=out,
                                   margin_px=0, scale=0.05)
    assert e.value.text == TEXT_FAILED and e.value.params["code"] != 0
    assert not (out / "frame_00000.png").exists()
    assert "NO_SUCH_LIGHT" in (out / "blender.log").read_text(encoding="utf-8")
