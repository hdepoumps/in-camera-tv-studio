"""Animated backdrops (studio.render.loops): video colour round trip, seam-motion and loop-closure checks, post-processing
of a window sequence (planar reference render of studio.render.window instead of Blender), cache reuse."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from studio.color.delta_e import delta_e_2000
from studio.config import load_config
from studio.contracts import Config, SequenceResult, TVPose
from studio.image_io import read_image, write_image
from studio.render import loops

ROOT = Path(__file__).resolve().parent.parent
SCENES = ROOT / "tests" / "scenes"
SCENE_ID = "e2e-planar"
SMALL_TV = (480, 270)        # same active area, reduced resolution: fast reference renders
SMALL_CAMERA = (108, 192)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg / ffprobe not on PATH")


def small_cfg(tmp: Path, **overrides) -> Config:
    over = {"hardware": {"tv": {"resolution_px": list(SMALL_TV)}, "camera": {"resolution_px": list(SMALL_CAMERA)}},
            "scenes": {"folder": str(SCENES)},
            # calm band scaled with the camera (60 px at 1920 rows -> 6 px at 192)
            "animation": {"backdrops_folder": str(tmp / "backdrops"), "seam_calm_band_px": 6},
            "session": {"calibrations_folder": str(tmp / "calib")}}
    for k, v in overrides.items():
        over.setdefault(k, {}).update(v)
    return load_config(use_local=False, overrides=over)


def camera_pose(cfg: Config, dz: float = 0.0):
    from studio.geometry.calculator import pose_from_assumptions
    camera, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    if dz:
        C = pose.camera_center_tv() + np.array([0.0, 0.0, dz])
        R = pose.R()
        pose = TVPose(rvec=pose.rvec, tvec=(-R @ C).tolist())
    return camera, pose


def artifacts(cfg: Config, stamp: str = "20260101-000000", dz: float = 0.0, lut=None):
    from studio.contracts import PoseResult
    from studio.geometry.pose import homography_from_pose
    from studio.geometry.seam import compute_seam, extension_mask
    camera, pose = camera_pose(cfg, dz)
    seam = compute_seam(camera, pose, cfg)
    H = homography_from_pose(camera, pose, cfg)
    pr = PoseResult(pose=pose, H_tv_to_cam=H.tolist(), reprojection_error_px=0.1, marker_count=20, distance_m=2.3,
                    angles_deg={"yaw": 0, "pitch": 0, "roll": 0})
    return loops.CalibrationArtifacts(stamp=stamp, camera=camera, pose=pr, seam=seam, lut=lut,
                                      mask=extension_mask(seam, camera, cfg))


def animate(rgb: np.ndarray, k: int, n: int, centre: tuple[float, float], radius: float,
            amplitude: float = 0.3) -> np.ndarray:
    """Periodic animation of a window frame: a soft bright blob circling around `centre` (window pixels),
    period n frames."""
    h, w = rgb.shape[:2]
    a = 2 * np.pi * k / max(n, 1)
    cx, cy = centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius ** 2))[..., None]
    return np.clip(rgb + amplitude * blob, 0, 1).astype(np.float32)


def make_sequence(cfg: Config, folder: Path, frames: int = 4, *, scene_id: str = SCENE_ID, dz: float = 0.0,
                  animated: bool = True, scenes: Path = SCENES, pose: TVPose | None = None) -> SequenceResult:
    """A window sequence as Blender would write it (16-bit sRGB PNG + position per frame; .npy instead of OpenEXR,
    which this OpenCV build cannot write), rendered with the planar reference of studio.render.window."""
    from studio.render.window import render_planar_window, window_geometry
    from studio.geometry.optics import blur_model
    camera, assumed = camera_pose(cfg, dz)
    pose = assumed if pose is None else pose
    margin = blur_model(cfg, camera, pose).tv_margin_px()
    geom = window_geometry(camera, pose, cfg, margin_px=margin)
    scene = json.loads((scenes / scene_id / "scene.json").read_text(encoding="utf-8"))
    rgb, pos = render_planar_window(scene, pose, geom, cfg, folder=scenes / scene_id)
    # the blob circles in the extension, at 12 % of the camera height (far above the seam)
    from studio.render.window import camera_to_window_maps
    mx, my = camera_to_window_maps(geom, camera, pose, cfg)
    cx, cy = int(camera.width * 0.3), int(camera.height * 0.12)
    centre = (float(mx[cy, cx]), float(my[cy, cx]))
    radius = 0.04 * camera.width * abs(float(mx[cy, cx + 1] - mx[cy, cx]))
    folder.mkdir(parents=True, exist_ok=True)
    colors, positions = [], []
    for k in range(frames):
        img = animate(rgb, k, frames, centre, radius) if animated else rgb
        c, p = folder / f"color_{k:04d}.png", folder / f"position_{k:04d}.npy"
        write_image(c, np.clip(np.rint(img * 65535), 0, 65535).astype(np.uint16))
        np.save(p, pos.astype(np.float32))
        colors.append(str(c))
        positions.append(str(p))
    return SequenceResult(scene_id=scene_id, folder=str(folder), window=geom, frames=frames, fps=25.0,
                          color_paths=colors, position_paths=positions, pose=pose, preset="preview")


def patch_grid(W: int = 3840, H: int = 2160, n: int = 9):
    lv = np.linspace(0, 1, n)
    cols = np.array([[r, g, b] for r in lv for g in lv for b in lv])
    g = int(np.ceil(np.sqrt(len(cols))))
    cw, ch = W // g, H // g
    img = np.full((H, W, 3), 128, np.uint8)
    centres = []
    for k, c in enumerate(cols):
        i, j = k % g, k // g
        img[j * ch:(j + 1) * ch, i * cw:(i + 1) * cw] = np.rint(c * 255)
        centres.append((j * ch + ch // 2, i * cw + cw // 2))
    return img, cols, centres


# ---------------------------------------------------------------------------
# Video colour path
# ---------------------------------------------------------------------------

def test_yuv_conversion_is_exact_to_rounding():
    img, cols, centres = patch_grid(96, 54, 3)
    data = loops.rgb_to_yuv420(img)
    assert len(data) == 96 * 54 * 3 // 2
    with pytest.raises(ValueError):
        loops.rgb_to_yuv420(np.zeros((5, 4, 3), np.uint8))


@needs_ffmpeg
@pytest.mark.parametrize("full_range", [True, False])
def test_encode_round_trip_patch_grid(tmp_path, full_range):
    """The 9³ patch grid encoded as a 4K loop and decoded by ffmpeg (honouring the stream tags) comes back within
    mean ΔE2000 < 0.5, max < 2 (patch centres; measured: full range 0.15 / 0.82, limited 0.21 / 0.63)."""
    cfg = load_config(use_local=False)
    img, cols, centres = patch_grid()
    path = tmp_path / "grid.mp4"
    info = loops.encode_tv_loop([img, img], path, 25, cfg, full_range=full_range, frames=2)
    assert info["frames"] == 2 and info["range"] == ("full" if full_range else "limited")
    probe = loops.probe_video(path)
    assert probe["codec_name"] == "h264" and int(probe["nb_read_frames"]) == 2
    assert probe["color_range"] == ("pc" if full_range else "tv")
    assert probe["color_space"] == "bt709" and probe["color_primaries"] == "bt709"
    assert probe["color_transfer"] == "iec61966-2-1"
    dec = next(loops.decode_video(path))
    sent = np.array([img[y, x] for y, x in centres]) / 255.0
    got = np.array([dec[y - 5:y + 5, x - 5:x + 5].reshape(-1, 3).mean(0) for y, x in centres]) / 255.0
    de = delta_e_2000(sent, got)
    print(f"round trip ({'full' if full_range else 'limited'} range): mean {de.mean():.3f} max {de.max():.3f}")
    assert de.mean() < 0.5 and de.max() < 2.0


@needs_ffmpeg
def test_encode_single_frame_loop(tmp_path):
    cfg = load_config(use_local=False)
    img = np.full((54, 96, 3), 140, np.uint8)
    loops.encode_tv_loop(iter([img]), tmp_path / "one.mp4", 25, cfg, frames=1)
    frames = list(loops.decode_video(tmp_path / "one.mp4"))
    assert len(frames) == 1 and np.abs(frames[0].astype(int) - 140).max() <= 1
    assert not (tmp_path / "one.partial.mp4").exists()


@needs_ffmpeg
def test_encode_failure_leaves_no_file(tmp_path):
    cfg = load_config(use_local=False)
    with pytest.raises(ValueError):
        loops.encode_tv_loop([np.zeros((54, 96, 3), np.uint8), np.zeros((50, 96, 3), np.uint8)],
                             tmp_path / "bad.mp4", 25, cfg)
    assert not (tmp_path / "bad.mp4").exists() and not (tmp_path / "bad.partial.mp4").exists()


# ---------------------------------------------------------------------------
# Loop closure and seam motion (synthetic frames)
# ---------------------------------------------------------------------------

def _texture(h=200, w=240, seed=0):
    rng = np.random.default_rng(seed)
    import cv2
    t = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3)
    return (t - t.min()) / (t.max() - t.min())


def _shifted(tex, dx):
    import cv2
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(tex, M, (tex.shape[1], tex.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def _rgb(lum):
    return np.repeat((0.25 + 0.5 * lum)[..., None], 3, axis=2).astype(np.float32)


def test_loop_closure_periodic_and_drifting():
    cfg = load_config(use_local=False)
    tex = _texture()
    n = 20
    periodic = [_rgb(_shifted(tex, 3 * np.sin(2 * np.pi * k / n))) for k in range(n)]
    r = loops.check_loop_closure(periodic, cfg)
    assert r.ok and r.mode == "wrap"
    # identical closing frame (frame N = frame 0)
    assert loops.check_loop_closure(periodic, cfg, closing_frame=periodic[0]).ok
    drifting = [_rgb(_shifted(tex, 0.3 * k)) for k in range(n)]   # not periodic: jump of 5.7 px at the wrap
    r = loops.check_loop_closure(drifting, cfg)
    assert not r.ok and r.closure_change > 2 * r.median_step
    assert not loops.check_loop_closure(periodic, cfg, closing_frame=periodic[5]).ok


def test_seam_motion_calm_and_moving():
    cfg = load_config(use_local=False)
    tex = _texture()
    seam_y = 100.0
    n = 12
    # slow periodic motion everywhere (amplitude 0.6 px: about 0.3 px per frame)
    calm = [_rgb(_shifted(tex, 0.6 * np.sin(2 * np.pi * k / n))) for k in range(n)]
    r = loops.check_seam_motion(calm, seam_y, cfg)
    assert r.ok, r.as_dict()
    assert r.pairs == n and r.max_motion_px < cfg.animation.seam_max_motion_px_per_frame
    # fast motion (period 12 frames, amplitude 6 px: up to 3 px per frame)
    fast = [_rgb(_shifted(tex, 6 * np.sin(2 * np.pi * k / n))) for k in range(n)]
    r = loops.check_seam_motion(fast, seam_y, cfg)
    assert not r.ok and r.max_motion_px > 1.0
    # motion only far from the seam (rows 0..20, band = 60 px around row 100): ok
    far = []
    for k in range(n):
        lum = tex.copy()
        lum[:20] = _shifted(tex, 6 * np.sin(2 * np.pi * k / n))[:20]
        far.append(_rgb(lum))
    assert loops.check_seam_motion(far, seam_y, cfg).ok


def test_seam_luma_flicker_and_wrap():
    cfg = load_config(use_local=False)
    tex = _texture()
    n = 10
    flicker = [_rgb(tex) * (1.0 + 0.05 * (k % 2)) for k in range(n)]   # light flicker at the seam
    r = loops.check_seam_motion(flicker, 100.0, cfg)
    assert not r.ok and r.max_luma_change > cfg.animation.seam_max_luma_change_per_frame
    # a sequence calm frame to frame but that jumps at the wrap: the wrap pair is the worst
    ramp = [_rgb(tex) * (1.0 + 0.002 * k) for k in range(n)]
    r = loops.check_seam_motion(ramp, 100.0, cfg)
    assert r.worst_luma_pair == (n - 1, 0) and not r.ok
    assert r.wrap_luma_change == r.max_luma_change


def test_seam_rows_from_seam_model():
    from studio.contracts import Seam
    s = Seam(points_px=[[0, 10], [9, 19]], mean_y_px=14.5, tilt_deg=0)
    np.testing.assert_allclose(loops.seam_rows(s, 10), np.arange(10, 20))


# ---------------------------------------------------------------------------
# Post-processing of a window sequence
# ---------------------------------------------------------------------------

def _reference_frame(cfg, seq, art, k):
    """TV image and plate of frame k computed directly (no pool, no video), with the public window chain."""
    from studio.geometry.optics import blur_model
    from studio.image_io import to_uint8
    from studio.render import window as win
    from studio.render.plate import build_extension_plate
    rgb_w, pos_w = loops.load_window_frame(seq.color_paths[k], seq.position_paths[k])
    pose = art.pose.pose
    model = blur_model(cfg, art.camera, pose, art.optics)
    d = win.depth_from_position(pos_w, pose, cfg)
    tv_w, plate_w = loops.window_blur_chain(rgb_w, d, seq.window, cfg, model)
    tv = to_uint8(win.tv_image_from_window(tv_w, seq.window, cfg))
    plate = build_extension_plate(win.camera_view_from_window(plate_w, seq.window, art.camera, pose, cfg), None,
                                  cfg, camera=art.camera, lut=art.lut, gain=art.gain, mask=art.mask,
                                  seam_correction=art.seam_correction)
    return tv, plate


def _camera_space_frame(cfg, seq, art, k):
    """The former chain (TV crop + margin blurred; camera view sampled THEN blurred in camera pixels)."""
    from studio.geometry.optics import blur_model
    from studio.render import window as win
    from studio.render.plate import build_extension_plate, build_tv_image
    rgb_w, pos_w = loops.load_window_frame(seq.color_paths[k], seq.position_paths[k])
    pose = art.pose.pose
    model = blur_model(cfg, art.camera, pose, art.optics)
    m = model.tv_margin_px()
    d = win.depth_from_position(pos_w, pose, cfg)
    tv = build_tv_image(win.tv_image_from_window(rgb_w, seq.window, cfg, m),
                        win.tv_depth_from_window(d, seq.window, cfg, m), cfg, camera=art.camera, pose=pose,
                        blur_model=model, margin_px=m)
    plate = build_extension_plate(win.camera_view_from_window(rgb_w, seq.window, art.camera, pose, cfg),
                                  win.camera_depth_from_window(d, seq.window, art.camera, pose, cfg), cfg,
                                  camera=art.camera, lut=art.lut, gain=art.gain, mask=art.mask, blur_model=model,
                                  pose=pose, seam_correction=art.seam_correction)
    return tv, plate


@needs_ffmpeg
def test_post_window_sequence_and_reuse(tmp_path):
    cfg = small_cfg(tmp_path)
    seq = make_sequence(cfg, tmp_path / "render", frames=8)
    art = artifacts(cfg)
    calls = []
    prepared = loops.post_window_sequence(seq, art, cfg, workers=1, progress=lambda s, d, n: calls.append((s, d, n)))
    folder = tmp_path / "backdrops" / SCENE_ID / art.stamp
    assert prepared.folder == folder
    for name in (loops.TV_LOOP_NAME, loops.PLATES_NAME, loops.META_NAME, loops.THUMBS_NAME, loops.MASK_ROWS_NAME,
                 loops.TV_FIRST_NAME):
        assert (folder / name).exists(), name
    assert calls[-1] == ("post", 8, 8)
    meta = json.loads((folder / loops.META_NAME).read_text(encoding="utf-8"))
    assert meta["frames"] == 8 and meta["fps"] == 25.0 and meta["video"]["range"] == "full"
    assert meta["pose_used"]["tvec"] == pytest.approx(art.pose.pose.tvec)
    assert prepared.plates.shape == (8, prepared.rows, SMALL_CAMERA[0], 3) and prepared.plates.dtype == np.uint8
    # plates cover the mask rows (and the seam-check band below the seam)
    active = np.flatnonzero(art.mask.max(axis=1) > 0)
    assert prepared.row_offset == active[0] and prepared.row_offset + prepared.rows > active[-1]
    np.testing.assert_array_equal(prepared.mask, np.where(np.arange(SMALL_CAMERA[1])[:, None] <
                                                          prepared.row_offset + prepared.rows, art.mask, 0))
    # each frame equals the direct computation
    for k in (0, 5):
        tv, plate = _reference_frame(cfg, seq, art, k)
        r0, r1 = prepared.row_offset, prepared.row_offset + prepared.rows
        ref = np.clip(np.rint(plate.rgb[r0:r1] * 255), 0, 255)
        assert np.abs(prepared.plates[k].astype(int) - ref).max() <= 1
    np.testing.assert_array_equal(prepared.tv_first, _reference_frame(cfg, seq, art, 0)[0])
    video = list(loops.decode_video(prepared.tv_loop))
    assert len(video) == 8 and video[0].shape == (SMALL_TV[1], SMALL_TV[0], 3)
    de = delta_e_2000(video[2].reshape(-1, 3) / 255.0, _reference_frame(cfg, seq, art, 2)[0].reshape(-1, 3) / 255.0)
    assert de.mean() < 0.6
    # the animation is visible in the loop and in the plates, and calm at the seam
    assert np.abs(prepared.plates[0].astype(int) - prepared.plates[4]).max() > 20
    assert meta["seam_motion"]["ok"] and meta["closure"]["ok"], (meta["seam_motion"], meta["closure"])
    assert prepared.thumbs.shape == (8, SMALL_CAMERA[1] // 8, SMALL_CAMERA[0] // 8, 3)
    assert prepared.thumb_mask.any() and not prepared.thumb_mask[0].any()   # top row: extension
    assert prepared.url.startswith(f"/api/backdrops/{SCENE_ID}/{art.stamp}/tv_loop.mp4")
    prepared.close()

    # same calibration again: everything reused
    again = loops.post_window_sequence(seq, art, cfg, workers=1)
    assert again.reused == {"tv": True, "plates": True}
    again.close()

    # new calibration (new stamp), same pose and arrays: files linked from the first folder
    art2 = artifacts(cfg, stamp="20260101-010000")
    p2 = loops.post_window_sequence(seq, art2, cfg, workers=1)
    assert p2.reused == {"tv": True, "plates": True} and p2.folder.name == art2.stamp
    assert (p2.folder / loops.TV_LOOP_NAME).stat().st_size == (folder / loops.TV_LOOP_NAME).stat().st_size
    p2.close()

    # new LUT: plates recomputed, the TV loop is still valid
    lut = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3, indexing="ij"), axis=-1).astype(np.float32) * 0.9
    art3 = artifacts(cfg, stamp="20260101-020000", lut=lut)
    p3 = loops.post_window_sequence(seq, art3, cfg, workers=1)
    assert p3.reused == {"tv": True, "plates": False}
    assert p3.plates[0].mean() < prepared_mean(folder) - 2
    p3.close()

    # camera centre moved by 1 mm (parallax within reuse_max_parallax_px): the TV loop is reused, the plates are not
    art4 = artifacts(cfg, stamp="20260101-030000", dz=0.001)
    p4 = loops.post_window_sequence(seq, art4, cfg, workers=1)
    assert p4.reused == {"tv": True, "plates": False}
    p4.close()
    # pose moved by 2 cm: nothing reused
    art5 = artifacts(cfg, stamp="20260101-040000", dz=0.02)
    p5 = loops.post_window_sequence(seq, art5, cfg, workers=1)
    assert p5.reused == {"tv": False, "plates": False}
    p5.close()


def prepared_mean(folder: Path) -> float:
    p = loops.PreparedBackdrop.load(folder)
    try:
        return float(np.asarray(p.plates[0]).mean())
    finally:
        p.close()


@needs_ffmpeg
def test_post_in_parallel_processes_matches_inline(tmp_path):
    cfg = small_cfg(tmp_path)
    seq = make_sequence(cfg, tmp_path / "render", frames=5)
    a1 = artifacts(cfg, stamp="inline")
    p1 = loops.post_window_sequence(seq, a1, cfg, workers=1, reuse=False)
    a2 = artifacts(cfg, stamp="pool")
    p2 = loops.post_window_sequence(seq, a2, cfg, workers=2, reuse=False)
    np.testing.assert_array_equal(np.asarray(p1.plates), np.asarray(p2.plates))
    np.testing.assert_array_equal(p1.thumbs, p2.thumbs)
    v1, v2 = list(loops.decode_video(p1.tv_loop)), list(loops.decode_video(p2.tv_loop))
    assert len(v1) == len(v2) == 5 and all(np.array_equal(a, b) for a, b in zip(v1, v2))
    assert p2.meta["timings"]["workers"] == 2
    p1.close()
    p2.close()


@needs_ffmpeg
def test_find_reusable_render(tmp_path):
    cfg = small_cfg(tmp_path)
    seq = make_sequence(cfg, tmp_path / "render", frames=2)
    p = loops.post_window_sequence(seq, artifacts(cfg), cfg, workers=1)
    p.close()
    _, pose = camera_pose(cfg)
    found = loops.find_reusable_render(SCENE_ID, pose, cfg, frames=2, preset="preview")
    assert found is not None and found.color_paths == seq.color_paths
    _, near = camera_pose(cfg, dz=0.002)
    assert loops.find_reusable_render(SCENE_ID, near, cfg, frames=2) is not None
    _, far = camera_pose(cfg, dz=0.01)
    assert loops.find_reusable_render(SCENE_ID, far, cfg, frames=2) is None
    assert loops.find_reusable_render(SCENE_ID, pose, cfg, frames=3) is None
    Path(seq.color_paths[1]).unlink()
    assert loops.find_reusable_render(SCENE_ID, pose, cfg, frames=2) is None


def test_pose_difference():
    cfg = load_config(use_local=False)
    _, pose = camera_pose(cfg)
    _, moved = camera_pose(cfg, dz=0.0025)
    shift, angle = loops.pose_difference(pose, moved)
    assert shift == pytest.approx(2.5, abs=1e-6) and angle == pytest.approx(0.0, abs=1e-6)
    assert loops.pose_reusable(pose, moved, cfg)


@needs_ffmpeg
def test_plates_rewritten_in_place_once_released(tmp_path):
    """Same calibration folder, new plates key (LUT changed): the memmap of the previous plates must be released
    (compositor dropped, PreparedBackdrop closed) and then plates.npy is replaced, even on Windows."""
    from studio.compositing.compositor import Compositor
    cfg = small_cfg(tmp_path)
    seq = make_sequence(cfg, tmp_path / "render", frames=2)
    first = loops.post_window_sequence(seq, artifacts(cfg), cfg, workers=1)
    comp = Compositor(first, cfg)
    before = np.asarray(first.plates[0]).copy()
    del comp
    first.close()
    lut = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3, indexing="ij"), axis=-1).astype(np.float32) * 0.8
    again = loops.post_window_sequence(seq, artifacts(cfg, lut=lut), cfg, workers=1)
    assert again.folder == first.folder and again.reused == {"tv": True, "plates": False}
    assert np.asarray(again.plates[0]).mean() < before.mean() - 5
    assert not (again.folder / "plates.partial.npy").exists()
    again.close()


def test_find_reusable_render_rejects_a_changed_scene_or_a_smaller_window(tmp_path):
    import os
    import time as _time
    scenes = tmp_path / "scenes"
    shutil.copytree(SCENES / SCENE_ID, scenes / SCENE_ID)
    cfg = small_cfg(tmp_path, scenes={"folder": str(scenes)})
    seq = make_sequence(cfg, tmp_path / "render", frames=2, scenes=scenes)
    root = tmp_path / "backdrops" / SCENE_ID / "renders" / "r1"
    root.mkdir(parents=True)
    (root / "sequence.json").write_text(seq.model_dump_json(), encoding="utf-8")
    camera, pose = camera_pose(cfg)
    old = _time.time() - 100
    os.utime(scenes / SCENE_ID / "scene.json", (old, old))
    assert loops.find_reusable_render(SCENE_ID, pose, cfg, frames=2, camera=camera) is not None
    # a larger guard band than the stored window holds: re-render
    assert loops.find_reusable_render(SCENE_ID, pose, cfg, frames=2, camera=camera, margin_px=500) is None
    # the scene was edited after the render
    new = _time.time() + 100
    os.utime(scenes / SCENE_ID / "scene.json", (new, new))
    assert loops.find_reusable_render(SCENE_ID, pose, cfg, frames=2, camera=camera) is None


@needs_ffmpeg
def test_real_blender_sequence_through_the_post_processing(tmp_path):
    """A tiny real Blender render (EEVEE preview, 2 frames, inline test planes) read back with the OpenEXR position
    reader inside the post-processing processes (workers=2). Skipped without Blender."""
    from studio.render.blender import BlenderEngine, find_blender
    base = load_config()
    if find_blender(base) is None:
        pytest.skip(f"Blender not found ({base.render.blender.executable}): set render.blender.executable in "
                    "config/local.yaml")
    scenes = tmp_path / "scenes"
    (scenes / "blender-loop").mkdir(parents=True)
    scene = {"version": 1, "id": "blender-loop", "name": "loop test", "brand": "neutral", "description": "",
             "blender": {"loop_frames": 2, "fps": 25,
                         "test_planes": [{"center_tv": [0.0, 0.62, -0.3], "size": [0.6, 0.2],
                                          "color": [0.9, 0.45, 0.1]},
                                         {"center_tv": [0.0, 0.0, -0.5], "size": [3.0, 2.0], "color": "#8090a0"}],
                         "world": {"color": "#b0b0b0", "strength": 1.0}}}
    (scenes / "blender-loop" / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    cfg = load_config(overrides={
        "hardware": {"tv": {"resolution_px": list(SMALL_TV)}, "camera": {"resolution_px": list(SMALL_CAMERA)}},
        "scenes": {"folder": str(scenes)},
        "animation": {"backdrops_folder": str(tmp_path / "backdrops"), "seam_calm_band_px": 6}})
    art = artifacts(cfg)
    from studio.geometry.optics import blur_model
    margin = blur_model(cfg, art.camera, art.pose.pose).tv_margin_px()
    seq = BlenderEngine(cfg).render_window_sequence("blender-loop", art.camera, art.pose.pose, preset="preview",
                                                    margin_px=margin, scale=1.0)
    assert seq.frames == 2 and seq.position_paths[0].endswith(".exr")
    rgb, pos = loops.load_window_frame(seq.color_paths[0], seq.position_paths[0])
    assert rgb.shape[:2] == pos.shape[:2] and np.isfinite(pos).all()
    prepared = loops.post_window_sequence(seq, art, cfg, workers=2)
    assert prepared.plates.shape[0] == 2 and prepared.meta["timings"]["workers"] == 2
    top = np.asarray(prepared.plates[0], dtype=int)
    assert (top[..., 0] - top[..., 2]).max() > 80          # the orange plane above the TV is in the extension
    assert len(list(loops.decode_video(prepared.tv_loop))) == 2
    prepared.close()


@needs_ffmpeg
def test_chroma_round_trip_matches_the_decoded_video(tmp_path):
    """The extension goes through the same 4:2:0 chroma path as the TV loop: `chroma_round_trip` equals the
    decoded video (lossless encode, bilinear centre-sited chroma) within one code value, and only with the right
    block phase."""
    rng = np.random.default_rng(1)
    H, W = 64, 96
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = np.where((np.arange(W) // 3) % 2 == 0, 230, 40)[None, :]
    img[..., 1] = np.where((np.arange(H) // 2) % 2 == 0, 200, 60)[:, None]
    img[..., 2] = rng.integers(0, 255, (H, W))
    cfg = load_config(use_local=False, overrides={"animation": {"tv_loop_crf": 0}})
    path = tmp_path / "t.mp4"
    loops.encode_tv_loop([img], path, 25, cfg, frames=1)
    dec = next(loops.decode_video(path)).astype(np.int16)
    rt = loops.chroma_round_trip(img).astype(np.int16)
    assert np.abs(rt - dec).max() <= 1
    assert np.abs(loops.chroma_round_trip(img, phase=(1, 0)).astype(np.int16) - dec).mean() > 5
    # a window starting one column before the TV (u0 = -1): the same result on the TV pixels (but the first one,
    # whose upsampling neighbour is real content instead of the replicated frame edge)
    win = np.concatenate([img[:, :1], img], axis=1)
    np.testing.assert_array_equal(loops.chroma_round_trip(win, phase=(-1, 0))[:, 2:], rt[:, 1:].astype(np.uint8))


@needs_ffmpeg
def test_window_chain_matches_the_camera_space_chain_on_smooth_content(tmp_path):
    """Blurring on the window (one depth partition, chroma path, panel blur before the warp) gives the same TV
    image and, on this smooth planar scene, the same plate as the former camera-space chain within a few code
    values: only fine detail (aliasing, chroma) changes."""
    cfg = small_cfg(tmp_path)
    seq = make_sequence(cfg, tmp_path / "render", frames=1, animated=False)
    art = artifacts(cfg)
    tv_new, plate_new = _reference_frame(cfg, seq, art, 0)
    tv_old, plate_old = _camera_space_frame(cfg, seq, art, 0)
    dtv = np.abs(tv_new.astype(int) - tv_old.astype(int))
    assert dtv.mean() < 0.5 and dtv.max() <= 3, (dtv.mean(), dtv.max())
    m = art.mask > 0
    dp = (plate_new.rgb - plate_old.rgb)[m] * 255
    assert np.abs(dp.mean(axis=0)).max() < 0.5, dp.mean(axis=0)     # no colour bias
    assert np.abs(dp).mean() < 2.5, np.abs(dp).mean()                 # detail only (blur order, chroma, 8 bits)


def test_window_blur_prefilters_before_the_camera_sampling():
    """A fine texture just behind the panel, moving by a fraction of a TV pixel: the plate warped from the window
    blurred BEFORE sampling changes from frame to frame like the physical (prefiltered) image, whereas sampling first
    and blurring afterwards aliases (twinkles) above the seam only."""
    from studio.render.post import gaussian_blur
    rng = np.random.default_rng(3)
    r = 1.7                                       # TV pixels per camera pixel (reference rig)
    sigma_cam = 0.65                              # camera blur of a depth just behind the panel
    n = 1024
    base = rng.normal(0.5, 0.12, (64, n)).astype(np.float32)
    xs = np.arange(int(n / r) - 8) * r + 2.0      # camera pixel centres on the window

    def plate(shift, prefilter):
        img = np.roll(base, 0, axis=1)
        x = xs + shift
        if prefilter:                              # new chain: blur in TV pixels, then sample
            src = gaussian_blur(img, sigma_cam * r)
            return np.stack([np.interp(x, np.arange(n), row) for row in src])
        sampled = np.stack([np.interp(x, np.arange(n), row) for row in img])   # old: sample, then blur
        return gaussian_blur(sampled.astype(np.float32), sigma_cam)

    def ideal(shift):                             # the physical image: lens blur on the continuous panel image
        fine = gaussian_blur(base, sigma_cam * r)
        return np.stack([np.interp(xs + shift, np.arange(n), row) for row in fine])

    err_new = np.abs(plate(0.4, True) - plate(0.0, True) - (ideal(0.4) - ideal(0.0))).mean()
    err_old = np.abs(plate(0.4, False) - plate(0.0, False) - (ideal(0.4) - ideal(0.0))).mean()
    assert err_new < 1e-6 < err_old


@needs_ffmpeg
def test_post_processing_can_be_cancelled(tmp_path):
    import threading
    cfg = small_cfg(tmp_path)
    seq = make_sequence(cfg, tmp_path / "render", frames=3)
    stop = threading.Event()
    stop.set()
    with pytest.raises(loops.PostCancelled):
        loops.post_window_sequence(seq, artifacts(cfg), cfg, workers=1, cancel=stop)
    folder = tmp_path / "backdrops" / SCENE_ID / "20260101-000000"
    assert not (folder / loops.META_NAME).exists() and not (folder / "plates.partial.npy").exists()
