"""Tests of the extended window (studio.render.window) and of the Blender camera formulas (vs_blender.camera),
without Blender: a planar scene rendered directly into the window must give, after crop / warp, the TV view and
the camera view of studio.render.planar."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import CameraModel, Config, TVPose
from studio.geometry.frames import tv_m_to_px
from studio.geometry.pose import project_tv_points_undistorted
from studio.render.planar import render_planar_scene
from studio.render.plate import apply_distortion
from studio.render.window import (blender_to_tv, camera_depth_from_window, camera_footprint_tv_px,
                                  camera_view_from_window, depth_from_position, render_planar_window, render_size,
                                  tv_depth_from_window, tv_image_from_window, tv_to_blender, window_camera,
                                  window_geometry)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "blender") not in sys.path:
    sys.path.insert(0, str(ROOT / "blender"))

from vs_blender import camera as vs_camera  # noqa: E402
from vs_blender import relight as vs_relight  # noqa: E402

SMALL_TV = (960, 540)          # reduced TV resolution (same active area): fast reference renders
SMALL_CAMERA = (270, 480)      # reduced camera (K scaled): the window still over-samples the camera


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def small_cfg() -> Config:
    return load_config(use_local=False, overrides={"hardware": {"tv": {"resolution_px": list(SMALL_TV)},
                                                                "camera": {"resolution_px": list(SMALL_CAMERA)}}})


def camera_and_pose(cfg: Config, rotation=(0.0, 0.0, 0.0), offset=(0.0, 0.0, 0.0), dist=None):
    """Estimated camera and assumed pose (ARCHITECTURE.md §1), with an optional small rotation and offset."""
    tv, cam = cfg.hardware.tv, cfg.hardware.camera
    W, H = cam.resolution_px
    f = cam.focal_px_estimate * H / 1920
    K = [[f, 0, (W - 1) / 2 + 3.0], [0, f * 1.001, (H - 1) / 2 - 5.0], [0, 0, 1]]
    sa = cfg.setup_assumptions
    C = np.array([0.0, sa.camera_height_m - (tv.active_bottom_height_m + tv.active_area_m[1] / 2),
                  sa.camera_to_presenter_m + sa.presenter_to_screen_m]) + np.asarray(offset)
    Rp, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    R = Rp @ np.diag([1.0, -1.0, -1.0])
    t = -R @ C
    rv, _ = cv2.Rodrigues(R)
    camera = CameraModel(width=W, height=H, K=K, dist=list(dist) if dist is not None else [0.0] * 5)
    return camera, TVPose(rvec=rv.ravel().tolist(), tvec=t.tolist())


def scene_with_planes() -> dict:
    return {
        "version": 1, "id": "test", "name": "test", "brand": "neutral", "description": "",
        "palette": {}, "key_light": {"direction": [0, 1, 1], "color_temperature_k": 5600},
        "background": {"type": "gradient", "top": "#c8d8e8", "bottom": "#e0c8a0"},
        "lights": [{"type": "ambient", "color": "#ffffff", "intensity": 0.5},
                   {"type": "hemisphere", "color": "#ffffff", "ground_color": "#806040", "intensity": 0.3},
                   {"type": "directional", "color": "#ffffff", "intensity": 0.6, "direction": [0.3, -1, -0.5]}],
        "objects": [
            {"id": "front", "type": "plane", "position": [-0.25, 0.2, 0.3], "size": [0.2, 0.15],
             "material": {"color": "#d09050", "lit": False}},
            {"id": "near", "type": "plane", "position": [-0.35, -0.1, -0.4], "size": [0.5, 0.4],
             "material": {"color": "#b06060", "lit": False}},
            {"id": "mid", "type": "plane", "position": [0.3, 0.05, -1.5], "rotation_deg": [0, 25, 8],
             "size": [0.9, 0.7], "material": {"color": "#60b060"}},
            {"id": "far", "type": "plane", "position": [0.0, 0.6, -6.0], "size": [3.0, 1.5],
             "material": {"color": "#7090c0", "lit": False}},
            {"id": "box", "type": "box", "position": [0.45, -0.3, -0.8], "rotation_deg": [15, 30, 0],
             "size": [0.25, 0.25, 0.25], "material": {"color": "#c0a050"}},
            {"id": "top", "type": "plane", "position": [0.0, 1.2, -1.0], "size": [1.5, 0.6],
             "material": {"color": "#a0a0a0"}},
        ],
    }


def smooth_mask(reference: np.ndarray, depth: np.ndarray, border: int = 3) -> np.ndarray:
    """Pixels away from colour / depth edges and from the image border."""
    g = cv2.cvtColor(np.ascontiguousarray(reference, np.float32), cv2.COLOR_RGB2GRAY)
    edges = (np.abs(cv2.Laplacian(g, cv2.CV_32F)) > 0.01) | (np.abs(cv2.Laplacian(np.log(depth), cv2.CV_32F)) > 1e-3)
    bad = cv2.dilate(edges.astype(np.uint8), np.ones((2 * border + 1, 2 * border + 1), np.uint8)) > 0
    bad[:border], bad[-border:], bad[:, :border], bad[:, -border:] = True, True, True, True
    return ~bad


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def test_axes_round_trip():
    p = np.array([[0.1, -0.2, 0.3], [1.0, 2.0, -3.0]])
    assert np.allclose(tv_to_blender(p), [[0.1, -0.3, -0.2], [1.0, 3.0, 2.0]])
    assert np.allclose(blender_to_tv(tv_to_blender(p)), p)


def test_window_covers_active_area_and_camera(cfg):
    camera, pose = camera_and_pose(cfg, rotation=(0.02, -0.03, 0.01))
    g = window_geometry(camera, pose, cfg, margin_px=7)
    Wtv, Htv = cfg.hardware.tv.resolution_px
    assert g.v0 < 0, "the window extends above the panel"
    assert g.u0 <= -7 and g.v0 <= -7
    assert g.u0 + g.width - 1 >= Wtv - 1 + 7 and g.v0 + g.height - 1 >= Htv - 1 + 7
    uv = camera_footprint_tv_px(camera, pose, cfg)
    assert uv[:, 0].min() - 1 >= g.u0 + 7 and uv[:, 0].max() + 1 <= g.u0 + g.width - 1 - 7
    assert uv[:, 1].min() - 1 >= g.v0 + 7 and uv[:, 1].max() + 1 <= g.v0 + g.height - 1 - 7


def test_window_footprint_includes_distorted_border(cfg):
    camera, pose = camera_and_pose(cfg)
    barrel, _ = camera_and_pose(cfg, dist=[-0.12, 0.05, 0.0, 0.0, 0.0])
    g0 = window_geometry(camera, pose, cfg)
    g1 = window_geometry(barrel, pose, cfg)
    assert g1.height > g0.height     # the raw corners undistort outside the pinhole rectangle


def test_window_camera_matches_blender_camera_formulas(cfg):
    camera, pose = camera_and_pose(cfg, rotation=(0.02, -0.03, 0.01), offset=(0.05, -0.02, 0.1))
    g = window_geometry(camera, pose, cfg, margin_px=5)
    tv = cfg.hardware.tv
    C = pose.camera_center_tv()
    for size in (None, render_size(g, 0.25), (g.width // 3, g.height // 2 + 7)):
        cam_w, _ = window_camera(g, pose, cfg, size)
        k = vs_camera.window_intrinsics(g.model_dump(), C, tv.resolution_px, tv.active_area_m, size)
        K = cam_w.K_np()
        assert np.allclose([k["fx"], k["fy"], k["cx"], k["cy"]], [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], rtol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 0.25, 0.37])
def test_blender_view_plane_maps_window_pixels(cfg, scale):
    """Re-implementation of Blender's view plane from the camera parameters: render pixel (i', j') must see the
    TV pixel (i + u0, j + v0) with i = (i' + 0.5)·W / w - 0.5 (exact to 1e-6 px)."""
    camera, pose = camera_and_pose(cfg, rotation=(0.03, 0.02, -0.01), offset=(-0.07, 0.04, -0.2))
    g = window_geometry(camera, pose, cfg, margin_px=11)
    tv = cfg.hardware.tv
    C = pose.camera_center_tv()
    size = render_size(g, scale)
    params = vs_camera.blender_camera_params(g.model_dump(), C, tv.resolution_px, tv.active_area_m, size)
    assert params["sensor_fit"] == "HORIZONTAL"
    assert min(params["pixel_aspect"]) == 1.0 and max(params["pixel_aspect"]) > 1.0   # TV pitch is not square
    w, h = size
    worst = 0.0
    for ip in (0, w // 3, w - 1):
        for jp in (0, h // 2, h - 1):
            u, v = vs_camera.blender_pixel_to_tv_px(params, C, tv.resolution_px, tv.active_area_m, ip, jp)
            i = (ip + 0.5) * g.width / w - 0.5
            j = (jp + 0.5) * g.height / h - 0.5
            worst = max(worst, abs(u - (i + g.u0)), abs(v - (j + g.v0)))
    assert worst < 1e-6


def test_blender_camera_shift_is_window_centre_offset(cfg):
    camera, pose = camera_and_pose(cfg)
    g = window_geometry(camera, pose, cfg, margin_px=3)
    tv = cfg.hardware.tv
    C = pose.camera_center_tv()
    p = vs_camera.blender_camera_params(g.model_dump(), C, tv.resolution_px, tv.active_area_m)
    px = tv.pixel_pitch_m[0]
    Wtv, Htv = tv.resolution_px
    Xc = (g.u0 + (g.width - 1) / 2 - (Wtv - 1) / 2) * px
    Yc = ((Htv - 1) / 2 - (g.v0 + (g.height - 1) / 2)) * tv.pixel_pitch_m[1]
    assert p["shift_x"] == pytest.approx((Xc - C[0]) / (g.width * px), abs=1e-12)
    assert p["shift_y"] == pytest.approx((Yc - C[1]) / (g.width * px), abs=1e-12)
    assert p["lens"] == pytest.approx(vs_camera.SENSOR_WIDTH_MM * C[2] / (g.width * px), rel=1e-12)
    assert p["location"] == pytest.approx([C[0], -C[2], C[1]])


# ---------------------------------------------------------------------------
# Reference renders
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def reference(small_cfg):
    cfg = small_cfg
    camera, pose = camera_and_pose(cfg, rotation=(0.015, -0.02, 0.01), offset=(0.04, 0.0, 0.0))
    margin = 6
    g = window_geometry(camera, pose, cfg, margin_px=margin)
    scene = scene_with_planes()
    rgb_w, pos_w = render_planar_window(scene, pose, g, cfg)
    return dict(cfg=cfg, camera=camera, pose=pose, g=g, margin=margin, scene=scene, rgb_w=rgb_w, pos_w=pos_w)


def test_window_rays_are_the_tv_view_rays(reference):
    """The window camera sees exactly what the TV view (with a guard band) sees through each TV pixel."""
    r = reference
    cfg, g, m = r["cfg"], r["g"], r["margin"]
    rgb_tv, depth_tv = render_planar_scene(r["scene"], r["camera"], r["pose"], "tv", cfg, margin_px=m)
    crop = tv_image_from_window(r["rgb_w"], g, cfg, margin_px=m)
    assert crop.shape == rgb_tv.shape
    assert np.abs(crop - rgb_tv).max() < 1e-4
    depth_w = depth_from_position(r["pos_w"], r["pose"], cfg)
    d = tv_depth_from_window(depth_w, g, cfg, margin_px=m)
    fg = depth_tv < cfg.render.infinite_depth_m
    assert np.array_equal(fg, d < cfg.render.infinite_depth_m)
    assert np.abs(d[fg] - depth_tv[fg]).max() < 1e-4


def test_camera_view_from_window_matches_planar_camera_view(reference):
    r = reference
    cfg, g, camera, pose = r["cfg"], r["g"], r["camera"], r["pose"]
    rgb_cam, depth_cam = render_planar_scene(r["scene"], camera, pose, "camera", cfg)
    warped = camera_view_from_window(r["rgb_w"], g, camera, pose, cfg)
    assert warped.shape == rgb_cam.shape
    mask = smooth_mask(rgb_cam, depth_cam)
    assert mask.mean() > 0.6
    err = np.abs(warped - rgb_cam)[mask]
    assert err.mean() < 1 / 255
    assert np.percentile(err, 99) < 3 / 255
    depth = camera_depth_from_window(depth_from_position(r["pos_w"], pose, cfg), g, camera, pose, cfg)
    rel = np.abs(depth - depth_cam)[mask] / depth_cam[mask]
    assert np.median(rel) < 1e-4
    assert np.mean(rel < 1e-3) > 0.999


def test_scaled_window_render(reference):
    """A window rendered at a reduced size (preset scale) is mapped exactly: same views, coarser samples."""
    r = reference
    cfg, g, camera, pose, m = r["cfg"], r["g"], r["camera"], r["pose"], r["margin"]
    size = render_size(g, 0.5)
    rgb_s, pos_s = render_planar_window(r["scene"], pose, g, cfg, size=size)
    assert rgb_s.shape[:2] == (size[1], size[0])
    rgb_cam, depth_cam = render_planar_scene(r["scene"], camera, pose, "camera", cfg)
    warped = camera_view_from_window(rgb_s, g, camera, pose, cfg)
    mask = smooth_mask(rgb_cam, depth_cam, border=5)
    assert np.abs(warped - rgb_cam)[mask].mean() < 2 / 255
    tv = tv_image_from_window(rgb_s, g, cfg, margin_px=m)
    rgb_tv, depth_tv = render_planar_scene(r["scene"], camera, pose, "tv", cfg, margin_px=m)
    assert tv.shape == rgb_tv.shape
    assert np.abs(tv - rgb_tv)[smooth_mask(rgb_tv, depth_tv, border=5)].mean() < 2 / 255


def test_distorted_camera_view(reference):
    r = reference
    cfg, g, pose = r["cfg"], r["g"], r["pose"]
    barrel = r["camera"].model_copy(update={"dist": [-0.08, 0.02, 0.0, 0.0, 0.0]})
    g_d = window_geometry(barrel, pose, cfg, margin_px=r["margin"])
    rgb_w, _ = render_planar_window(r["scene"], pose, g_d, cfg)
    raw = camera_view_from_window(rgb_w, g_d, barrel, pose, cfg, distort=True)
    pinhole = camera_view_from_window(rgb_w, g_d, barrel, pose, cfg, distort=False)
    ref = apply_distortion(pinhole, barrel)
    H, W = raw.shape[:2]
    inner = np.zeros((H, W), bool)
    inner[H // 8:-H // 8, W // 8:-W // 8] = True
    assert np.abs(raw - ref)[inner].mean() < 1 / 255


def test_point_projection_through_window(cfg):
    """A 3D point seen through window pixel (u - u0, v - v0) lands, after the warp, on project_tv_points."""
    camera, pose = camera_and_pose(cfg, rotation=(0.02, -0.01, 0.005))
    g = window_geometry(camera, pose, cfg)
    from studio.render.window import camera_to_window_maps
    C = pose.camera_center_tv()
    pts = np.array([[0.2, 0.3, -1.0], [-0.3, 0.6, -0.4], [0.1, -0.2, 0.4], [0.0, 0.9, -2.0]])
    s = C[2] / (C[2] - pts[:, 2])
    P = C + s[:, None] * (pts - C)
    u, v = tv_m_to_px(P[:, 0], P[:, 1], cfg)
    cam_px = project_tv_points_undistorted(pts, camera, pose)
    x, y = camera_to_window_maps(g, camera, pose, cfg)
    for (cx, cy), uu, vv in zip(cam_px, u, v):
        xi, yi = int(round(cx)), int(round(cy))
        # The map at the nearest integer pixel, corrected to first order, must point at the window pixel.
        dx = (x[yi, xi + 1] - x[yi, xi - 1]) / 2
        dy = (y[yi + 1, xi] - y[yi - 1, xi]) / 2
        assert x[yi, xi] + dx * (cx - xi) == pytest.approx(uu - g.u0, abs=0.02)
        assert y[yi, xi] + dy * (cy - yi) == pytest.approx(vv - g.v0, abs=0.02)


def test_depth_from_position_background(cfg):
    camera, pose = camera_and_pose(cfg)
    pos = np.zeros((2, 3, 3), np.float32)
    pos[0, 0] = tv_to_blender(np.array([0.1, 0.2, -1.0]))
    pos[1, 1] = np.nan
    z = depth_from_position(pos, pose, cfg)
    C = pose.camera_center_tv()
    assert z[0, 0] == pytest.approx(C[2] + 1.0, abs=1e-5)       # camera looks along -Z
    assert z[0, 1] == cfg.render.infinite_depth_m and z[1, 1] == cfg.render.infinite_depth_m


# ---------------------------------------------------------------------------
# Relight conversions (pure Python)
# ---------------------------------------------------------------------------

def test_blackbody_colours():
    import colour

    for cct in (2700.0, 4000.0, 5600.0, 6504.0, 9000.0):
        rgb = np.asarray(vs_relight.blackbody_rgb(cct))
        assert 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] == pytest.approx(1.0, abs=1e-9)
        xy_ref = colour.temperature.CCT_to_xy_Kang2002(cct)
        assert np.allclose(vs_relight.planckian_xy(cct), xy_ref, atol=1e-6)
    white = np.asarray(vs_relight.blackbody_rgb(6504.0))
    assert np.abs(white - 1.0).max() < 0.06            # the Planckian locus passes close to D65
    warm = vs_relight.blackbody_rgb(2700.0)
    assert warm[0] > warm[1] > warm[2]
    color, gain = vs_relight.light_color_and_gain(2700.0)
    assert max(color) == pytest.approx(1.0) and np.allclose(np.asarray(color) * gain, warm)
