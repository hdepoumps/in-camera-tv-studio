"""Tests of the planar reference engine (studio.render.planar)."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import CameraModel, Config, TVPose
from studio.image_io import linear_to_srgb, srgb_to_linear
from studio.render.planar import euler_xyz_matrix, hex_to_rgb, render_planar_scene


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(use_local=False)


def camera_and_pose(cfg: Config, perturbation=(0.0, 0.0, 0.0), offset_x: float = 0.0):
    """Estimated camera and assumed pose (ARCHITECTURE.md §1), with an optional small rotation."""
    tv, cam = cfg.hardware.tv, cfg.hardware.camera
    W, H = cam.resolution_px
    f = cam.focal_px_estimate * H / 1920
    K = [[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]]
    sa = cfg.setup_assumptions
    C = np.array([offset_x, sa.camera_height_m - (tv.active_bottom_height_m + tv.active_area_m[1] / 2),
                  sa.camera_to_presenter_m + sa.presenter_to_screen_m])
    Rp, _ = cv2.Rodrigues(np.asarray(perturbation, dtype=np.float64))
    R = Rp @ np.diag([1.0, -1.0, -1.0])
    t = -R @ C
    rv, _ = cv2.Rodrigues(R)
    return CameraModel(width=W, height=H, K=K), TVPose(rvec=rv.ravel().tolist(), tvec=t.tolist())


def scene_with_planes() -> dict:
    return {
        "version": 1, "id": "test", "name": "test", "brand": "neutral", "description": "",
        "palette": {}, "key_light": {"direction": [0, 1, 1], "color_temperature_k": 5600},
        "background": {"type": "gradient", "top": "#c8d8e8", "bottom": "#e0c8a0"},
        "lights": [{"type": "ambient", "color": "#ffffff", "intensity": 0.5},
                   {"type": "hemisphere", "color": "#ffffff", "ground_color": "#806040", "intensity": 0.3},
                   {"type": "directional", "color": "#ffffff", "intensity": 0.6, "direction": [0.3, -1, -0.5]}],
        "objects": [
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


def tv_to_camera_homography(cfg: Config, camera: CameraModel, pose: TVPose) -> np.ndarray:
    """Exact homography TV pixels -> camera pixels (plane Z = 0), computed independently from the engine."""
    tv = cfg.hardware.tv
    W, H = tv.resolution_px
    px, py = tv.active_area_m[0] / W, tv.active_area_m[1] / H
    M = np.array([[px, 0, -(W - 1) / 2 * px], [0, -py, (H - 1) / 2 * py], [0, 0, 1]])
    R, t = pose.R(), pose.t()
    return camera.K_np() @ np.column_stack([R[:, 0], R[:, 1], t]) @ M


@pytest.mark.parametrize("perturbation", [(0.0, 0.0, 0.0), (0.03, -0.02, 0.015)])
def test_tv_view_matches_camera_view(cfg, perturbation):
    """THE key test: the TV view seen by the camera through the panel equals the camera view."""
    camera, pose = camera_and_pose(cfg, perturbation, offset_x=0.04)
    scene = scene_with_planes()
    rgb_cam, depth_cam = render_planar_scene(scene, camera, pose, "camera", cfg)
    rgb_tv, depth_tv = render_planar_scene(scene, camera, pose, "tv", cfg)
    assert rgb_tv.shape == (2160, 3840, 3) and rgb_cam.shape == (1920, 1080, 3)
    assert rgb_tv.dtype == np.float32 and depth_tv.dtype == np.float32

    Hm = tv_to_camera_homography(cfg, camera, pose)
    W, H = camera.width, camera.height
    reproj = cv2.warpPerspective(rgb_tv, Hm, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
    inside_tv = np.all(reproj >= 0, axis=2)
    # Away from edges: remove colour / depth discontinuities and the TV area outline.
    edges = cv2.Canny(np.ascontiguousarray((rgb_cam * 255).astype(np.uint8)), 5, 15) > 0
    jumps = np.zeros_like(edges)
    ld = np.log(depth_cam)
    jumps[:, 1:] |= np.abs(np.diff(ld, axis=1)) > 0.01
    jumps[1:, :] |= np.abs(np.diff(ld, axis=0)) > 0.01
    kernel = np.ones((7, 7), np.uint8)
    border = cv2.dilate((edges | jumps).astype(np.uint8), kernel) > 0
    zone = (cv2.erode(inside_tv.astype(np.uint8), kernel) > 0) & ~border
    assert zone.sum() > 0.3 * W * H

    err = np.abs(reproj - rgb_cam)[zone]
    assert err.mean() < 1 / 255, err.mean() * 255

    # Depth: the reprojected TV view gives the same camera z.
    depth_reproj = cv2.warpPerspective(depth_tv, Hm, (W, H), flags=cv2.INTER_NEAREST)
    assert np.median(np.abs(depth_reproj - depth_cam)[zone] / depth_cam[zone]) < 1e-3

    # Several objects and the background are present in the compared area.
    inf = cfg.render.infinite_depth_m
    assert (depth_cam[zone] == inf).mean() > 0.05
    assert len(np.unique(np.round(depth_cam[zone][depth_cam[zone] < inf], 1))) >= 3


def test_depth_and_background(cfg):
    camera, pose = camera_and_pose(cfg)
    C = pose.camera_center_tv()
    scene = {"background": {"type": "gradient", "top": "#ffffff", "bottom": "#000000"},
             "objects": [{"id": "p", "type": "plane", "position": [C[0], C[1], -1.0], "size": [0.1, 0.1],
                          "material": {"color": "#336699", "lit": False}}]}
    rgb, depth = render_planar_scene(scene, camera, pose, "camera", cfg)
    K = camera.K_np()
    cx, cy = int(round(K[0, 2])), int(round(K[1, 2]))
    assert depth[cy, cx] == pytest.approx(C[2] + 1.0, rel=1e-5)
    np.testing.assert_allclose(rgb[cy, cx], hex_to_rgb("#336699"), atol=1e-6)
    # Background: top row of the image, known elevation.
    v = 0
    elev = np.degrees(np.arctan((K[1, 2] - v) / K[1, 1]))
    s = np.clip((elev + 30) / 60, 0, 1)
    np.testing.assert_allclose(rgb[v, int(K[0, 2])], [s, s, s], atol=2e-3)
    assert depth[0, 0] == cfg.render.infinite_depth_m
    # Plain colour background at a reduced size.
    rgb2, _ = render_planar_scene({"background": {"type": "color", "top": "#808080"}, "objects": []},
                                  camera, pose, "camera", cfg, 54, 96)
    assert rgb2.shape == (96, 54, 3)
    np.testing.assert_allclose(rgb2, 128 / 255, atol=1e-6)


def test_texture_and_alpha(cfg, tmp_path):
    camera, pose = camera_and_pose(cfg)
    C = pose.camera_center_tv()
    tex = np.zeros((2, 2, 4), np.uint8)
    tex[0, 0] = (255, 0, 0, 255)
    tex[0, 1] = (0, 255, 0, 255)
    tex[1, 0] = (0, 0, 255, 255)
    tex[1, 1] = (255, 255, 255, 0)        # transparent
    cv2.imwrite(str(tmp_path / "t.png"), cv2.cvtColor(tex, cv2.COLOR_RGBA2BGRA))
    side = 0.4
    scene = {"background": {"type": "color", "top": "#808080"},
             "objects": [{"id": "i", "type": "image", "src": "t.png", "position": [C[0], C[1], -1.0],
                          "size": [side, side], "material": {"color": "#ffffff", "lit": False}}]}
    rgb, depth = render_planar_scene(scene, camera, pose, "camera", cfg, folder=tmp_path)
    K = camera.K_np()
    f = K[0, 0] / (C[2] + 1.0)
    q = side / 4 * f      # centre of a quadrant, in pixels
    cx, cy = K[0, 2], K[1, 2]

    def px(dx, dy):
        return rgb[int(round(cy + dy)), int(round(cx + dx))]
    np.testing.assert_allclose(px(-q, -q), [1, 0, 0], atol=1e-2)   # top left
    np.testing.assert_allclose(px(q, -q), [0, 1, 0], atol=1e-2)
    np.testing.assert_allclose(px(-q, q), [0, 0, 1], atol=1e-2)
    np.testing.assert_allclose(px(q, q), [128 / 255] * 3, atol=1e-3)  # alpha 0: background
    assert depth[int(round(cy + q)), int(round(cx + q))] == cfg.render.infinite_depth_m
    # Bilinear sampling: halfway between the red and green texel centres (u = 0.5) -> mix.
    np.testing.assert_allclose(px(0, -q), [0.5, 0.5, 0], atol=2e-2)


def test_group_gltf_and_rotation(cfg):
    camera, pose = camera_and_pose(cfg)
    C = pose.camera_center_tv()
    plane = {"id": "p", "type": "plane", "position": [0.0, 0.0, 0.5], "size": [0.1, 0.1],
             "material": {"color": "#ff8000", "lit": False}}
    # Group rotated 180° around Y: the child at local z +0.5 ends up at z = −0.5 relative to the group.
    scene = {"background": {"type": "color", "top": "#808080"},
             "objects": [{"id": "g", "type": "group", "position": [C[0], C[1], -1.0], "rotation_deg": [0, 180, 0],
                          "children": [plane]},
                         {"id": "m", "type": "gltf", "src": None, "position": [C[0] + 0.3, C[1], -1.0],
                          "fallback": [dict(plane, position=[0, 0, 0],
                                            material={"color": "#00ff80", "lit": False})]}]}
    rgb, depth = render_planar_scene(scene, camera, pose, "camera", cfg)
    K = camera.K_np()
    cx, cy = int(round(K[0, 2])), int(round(K[1, 2]))
    assert depth[cy, cx] == pytest.approx(C[2] + 1.5, rel=1e-5)
    np.testing.assert_allclose(rgb[cy, cx], hex_to_rgb("#ff8000"), atol=1e-6)
    u = int(round(K[0, 2] + 0.3 * K[0, 0] / (C[2] + 1.0)))
    np.testing.assert_allclose(rgb[cy, u], hex_to_rgb("#00ff80"), atol=1e-6)
    # three.js Euler 'XYZ': R = Rx·Ry·Rz
    R = euler_xyz_matrix([10, 20, 30])
    a, b, c = np.radians([10, 20, 30])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    np.testing.assert_allclose(R, Rx @ Ry @ Rz, atol=1e-12)


def test_box_face_depth(cfg):
    """A box seen face on: depth = distance to its front face; a rotated box still hides what is behind."""
    camera, pose = camera_and_pose(cfg)
    C = pose.camera_center_tv()
    scene = {"background": {"type": "color", "top": "#808080"},
             "objects": [{"id": "b", "type": "box", "position": [C[0], C[1], -1.0], "size": [0.2, 0.2, 0.4],
                          "material": {"color": "#2080ff", "lit": False}},
                         {"id": "behind", "type": "plane", "position": [C[0], C[1], -1.5], "size": [1, 1],
                          "material": {"color": "#ff0000", "lit": False}}]}
    rgb, depth = render_planar_scene(scene, camera, pose, "camera", cfg)
    K = camera.K_np()
    cx, cy = int(round(K[0, 2])), int(round(K[1, 2]))
    assert depth[cy, cx] == pytest.approx(C[2] + 1.0 - 0.2, rel=1e-5)
    np.testing.assert_allclose(rgb[cy, cx], hex_to_rgb("#2080ff"), atol=1e-6)


def test_lambert_lighting(cfg):
    camera, pose = camera_and_pose(cfg)
    C = pose.camera_center_tv()
    plane = {"id": "p", "type": "plane", "position": [C[0], C[1], -1.0], "size": [0.2, 0.2],
             "material": {"color": "#8040c0"}}
    K = camera.K_np()
    cx, cy = int(round(K[0, 2])), int(round(K[1, 2]))
    # White ambient light of intensity π → unchanged colour (three.js r155+ BRDF_Lambert: albedo / π).
    s1 = {"background": {"type": "color", "top": "#808080"}, "objects": [plane],
          "lights": [{"type": "ambient", "color": "#ffffff", "intensity": np.pi}]}
    rgb, _ = render_planar_scene(s1, camera, pose, "camera", cfg)
    np.testing.assert_allclose(rgb[cy, cx], hex_to_rgb("#8040c0"), atol=2e-3)
    # Directional light at 60° from the normal: factor cos 60° = 0.5 in linear light.
    a = np.radians(60)
    s2 = dict(s1, lights=[{"type": "directional", "color": "#ffffff", "intensity": np.pi,
                           "direction": [0.0, -np.sin(a), -np.cos(a)]}])
    rgb2, _ = render_planar_scene(s2, camera, pose, "camera", cfg)
    expected = linear_to_srgb(srgb_to_linear(hex_to_rgb("#8040c0")) * 0.5)
    np.testing.assert_allclose(rgb2[cy, cx], expected, atol=2e-3)


def test_material_inheritance_default_and_opacity(cfg):
    camera, pose = camera_and_pose(cfg)
    C = pose.camera_center_tv()
    K = camera.K_np()
    cx, cy = int(round(K[0, 2])), int(round(K[1, 2]))
    f = K[0, 0] / (C[2] + 1.0)
    child = {"id": "c", "type": "plane", "position": [0, 0, 0], "size": [0.1, 0.1]}
    scene = {"background": {"type": "color", "top": "#ffffff"},
             "objects": [
                 {"id": "g", "type": "group", "position": [C[0], C[1], -1.0],
                  "material": {"color": "#2050a0", "lit": False}, "children": [child]},
                 {"id": "d", "type": "plane", "position": [C[0] + 0.2, C[1], -1.0], "size": [0.1, 0.1],
                  "material": {"lit": False}},
                 {"id": "t", "type": "plane", "position": [C[0], C[1], -0.5], "size": [0.05, 0.05],
                  "material": {"color": "#ff0000", "lit": False, "opacity": 0.25}},
                 {"id": "x", "type": "unknown_kind", "position": [0, 0, -1]},
             ]}
    rgb, depth = render_planar_scene(scene, camera, pose, "camera", cfg)
    blue = hex_to_rgb("#2050a0")
    u_d = int(round(K[0, 2] + 0.2 * f))
    np.testing.assert_allclose(rgb[cy, u_d], hex_to_rgb("#a8a8a8"), atol=1e-6)
    np.testing.assert_allclose(rgb[cy, cx], 0.25 * np.array([1, 0, 0]) + 0.75 * blue, atol=1e-5)
    assert depth[cy, cx] == pytest.approx(C[2] + 0.5, rel=1e-5)
    u_b = int(round(K[0, 2] + 0.04 * f))
    np.testing.assert_allclose(rgb[cy, u_b], blue, atol=1e-6)


def test_performance_50_objects(cfg):
    camera, pose = camera_and_pose(cfg)
    rng = np.random.default_rng(0)
    objects = []
    for i in range(50):
        kind = ["plane", "box", "image", "sphere", "cylinder"][i % 5]
        o = {"id": str(i), "type": kind,
             "position": [rng.uniform(-1, 1), rng.uniform(-0.5, 1.5), rng.uniform(-5, -0.3)],
             "rotation_deg": [float(a) for a in rng.uniform(-30, 30, 3)], "material": {"color": "#909090"}}
        if kind in ("plane", "image"):
            o["size"] = [0.5, 0.4]
            if kind == "image":
                o["src"] = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
        elif kind == "box":
            o["size"] = [0.3, 0.2, 0.4]
        elif kind == "sphere":
            o["radius"] = 0.1
        else:
            o["radius"], o["height"] = 0.1, 0.4
        objects.append(o)
    scene = dict(scene_with_planes(), objects=objects)
    t0 = time.perf_counter()
    rgb, depth = render_planar_scene(scene, camera, pose, "camera", cfg)
    elapsed = time.perf_counter() - t0
    print(f"planar 50 objects 1080x1920: {elapsed:.2f} s")
    assert elapsed < 5.0, elapsed
    assert (depth < cfg.render.infinite_depth_m).mean() > 0.1
    assert np.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1


def test_tv_view_guard_band_extends_the_grid_with_the_same_pitch(cfg):
    """With margin m, output pixel (u + m, v + m) is TV pixel (u, v); the band sees beyond the panel edges."""
    from studio.render.planar import ray_matrix
    cam = CameraModel(width=1080, height=1920, K=[[3200, 0, 539.5], [0, 3200, 959.5], [0, 0, 1]])
    pose = TVPose(rvec=[np.pi + 0.05, 0.02, 0.0], tvec=[0.03, 0.2, 2.6])
    A0, C0, W0, H0 = ray_matrix("tv", cam, pose, cfg)
    m = 24
    A, C, W, H = ray_matrix("tv", cam, pose, cfg, margin_px=m)
    assert (W, H) == (W0 + 2 * m, H0 + 2 * m)
    for u, v in ((0, 0), (1234, 567), (W0 - 1, H0 - 1)):
        np.testing.assert_allclose(A @ [u + m, v + m, 1], A0 @ [u, v, 1], atol=1e-12)
    # the first band pixel looks one pitch beyond the top-left pixel
    px, py = cfg.hardware.tv.pixel_pitch_m
    d = A @ [m - 1, m - 1, 1] - A0 @ [0, 0, 1]
    np.testing.assert_allclose(d[:2], [-px, py], atol=1e-12)
