"""Blender window camera, colour and position pass, checked by real renders (ARCHITECTURE.md §11).

Skipped when Blender is missing (`render.blender.executable`, set in config/local.yaml). A tiny scene is rendered
through `BlenderEngine`: small emissive spheres at known 3D points behind and in front of the panel and above it,
plus an emissive plane of a known colour, on a black world. The window is rendered at a reduced size (the mapping
stays exact at any scale) so each render takes seconds.

- sphere centroids in the window image = centre of the ellipse where the sphere's tangent cone from C meets the
  plane Z = 0 (≈ the TV-plane intersection of the ray from C to the centre), ≤ 0.1 window pixel;
- after `camera_view_from_window`: centroids = `project_tv_points_undistorted` (≤ 0.1 camera pixel);
- the plane comes out with the same 8-bit sRGB value (±1) through the 16-bit PNG; its Position pass gives the
  ray / plane intersection (≤ 1 mm).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import CameraModel, Config, TVPose
from studio.geometry.calculator import pose_from_assumptions
from studio.geometry.pose import pose_from_rt, project_tv_points_undistorted
from studio.image_io import srgb_to_linear
from studio.render.blender import BlenderEngine, find_blender
from studio.render.window import blender_to_tv, camera_view_from_window

SCALE = 0.5                  # window rendered at half the TV pitch: 1 render pixel = 2 TV pixels
SPHERE_RADIUS_PX = 7.0       # apparent radius of the test spheres in render pixels
TOLERANCE_PX = 0.1
PLANE_COLOR = (200, 120, 60)
PLANE_CENTER = (0.30, 0.45, -0.20)
PLANE_SIZE = (0.12, 0.08)
FAR_Z = -5.0                 # far plane: its projection on the panel plane is centred at FAR_PROJECTION
FAR_PROJECTION = (0.6, -0.3)
FAR_PROJECTION_SIZE = 0.1
EEVEE_RELATIVE_POSITION = 1e-3   # EEVEE stores the Position pass in half floats (relative step 2^-11)
POINTS = [                   # TV frame, metres
    (0.15, 0.25, -0.6), (-0.25, -0.2, -0.3), (0.3, -0.4, -1.5), (-0.1, 0.05, -2.5),   # behind the panel
    (0.12, -0.15, 0.5), (-0.15, 0.3, 0.8),                                            # in front of it
    (0.05, 0.75, -0.8), (-0.25, 0.75, -0.3),                                           # above the panel
    (-0.7, 0.0, -0.3),                                                                 # outside the camera field
]


@pytest.fixture(scope="module")
def cfg() -> Config:
    c = load_config()
    if find_blender(c) is None:
        pytest.skip(f"Blender not found ({c.render.blender.executable}): set render.blender.executable "
                    "in config/local.yaml")
    return c


def camera_and_pose(cfg: Config) -> tuple[CameraModel, TVPose]:
    """Assumed pose with a small rotation and offset (a non-trivial warp)."""
    camera, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    Rp, _ = cv2.Rodrigues(np.array([0.02, -0.015, 0.01]))
    R = Rp @ pose.R()
    C = pose.camera_center_tv() + np.array([0.03, -0.02, -0.1])
    return camera, pose_from_rt(R, -R @ C)


def far_plane(C: np.ndarray) -> tuple[list[float], list[float]]:
    s = C[2] / (C[2] - FAR_Z)
    centre = [C[0] + (FAR_PROJECTION[0] - C[0]) / s, C[1] + (FAR_PROJECTION[1] - C[1]) / s, FAR_Z]
    return centre, [FAR_PROJECTION_SIZE / s] * 2


def sphere_radius(P: np.ndarray, C: np.ndarray, cfg: Config) -> float:
    pitch = cfg.hardware.tv.pixel_pitch_m[0] / SCALE
    return SPHERE_RADIUS_PX * pitch * (C[2] - P[2]) / C[2]


def ellipse_centre(M: np.ndarray, C: np.ndarray, P: np.ndarray, r: float) -> np.ndarray:
    """Centre of the conic where the tangent cone (apex C) of the sphere (P, r) meets an image plane whose rays
    are v = M·[x, y, 1] (the image of a sphere is an ellipse; its centroid is this centre)."""
    a = (P - C) / np.linalg.norm(P - C)
    cos2 = 1.0 - (r / np.linalg.norm(P - C)) ** 2
    Q = M.T @ (np.outer(a, a) - cos2 * np.eye(3)) @ M
    return np.linalg.solve(Q[:2, :2], -Q[:2, 2])


def centroid(lin: np.ndarray, x: float, y: float, half: int) -> tuple[float, float, float]:
    x0, y0 = int(round(x)), int(round(y))
    w = lin[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1].astype(np.float64)
    yy, xx = np.mgrid[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
    s = w.sum()
    return (w * xx).sum() / s, (w * yy).sum() / s, s


@pytest.fixture(scope="module")
def scene_folder(tmp_path_factory, cfg) -> Path:
    camera, pose = camera_and_pose(cfg)
    C = pose.camera_center_tv()
    root = tmp_path_factory.mktemp("blender_scenes")
    points = [{"position_tv": list(P), "radius": sphere_radius(np.asarray(P), C, cfg)} for P in POINTS]
    scene = {"version": 1, "id": "camera-test", "name": "camera test", "brand": "neutral", "description": "",
             "blender": {"loop_frames": 1, "fps": 25, "test_points": points,
                         "test_planes": [{"center_tv": list(PLANE_CENTER), "size": list(PLANE_SIZE),
                                          "color": [c / 255 for c in PLANE_COLOR]},
                                         {"center_tv": far_plane(C)[0], "size": far_plane(C)[1],
                                          "color": "#808080"}],
                         "world": {"color": "#000000", "strength": 0.0}}}
    (root / "camera-test").mkdir()
    (root / "camera-test" / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    return root


@pytest.fixture(scope="module", params=["preview", "final"])
def render(request, cfg, scene_folder):
    """One small render per preset: EEVEE (preview) and Cycles (final)."""
    c = cfg.model_copy(update={"scenes": cfg.scenes.model_copy(update={"folder": str(scene_folder)})})
    camera, pose = camera_and_pose(c)
    eng = BlenderEngine(c)
    result = eng.render_window_sequence("camera-test", camera, pose, preset=request.param,
                                        out_folder=scene_folder / f"out-{request.param}", margin_px=4, scale=SCALE)
    rgb, pos = eng.load_window_frame(result, 0)
    info = json.loads((Path(result.folder) / "result.json").read_text(encoding="utf-8"))
    return dict(cfg=c, camera=camera, pose=pose, result=result, rgb=rgb, pos=pos, info=info, preset=request.param)


def _window_px_of_plane_point(cfg, g, sx, sy, X, Y):
    """Plane metres -> render image pixels of the window."""
    Wtv, Htv = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    u = X / px + (Wtv - 1) / 2
    v = (Htv - 1) / 2 - Y / py
    return (u - g.u0 + 0.5) * sx - 0.5, (v - g.v0 + 0.5) * sy - 0.5


def test_blender_self_check(render):
    """Inside Blender, world_to_camera_view agrees with the intrinsics (lens / shift / pixel aspect)."""
    assert render["info"]["camera_check_px"] < 1e-3
    assert render["info"]["blender_version"]


def test_sphere_centroids_in_window(render):
    cfg, pose, g, rgb = render["cfg"], render["pose"], render["result"].window, render["rgb"]
    C = pose.camera_center_tv()
    sx, sy = rgb.shape[1] / g.width, rgb.shape[0] / g.height
    lin = srgb_to_linear(rgb).mean(axis=2)
    M_plane = np.array([[1.0, 0, -C[0]], [0, 1.0, -C[1]], [0, 0, -C[2]]])
    errors, plain = [], []
    for P in map(np.asarray, POINTS):
        r = sphere_radius(P, C, cfg)
        X, Y = ellipse_centre(M_plane, C, P, r)
        x, y = _window_px_of_plane_point(cfg, g, sx, sy, X, Y)
        cx, cy, mass = centroid(lin, x, y, int(2 * SPHERE_RADIUS_PX + 4))
        assert mass > 50, f"sphere {P} not found"
        # Window coordinates (TV-pixel units): i = (i' + 0.5) / s - 0.5.
        errors.append(np.hypot((cx - x) / sx, (cy - y) / sy))
        s = C[2] / (C[2] - P[2])
        Xi, Yi = C[0] + s * (P[0] - C[0]), C[1] + s * (P[1] - C[1])     # ray / plane intersection
        xi, yi = _window_px_of_plane_point(cfg, g, sx, sy, Xi, Yi)
        plain.append(np.hypot((cx - xi) / sx, (cy - yi) / sy))
    print(f"{render['preset']}: window centroid error max {max(errors):.4f} px (vs ray intersection "
          f"{max(plain):.4f} px)")
    assert max(errors) <= TOLERANCE_PX
    assert max(plain) <= TOLERANCE_PX


def test_sphere_centroids_in_camera_view(render):
    cfg, camera, pose, g, rgb = render["cfg"], render["camera"], render["pose"], render["result"].window, render["rgb"]
    C = pose.camera_center_tv()
    view = camera_view_from_window(rgb, g, camera, pose, cfg)
    assert view.shape == (camera.height, camera.width, 3)
    lin = srgb_to_linear(view).mean(axis=2)
    M_cam = pose.R().T @ np.linalg.inv(camera.K_np())
    expected = project_tv_points_undistorted(np.asarray(POINTS), camera, pose)
    checked, errors, plain = 0, [], []
    for P, e in zip(map(np.asarray, POINTS), expected):
        r = sphere_radius(P, C, cfg)
        half = int(4 * SPHERE_RADIUS_PX / SCALE * camera.K_np()[0, 0] / (C[2] / cfg.hardware.tv.pixel_pitch_m[0]))
        if not (half < e[0] < camera.width - half and half < e[1] < camera.height - half):
            continue
        cx, cy, mass = centroid(lin, e[0], e[1], half)
        assert mass > 50
        x, y = ellipse_centre(M_cam, C, P, r)
        errors.append(np.hypot(cx - x, cy - y))
        plain.append(np.hypot(cx - e[0], cy - e[1]))
        checked += 1
    print(f"{render['preset']}: camera centroid error max {max(errors):.4f} px (vs project_tv_points_undistorted "
          f"{max(plain):.4f} px), {checked} spheres")
    assert checked >= 7
    assert max(errors) <= TOLERANCE_PX
    assert max(plain) <= TOLERANCE_PX


def _plane_block(render, half=4, centre=PLANE_CENTER):
    cfg, g, rgb = render["cfg"], render["result"].window, render["rgb"]
    pose = render["pose"]
    C = pose.camera_center_tv()
    sx, sy = rgb.shape[1] / g.width, rgb.shape[0] / g.height
    P = np.asarray(centre)
    s = C[2] / (C[2] - P[2])
    x, y = _window_px_of_plane_point(cfg, g, sx, sy, C[0] + s * (P[0] - C[0]), C[1] + s * (P[1] - C[1]))
    xi, yi = int(round(x)), int(round(y))
    return xi, yi, half, sx, sy


def test_emissive_plane_colour(render):
    xi, yi, half, _, _ = _plane_block(render)
    block = render["rgb"][yi - half:yi + half + 1, xi - half:xi + half + 1]
    values = np.rint(block * 255).reshape(-1, 3)
    assert np.abs(values - np.asarray(PLANE_COLOR)).max() <= 1


def _position_error(render, centre):
    """Max |Position pass - ray / plane intersection| (metres) on the interior of the plane at `centre`."""
    cfg, g, pos, pose = render["cfg"], render["result"].window, render["pos"], render["pose"]
    xi, yi, half, sx, sy = _plane_block(render, centre=centre)
    C = pose.camera_center_tv()
    jj, ii = np.mgrid[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(np.float64)
    Wtv, Htv = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    u = (ii + 0.5) / sx - 0.5 + g.u0
    v = (jj + 0.5) / sy - 0.5 + g.v0
    d = np.stack([(u - (Wtv - 1) / 2) * px - C[0], ((Htv - 1) / 2 - v) * py - C[1], np.full_like(u, -C[2])], -1)
    t = (centre[2] - C[2]) / d[..., 2]
    expected = C + t[..., None] * d
    got = blender_to_tv(pos[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(np.float64))
    return float(np.abs(got - expected).max()), float(np.linalg.norm(expected, axis=-1).max())


def test_position_pass(render):
    """Position pass on the plane interior = intersection of each pixel's ray with the plane: ≤ 1 mm near the
    panel (both engines); far away (5 m behind the panel) ≤ 1 mm with Cycles, half-float precision with EEVEE."""
    err, _ = _position_error(render, PLANE_CENTER)
    far_err, far_norm = _position_error(render, far_plane(render["pose"].camera_center_tv())[0])
    print(f"{render['preset']}: position error max {err * 1000:.4f} mm (near plane), "
          f"{far_err * 1000:.4f} mm at {far_norm:.2f} m (far plane)")
    assert err <= 1e-3
    if render["info"]["settings"]["engine"] == "CYCLES":
        assert far_err <= 1e-3
    else:
        assert far_err <= EEVEE_RELATIVE_POSITION * far_norm
    assert np.all(render["pos"][:3, :3] == 0), "the background has an empty position"
