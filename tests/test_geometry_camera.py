"""Tests for studio.geometry.camera: estimated camera and ChArUco calibration on synthetic views."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import geometry_synth as syn  # noqa: E402

from studio.config import load_config  # noqa: E402
from studio.geometry.camera import (CalibrationError, calibrate_charuco, estimated_camera,  # noqa: E402
                                    normalized_rays, to_gray, undistort_px)
from studio.patterns.layout import charuco_board  # noqa: E402


def test_estimated_camera():
    cfg = load_config(use_local=False)
    c = estimated_camera(cfg)
    K = c.K_np()
    f = cfg.hardware.camera.focal_px_estimate * cfg.hardware.camera.resolution_px[1] / 1920
    assert (c.width, c.height) == tuple(cfg.hardware.camera.resolution_px) and c.source == "estimate"
    assert K[0, 0] == K[1, 1] == pytest.approx(f)
    assert (K[0, 2], K[1, 2]) == ((c.width - 1) / 2, (c.height - 1) / 2)
    assert c.dist == [0.0] * 5
    c = estimated_camera(load_config(use_local=False, overrides={"hardware": {"camera": {
        "resolution_px": [1728, 3072], "focal_px_estimate": 3200.0}}}))
    assert c.K_np()[0, 0] == pytest.approx(3200.0 * 3072 / 1920)
    assert c.K_np()[0, 2] == pytest.approx(863.5)


def test_to_gray():
    rgb = np.zeros((4, 5, 3), np.uint8)
    rgb[..., 1] = 200
    g = to_gray(rgb)
    assert g.shape == (4, 5) and g.dtype == np.uint8
    gf = to_gray(rgb.astype(np.float32) / 255)
    assert np.abs(gf.astype(int) - g.astype(int)).max() <= 1


def test_undistort_roundtrip():
    from studio.contracts import CameraModel
    K = syn.make_K()
    cam = CameraModel(width=1080, height=1920, K=K.tolist(), dist=list(syn.TEST_DIST))
    rng = np.random.default_rng(1)
    xn = rng.uniform(-0.17, 0.17, 50)
    yn = rng.uniform(-0.3, 0.3, 50)
    xd, yd = syn.distort(xn, yn, syn.TEST_DIST)
    raw = np.column_stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])
    n = normalized_rays(raw, cam)
    assert np.abs(n - np.column_stack([xn, yn])).max() * K[0, 0] < 1e-4
    und = undistort_px(raw, cam)
    assert np.abs(und - np.column_stack([K[0, 0] * xn + K[0, 2], K[1, 1] * yn + K[1, 2]])).max() < 1e-4


def _charuco_views(cfg, K, dist):
    b = charuco_board(cfg)
    img = b.board.generateImage(b.size_px, marginSize=0)
    pitch = b.square_m / b.square_px
    center = np.array([b.size_px[0] * pitch / 2, b.size_px[1] * pitch / 2, 0.0])
    views = []
    settings = [(90, 0, 0), (90, 22, 0), (90, -22, 0), (90, 0, 25), (90, 0, -25), (-90, 15, 15),
                (-90, -15, -18), (-90, 18, -12), (0, 0, 0), (0, 20, 10), (0, -20, -10), (90, 10, -20)]
    for k, (roll, ax, ay) in enumerate(settings):
        R = syn.axis_rotation([0, 0, 1], roll) @ syn.axis_rotation([1, 0, 0], ax) @ syn.axis_rotation([0, 1, 0], ay)
        offset = np.array([0.03 * np.sin(k), 0.05 * np.cos(k), 1.75 + 0.05 * (k % 3)])
        t = offset - R @ center
        views.append(syn.render_textured_plane(img, pitch, K, dist, R, t, sigma=1.2, noise=1.0, seed=k))
    return views


def test_charuco_calibration():
    cfg = load_config(use_local=False)
    K = syn.make_K(fx=1600.0, cx=545.2, cy=955.8)
    dist = [-0.10, 0.08, 0.0008, -0.0005, 0.0]
    cam, rms = calibrate_charuco(_charuco_views(cfg, K, dist), cfg)
    Ke = cam.K_np()
    assert cam.source == "charuco" and cam.rms_px == rms and rms < 0.5
    assert (cam.width, cam.height) == (1080, 1920)
    assert Ke[0, 0] == pytest.approx(1600.0, rel=0.003) and Ke[1, 1] == pytest.approx(1600.0, rel=0.003)
    assert abs(Ke[0, 2] - 545.2) < 3 and abs(Ke[1, 2] - 955.8) < 3
    # Distortion: compare the displacement on a grid of points (more meaningful than the coefficients).
    u, v = np.meshgrid(np.linspace(0, 1079, 7), np.linspace(0, 1919, 9))
    xn, yn = (u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1]
    xv, yv = syn.distort(xn, yn, dist)
    xe, ye = syn.distort(xn, yn, cam.dist)
    assert np.max(np.hypot(xv - xe, yv - ye)) * 1600 < 1.0


def test_calibration_fails_without_board():
    cfg = load_config(use_local=False)
    gray = [np.full((1920, 1080, 3), 128, np.uint8)] * 4
    with pytest.raises(CalibrationError) as e:
        calibrate_charuco(gray, cfg)
    assert e.value.params["usable"] == 0 and e.value.params["total"] == 4
    with pytest.raises(CalibrationError):
        calibrate_charuco([], cfg)
