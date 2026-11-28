"""Tests for studio.geometry.pose on a synthetic geometry pattern (known pose, K and distortion)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import geometry_synth as syn  # noqa: E402

from studio.geometry.pose import (PoseError, detect_tv_markers, estimate_tv_pose, homography_from_pose,  # noqa: E402
                                  pose_angles, project_tv_points, project_tv_points_undistorted)
from studio.patterns.layout import geometry_markers  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return syn.standard_scene()


@pytest.fixture(scope="module")
def detections(scene):
    return detect_tv_markers(scene["image"], scene["cfg"])


def _rotation_error_deg(Ra, Rb) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra @ Rb.T)[0])))


def test_detection_subpixel(scene, detections):
    cfg = scene["cfg"]
    assert len(detections) >= cfg.geometry.min_markers
    assert [i for i, _ in detections] == sorted(i for i, _ in detections)
    table = {m.id: np.asarray(m.corners_px) for m in geometry_markers(cfg)}
    for i, corners in detections:
        assert corners.shape == (4, 2)
        truth = syn.project(syn.tv_px_to_m3(table[i], cfg), scene["K"], scene["dist"], scene["R"], scene["t"])
        assert np.abs(corners - truth).max() < 0.5, f"marker {i}"


def test_pose_accuracy(scene, detections):
    res = estimate_tv_pose(detections, scene["camera"], scene["cfg"])
    C = res.pose.camera_center_tv()
    assert np.linalg.norm(C - scene["C"]) <= 0.002
    assert _rotation_error_deg(res.pose.R(), scene["R"]) <= 0.1
    assert res.reprojection_error_px < 0.5
    assert res.marker_count == len(detections)
    assert res.distance_m == pytest.approx(scene["C"][2], abs=0.002)
    truth = pose_angles(scene["R"])
    for k in ("yaw", "pitch", "roll"):
        assert res.angles_deg[k] == pytest.approx(truth[k], abs=0.1)


def test_homography(scene, detections):
    cfg = scene["cfg"]
    res = estimate_tv_pose(detections, scene["camera"], cfg)
    H = np.asarray(res.H_tv_to_cam)
    table = {m.id: np.asarray(m.corners_px) for m in geometry_markers(cfg)}
    pts = np.vstack([table[i] for i, _ in detections])
    u = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 9)
    v = np.linspace(pts[:, 1].min(), pts[:, 1].max(), 9)
    uv = np.array([[a, b] for a in u for b in v])
    p = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), H).reshape(-1, 2)
    P = syn.tv_px_to_m3(uv, cfg) @ scene["R"].T + scene["t"]
    truth = (P @ scene["K"].T)[:, :2] / P[:, 2:3]          # undistorted pinhole pixels
    assert np.abs(p - truth).max() < 0.5
    Ha = homography_from_pose(scene["camera"], scene["pose"], cfg)
    pa = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), Ha).reshape(-1, 2)
    assert np.abs(pa - truth).max() < 1e-6


def test_project_tv_points(scene):
    pts = np.array([[0.1, 0.2, 0.0], [-0.3, -0.1, 0.0], [0.0, 0.4, -0.5]])
    p = project_tv_points(pts, scene["camera"], scene["pose"])
    truth = syn.project(pts, scene["K"], scene["dist"], scene["R"], scene["t"])
    assert p.shape == (3, 2) and np.abs(p - truth).max() < 1e-6
    pu = project_tv_points_undistorted(pts, scene["camera"], scene["pose"])
    truth_u = syn.project(pts, scene["K"], [0.0] * 5, scene["R"], scene["t"])
    assert np.abs(pu - truth_u).max() < 1e-9
    assert project_tv_points(np.zeros((0, 3)), scene["camera"], scene["pose"]).shape == (0, 2)


def test_clean_failure(scene, detections):
    cfg = scene["cfg"]
    n = cfg.geometry.min_markers
    with pytest.raises(PoseError) as e:
        estimate_tv_pose(detections[: n - 1], scene["camera"], cfg)
    assert e.value.params == {"found": n - 1, "required": n}
    assert "{found}" in e.value.text and str(n - 1) in str(e.value)
    with pytest.raises(PoseError):
        estimate_tv_pose([], scene["camera"], cfg)
    # Unknown ids are ignored.
    with pytest.raises(PoseError):
        estimate_tv_pose([(999, c) for _, c in detections], scene["camera"], cfg)


def test_outlier_rejection(scene, detections):
    damaged = list(detections)
    i0, c0 = damaged[0]
    damaged[0] = (i0, c0 + np.array([[25.0, -10.0], [25.0, -10.0], [20.0, -12.0], [25.0, -10.0]]))
    res = estimate_tv_pose(damaged, scene["camera"], scene["cfg"])
    assert res.marker_count == len(detections) - 1
    assert np.linalg.norm(res.pose.camera_center_tv() - scene["C"]) <= 0.002


def test_no_markers_on_blank_image(scene):
    assert detect_tv_markers(np.full((1920, 1080, 3), 128, np.uint8), scene["cfg"]) == []


def test_angle_conventions(scene):
    cfg = scene["cfg"]
    assert all(abs(v) < 1e-9 for v in pose_angles(syn.R0).values())
    # Camera turned to its right (towards the TV's +X) -> the TV is seen with a negative yaw.
    R, _, _ = syn.true_pose(cfg, yaw=5.0, pitch=0.0, roll=0.0)
    a = pose_angles(R)
    assert a["yaw"] == pytest.approx(-5.0, abs=1e-9) and abs(a["pitch"]) < 1e-9 and abs(a["roll"]) < 1e-9
    # Camera looking up -> TV pitch negative.
    R, _, _ = syn.true_pose(cfg, yaw=0.0, pitch=4.0, roll=0.0)
    a = pose_angles(R)
    assert abs(a["yaw"]) < 1e-9 and a["pitch"] == pytest.approx(-4.0, abs=1e-9)
    # The synthetic roll rotates image coordinates by +roll (x towards y): the TV appears rotated clockwise.
    R, t, _ = syn.true_pose(cfg, yaw=0.0, pitch=0.0, roll=3.0)
    a = pose_angles(R)
    assert a["roll"] == pytest.approx(3.0, abs=1e-9)
    # The roll sign matches the image: the TV top edge goes down to the right when roll > 0.
    p = syn.project(np.array([[-0.2, 0.4, 0.0], [0.2, 0.4, 0.0]]), scene["K"], [0.0] * 5, R, t)
    assert p[1, 1] > p[0, 1]
