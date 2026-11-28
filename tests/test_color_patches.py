"""Tests for studio.color.patches: extraction through a known homography and a strong known distortion.

The camera image is rendered by an independent inverse map (cv2.undistortPoints, then H⁻¹) from a TV image.
"""
import cv2
import numpy as np
import pytest

from studio.color.patches import (extract_patches, patch_centers_camera, sent_colors, temporal_mean,
                                  tv_to_raw_camera)
from studio.config import load_config
from studio.contracts import CameraModel, Frame, Pattern, PoseResult, TVPose

W_CAM, H_CAM = 1080, 1920


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _homography():
    s = 0.6
    A = np.array([[s, 0.012 * s, 0], [0.006 * s, s, 0], [1.2e-5, 2.5e-5, 1]])
    T_tv = np.array([[1, 0, -1919.5], [0, 1, -1079.5], [0, 0, 1]])
    T_cam = np.array([[1, 0, 540.0], [0, 1, 1300.0], [0, 0, 1]])
    return T_cam @ A @ T_tv


def _camera():
    return CameraModel(width=W_CAM, height=H_CAM, K=[[1400, 0, 539.5], [0, 1400, 959.5], [0, 0, 1]],
                       dist=[-0.25, 0.10, 0.001, -0.0008, 0.0], source="simulation")


@pytest.fixture(scope="module")
def scene(cfg):
    """TV image of adjacent patches, and its camera image rendered by the (independent) inverse transform."""
    W, H = cfg.hardware.tv.resolution_px
    half = cfg.color.patch_size_px / 2
    rng = np.random.default_rng(7)
    tv = np.full((H, W, 3), 0.5, np.float32)
    patches = []
    i = 0
    for v in np.arange((H - 1) / 2 - 480 + half, (H - 1) / 2 + 480, 2 * half):
        for u in np.arange((W - 1) / 2 - 840 + half, (W - 1) / 2 + 840, 2 * half):
            rgb = rng.uniform(0.05, 0.95, 3)
            x0, y0 = int(round(u - half)), int(round(v - half))
            tv[y0:y0 + int(2 * half), x0:x0 + int(2 * half)] = rgb
            patches.append({"center_px": [float(u), float(v)], "half_side_px": float(half), "rgb": rgb.tolist(),
                            "index": i, "top_band": False})
            i += 1
    # one patch outside the camera field (left of the camera image)
    patches.append({"center_px": [200.0, (H - 1) / 2], "half_side_px": float(half), "rgb": [0.5, 0.5, 0.5],
                    "index": i, "top_band": False})
    pattern = Pattern(id=42, name="patches", kind="patches", image=(tv * 255).astype(np.uint8),
                      meta={"patches": patches})

    cam = _camera()
    H_tc = _homography()
    xs, ys = np.meshgrid(np.arange(W_CAM, dtype=np.float64), np.arange(H_CAM, dtype=np.float64))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, cam.K_np(), cam.dist_np(), P=cam.K_np(),
                              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6)).reshape(-1, 2)
    p = np.c_[und, np.ones(len(und))] @ np.linalg.inv(H_tc).T
    tvx = (p[:, 0] / p[:, 2]).reshape(H_CAM, W_CAM).astype(np.float32)
    tvy = (p[:, 1] / p[:, 2]).reshape(H_CAM, W_CAM).astype(np.float32)
    img = cv2.remap(tv, tvx, tvy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.5, 0.5, 0.5))
    return pattern, cam, H_tc, img, (tvx, tvy)


def test_projected_centers(scene):
    """Projected centres map back, through the independent inverse map, onto the TV centres (within 0.1 TV px)."""
    pattern, cam, H_tc, _, (tvx, tvy) = scene
    c = patch_centers_camera(pattern, cam, H_tc)
    expected = np.asarray([p["center_px"] for p in pattern.meta["patches"]])
    inside = (c[:, 0] > 1) & (c[:, 0] < W_CAM - 2) & (c[:, 1] > 1) & (c[:, 1] < H_CAM - 2)
    assert inside.sum() > 50
    for (x, y), (u, v) in zip(c[inside], expected[inside]):
        u_ = cv2.getRectSubPix(tvx, (1, 1), (float(x), float(y)))[0, 0]
        v_ = cv2.getRectSubPix(tvy, (1, 1), (float(x), float(y)))[0, 0]
        assert abs(u_ - u) < 0.1 and abs(v_ - v) < 0.1
    # distortion matters: without it the error exceeds several camera pixels
    no_dist = tv_to_raw_camera(expected, CameraModel(width=W_CAM, height=H_CAM, K=cam.K), H_tc)
    assert np.abs(no_dist[inside] - c[inside]).max() > 20


def test_values_and_validity(cfg, scene):
    pattern, cam, H_tc, img, _ = scene
    rng = np.random.default_rng(8)
    frames = [np.clip(img + rng.normal(0, 0.004, img.shape), 0, 1).astype(np.float32) for _ in range(4)]
    values, valid = extract_patches(frames, pattern, cam, H_tc, cfg)
    sent = sent_colors(pattern)
    assert values.shape == (len(pattern.meta["patches"]), 3) and valid.dtype == bool
    assert not valid[-1]                       # outside the image
    assert valid.sum() > 50
    assert np.abs(values[valid] - sent[valid]).max() < 0.004
    assert np.isnan(values[~valid]).all()


def test_exclusion_zone(cfg, scene):
    pattern, cam, H_tc, img, _ = scene
    c = patch_centers_camera(pattern, cam, H_tc)
    _, valid = extract_patches(img, pattern, cam, H_tc, cfg)
    k = int(np.flatnonzero(valid)[len(np.flatnonzero(valid)) // 2])
    excl = np.zeros((H_CAM, W_CAM), np.uint8)
    cv2.circle(excl, (int(c[k, 0]), int(c[k, 1])), 10, 1, -1)
    _, valid2 = extract_patches(img, pattern, cam, H_tc, cfg, exclusion_cam=excl.astype(bool))
    assert not valid2[k]
    assert valid2.sum() == valid.sum() - 1


def test_accepts_pose_result_and_frames(cfg, scene):
    pattern, cam, H_tc, img, _ = scene
    pose = PoseResult(pose=TVPose(rvec=[0, 0, 0], tvec=[0, 0, 2]), H_tv_to_cam=H_tc.tolist(),
                      reprojection_error_px=0.1, marker_count=24, distance_m=2.0, angles_deg={})
    v1, ok1 = extract_patches(img, pattern, cam, H_tc, cfg)
    frame = Frame(image=(np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), t=0.0, index=0)
    v2, ok2 = extract_patches([frame], pattern.meta, cam, pose, cfg)
    assert np.array_equal(ok1, ok2)
    assert np.abs(v1[ok1] - v2[ok2]).max() < 1.0 / 255


def test_temporal_mean_uint8():
    a = np.zeros((4, 4, 3), np.uint8)
    b = np.full((4, 4, 3), 255, np.uint8)
    assert np.allclose(temporal_mean([a, b]), 0.5)
