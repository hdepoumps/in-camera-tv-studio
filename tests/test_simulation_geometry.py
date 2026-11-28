"""Virtual studio geometry: own projection, seam, markers readable in the frame."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.patterns.layout import dictionary, geometry_markers, quiet_zone_px, slice_start
from studio.simulation import VirtualStudio
from studio.simulation import truth as T


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def studio(cfg):
    s = VirtualStudio(cfg, seed=3)
    s.noise_enabled = False
    return s


def _project_opencv(tr, P):
    uv, _ = cv2.projectPoints(np.asarray(P, np.float64).reshape(-1, 1, 3), np.asarray(tr.rvec, np.float64),
                              np.asarray(tr.tvec, np.float64), tr.K, tr.dist)
    return uv.reshape(-1, 2)


def _draw_marker(img, dict_name, marker_id, cx, cy, side):
    """Marker centred on (cx, cy) in the slice [y0:y0+side, x0:x0+side] + white quiet zone; returns its corners."""
    x0, y0 = slice_start(cx, side), slice_start(cy, side)
    z = quiet_zone_px(side)
    img[y0 - z:y0 + side + z, x0 - z:x0 + side + z] = 255
    m = cv2.aruco.generateImageMarker(dictionary(dict_name), marker_id, side, borderBits=1)
    img[y0:y0 + side, x0:x0 + side] = m[..., None]
    return np.array([[x0 - 0.5, y0 - 0.5], [x0 + side - 0.5, y0 - 0.5],
                     [x0 + side - 0.5, y0 + side - 0.5], [x0 - 0.5, y0 + side - 0.5]])


def _detect(image_rgb, dict_name):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(dictionary(dict_name), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def _gray_background(cfg):
    W, H = cfg.hardware.tv.resolution_px
    return np.full((H, W, 3), int(round(cfg.patterns.neutral_background[0] * 255)), np.uint8)


def _show_and_capture(studio, img, pattern_id):
    studio.show(img, pattern_id)
    for _ in range(studio.latency_frames + 1):
        frame = studio.capture()
    return frame


def test_default_truth_follows_assumed_pose(cfg):
    tr = T.default_truth(cfg, seed=1)
    setup = cfg.setup_assumptions
    tv = cfg.hardware.tv
    C = tr.center()
    floor_y = -(tv.active_bottom_height_m + tv.active_area_m[1] / 2)
    nominal = np.array([0.0, setup.camera_height_m + floor_y, setup.camera_to_presenter_m + setup.presenter_to_screen_m])
    assert np.all(np.abs(C - nominal)[:2] <= 0.03 + 1e-9)
    assert np.all(np.abs(C - nominal)[:2] >= 0.02 - 1e-9)
    # along Z the camera stands farther than assumed: the focus distance must be measured, not assumed
    lo, hi = T.CAMERA_DISTANCE_OFFSET_M
    assert lo - 1e-9 <= C[2] - nominal[2] <= hi + 1e-9
    assert abs(tr.focus_m - setup.camera_to_presenter_m) > 0.2
    assert tr.f_number == pytest.approx(cfg.hardware.camera.aperture_equiv * T.APERTURE_TRUTH_FACTOR)
    # Rotation: within a few degrees of diag(1, -1, -1).
    dR = tr.R() @ np.diag([1.0, -1.0, -1.0]).T
    angle = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    assert 1.0 < angle < 3.5
    fx_est = cfg.hardware.camera.focal_px_estimate * cfg.hardware.camera.resolution_px[1] / 1920
    assert 0.97 < tr.K[0, 0] / fx_est < 0.995
    assert tr.dist[0] < 0


def test_distortion_round_trip(studio):
    tr = studio.truth
    u = np.array([0.0, 539.5, 1079.0, 13.2, 1000.7])
    v = np.array([0.0, 959.5, 1919.0, 1800.3, 25.1])
    x, y = T.undistort_pixels(tr, u, v)
    xd, yd = T.distort_normalized(tr, x, y)
    assert np.allclose(tr.K[0, 0] * xd + tr.K[0, 2], u, atol=1e-6)
    assert np.allclose(tr.K[1, 1] * yd + tr.K[1, 2], v, atol=1e-6)


def test_own_projection_matches_opencv(studio):
    tr = studio.truth
    rng = np.random.default_rng(1)
    P = np.stack([rng.uniform(-0.8, 0.8, 50), rng.uniform(-0.45, 0.8, 50), rng.uniform(-0.3, 0.6, 50)], axis=1)
    assert np.allclose(T.project(tr, P), _project_opencv(tr, P), atol=1e-6)


def test_true_pose_and_camera_models(studio):
    pose = studio.true_pose()
    cam = studio.true_camera()
    assert cam.source == "simulation"
    assert (cam.width, cam.height) == (studio.truth.width, studio.truth.height)
    assert np.allclose(pose.camera_center_tv(), studio.truth.center())
    assert np.allclose(cam.K_np(), studio.truth.K) and np.allclose(cam.dist_np(), studio.truth.dist)


def test_top_edge_against_analytic_computation(studio):
    tr = studio.truth
    pts, mean_y = studio.true_seam()
    assert len(pts) == tr.width          # the seam crosses the whole image
    assert np.all(np.diff(pts[:, 0]) > 0)
    # Independent computation: for each column, bisection on X along the top edge with cv2.projectPoints.
    w, h = tr.active_area_m
    for col in (0, 270, 540, 811, 1079):
        a, b = -w / 2, w / 2
        for _ in range(60):
            m = 0.5 * (a + b)
            if _project_opencv(tr, [[m, h / 2, 0.0]])[0, 0] < col:
                a = m
            else:
                b = m
        y_ref = _project_opencv(tr, [[0.5 * (a + b), h / 2, 0.0]])[0, 1]
        i = int(np.where(pts[:, 0] == col)[0][0])
        assert abs(pts[i, 1] - y_ref) < 0.02
    assert abs(mean_y - pts[:, 1].mean()) < 1e-9


def test_top_edge_visible_in_the_frame(cfg, studio):
    """The panel / bezel transition in the frame falls on the projected seam (within a pixel)."""
    W, H = cfg.hardware.tv.resolution_px
    frame = _show_and_capture(studio, np.full((H, W, 3), 235, np.uint8), 1)
    img = frame.image[..., 1].astype(np.float64)        # green channel
    pts, _ = studio.true_seam()
    tr = studio.truth
    tv = T.tv_emission(tr, np.full(3, 235 / 255.0))
    bezel = np.full(3, tr.bezel_reflectance * tr.room_illuminance)
    for col in (100, 540, 980):
        y0 = pts[col, 1]
        profile = img[int(y0) - 15:int(y0) + 16, col]
        # Threshold = encoding of the linear midpoint between bezel and panel (local non-uniformity and vignetting).
        yi = int(round(y0))
        mid = 0.5 * (tv * studio._panel_gain[yi + 3, col] + T.panel_ambient(tr) + bezel) * studio.vignetting()[yi, col]
        threshold = float(T.camera_curve(tr, (T.camera_matrix(tr) @ mid)[1])) * 255
        k = np.where((profile[:-1] < threshold) & (profile[1:] >= threshold))[0]
        assert len(k) == 1
        k = k[0]
        y_cross = int(y0) - 15 + k + (threshold - profile[k]) / (profile[k + 1] - profile[k])
        assert abs(y_cross - y0) < 0.75, (col, y_cross, y0)


def test_probe_marker_visible_at_the_right_size(cfg, studio):
    studio.probe_present = True
    try:
        frame = _show_and_capture(studio, _gray_background(cfg), 2)
    finally:
        studio.probe_present = False
    m = cfg.hardware.probe.marker
    det = _detect(frame.image, m.dictionary)
    assert m.id in det
    expected = _project_opencv(studio.truth, T.probe_marker_corners_tv(studio.truth))
    assert np.max(np.linalg.norm(det[m.id] - expected, axis=1)) < 1.5
    side = np.linalg.norm(det[m.id][1] - det[m.id][0])
    z = np.linalg.norm(studio.truth.center() - studio.true_probe_position())
    assert side == pytest.approx(m.size_m * studio.truth.K[0, 0] / z, rel=0.03)


def test_probe_position_can_be_moved(cfg):
    s = VirtualStudio(cfg, seed=8)
    s.noise_enabled = False
    s.latency_frames = 0
    s.probe_present = True
    p = s.probe_position + np.array([0.05, -0.03, 0.04])
    s.probe_position = p
    assert np.allclose(s.true_probe_position(), p)
    s.show(_gray_background(cfg), 1)
    det = _detect(s.capture().image, cfg.hardware.probe.marker.dictionary)
    assert cfg.hardware.probe.marker.id in det
    centre = det[cfg.hardware.probe.marker.id].mean(axis=0)
    assert np.linalg.norm(centre - s.project(p[None])[0]) < 1.0


def _assert_square_where_expected(detected, expected, what=None):
    """Raw OpenCV corners (no linear-light refinement) of a blurred dark square sit slightly inside its true corners
    (about 0.7 px per axis with the panel blur of the simulated lens): the centre must match, the corners within
    1.5 px. The calibration refines them (`studio.geometry.pose.refine_square_corners`)."""
    detected, expected = np.asarray(detected, np.float64), np.asarray(expected, np.float64)
    assert np.linalg.norm(detected.mean(axis=0) - expected.mean(axis=0)) < 0.3, what
    assert np.max(np.linalg.norm(detected - expected, axis=1)) < 1.5, what


def test_pattern_readable_aruco_code(cfg, studio):
    """An ArUco code drawn in the visible part of the panel is detected in the frame."""
    u0, v0, u1, v1 = studio.visible_tv_rect_px(margin_px=150)
    img = _gray_background(cfg)
    c = cfg.patterns.codes
    corners_tv = _draw_marker(img, c.dictionary, 17, 0.5 * (u0 + u1), v0 + c.size_px, c.size_px)
    frame = _show_and_capture(studio, img, 17)
    det = _detect(frame.image, c.dictionary)
    assert 17 in det
    _assert_square_where_expected(det[17], studio.tv_px_to_camera_px(corners_tv))


def test_geometry_markers_detected_at_the_right_corners(cfg, studio):
    """Fully visible markers of the shared grid layout are detected where the truth projects them."""
    img = _gray_background(cfg)
    g = cfg.patterns.geometry_markers
    markers = geometry_markers(cfg)
    for mk in markers:
        p = np.asarray(mk.corners_px)
        _draw_marker(img, g.dictionary, mk.id, p[:, 0].mean(), p[:, 1].mean(), g.size_px)
    frame = _show_and_capture(studio, img, 3)
    det = _detect(frame.image, g.dictionary)
    u0, v0, u1, v1 = studio.visible_tv_rect_px(margin_px=60)
    visible = []
    for mk in markers:
        p = np.asarray(mk.corners_px)
        if np.all((p[:, 0] >= u0) & (p[:, 0] <= u1) & (p[:, 1] >= v0) & (p[:, 1] <= v1)):
            visible.append(mk)
    assert len(visible) >= cfg.geometry.min_markers
    for mk in visible:
        assert mk.id in det
        expected = studio.tv_px_to_camera_px(np.asarray(mk.corners_px))
        _assert_square_where_expected(det[mk.id], expected, mk.id)


def test_panel_blur_consistent_with_thin_lens(cfg, studio):
    # b_TV ≈ f·g / (N·(d_s − f)·p_TV): a few TV pixels at 35 cm from the screen.
    tr = studio.truth
    g = cfg.setup_assumptions.presenter_to_screen_m
    d_s = tr.focus_m
    expected = tr.focal_m * g / (tr.f_number * (d_s - tr.focal_m) * tr.tv_pitch_m()[0])
    assert studio.panel_blur_tv_px() == pytest.approx(expected, rel=0.08)
    assert studio.panel_blur_tv_px() >= cfg.thresholds.tv_blur_min_px
