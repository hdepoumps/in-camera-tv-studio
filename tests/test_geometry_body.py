"""Tests for studio.geometry.body (OpenCV fallback; MediaPipe is not installed here)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import geometry_synth as syn  # noqa: E402

from studio.contracts import Seam  # noqa: E402
from studio.geometry import body  # noqa: E402
from studio.geometry.body import analyze_body, head_margin_px, head_top_from_face  # noqa: E402
from studio.geometry.pose import project_tv_points  # noqa: E402
from studio.geometry.seam import compute_seam, seam_y_at  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    s = syn.standard_scene()
    return s, compute_seam(s["camera"], s["pose"], s["cfg"])


def test_no_person(scene):
    s, seam = scene
    r = analyze_body(s["image"], seam, s["camera"], s["pose"], s["cfg"])
    assert r.method in ("opencv_haar", "mediapipe")
    assert not r.person_detected and r.head_top_px is None and r.margin_px is None
    assert r.tv_bottom_hidden is None     # bottom of the TV in the image, no expected image: unknown


def test_simulated_face(scene, monkeypatch):
    s, seam = scene
    monkeypatch.setattr(body, "_faces_mediapipe", lambda img: None)
    monkeypatch.setattr(body, "_faces_opencv", lambda img: [(500.0, 800.0, 100.0, 120.0), (10, 10, 20, 20)])
    r = analyze_body(s["image"], seam, s["camera"], s["pose"], s["cfg"])
    assert r.person_detected and r.method == "opencv_haar"
    assert r.head_top_px == pytest.approx(800 - body.HEAD_TOP_RATIO * 120)
    assert r.margin_px == pytest.approx((800 - body.HEAD_TOP_RATIO * 120) - seam_y_at(seam, 550.0))
    assert r.margin_px > 0          # head below the seam


def test_no_detector(scene, monkeypatch):
    s, seam = scene
    monkeypatch.setattr(body, "_faces_mediapipe", lambda img: None)
    monkeypatch.setattr(body, "_faces_opencv", lambda img: None)
    r = analyze_body(s["image"], seam, s["camera"], s["pose"], s["cfg"])
    assert r.method == "none" and not r.person_detected


def test_helpers():
    x, h = head_top_from_face((10.0, 100.0, 40.0, 50.0), 0.5)
    assert (x, h) == (30.0, 75.0)
    seam = Seam(points_px=[[-0.5, 100.0], [99.5, 120.0]], mean_y_px=110.0, tilt_deg=11.3)
    assert head_margin_px(49.5, 130.0, seam) == pytest.approx(20.0)
    assert head_margin_px(49.5, 90.0, seam) == pytest.approx(-20.0)


def test_tv_bottom_hidden_by_table(scene):
    s, seam = scene
    expected = s["image"]
    r = analyze_body(s["image"], seam, s["camera"], s["pose"], s["cfg"], expected_tv_image=expected)
    assert r.tv_bottom_hidden is False
    # A textured "table" hides the bottom of the screen.
    h = s["cfg"].hardware.tv.active_area_m[1]
    y_bottom = project_tv_points(np.array([[0.0, -h / 2, 0.0]]), s["camera"], s["pose"])[0, 1]
    img = s["image"].copy()
    y0 = int(y_bottom) - 120
    rng = np.random.default_rng(5)
    wood = np.clip(rng.normal(0, 25, (img.shape[0] - y0, img.shape[1], 1)) + [150, 110, 70], 0, 255)
    img[y0:] = wood.astype(np.uint8)
    r = analyze_body(img, seam, s["camera"], s["pose"], s["cfg"], expected_tv_image=expected)
    assert r.tv_bottom_hidden is True
    with pytest.raises(ValueError):
        analyze_body(img, seam, s["camera"], s["pose"], s["cfg"], expected_tv_image=expected[:100])


def test_tv_bottom_out_of_frame(scene):
    s, seam = scene
    cfg = s["cfg"]
    R, t, _ = syn.true_pose(cfg, pitch=-12.0)   # camera looking higher: the bottom of the TV leaves the frame
    pose = syn.pose_of(R, t)
    h = cfg.hardware.tv.active_area_m[1]
    assert project_tv_points(np.array([[0, -h / 2, 0.0]]), s["camera"], pose)[0, 1] > s["camera"].height
    r = analyze_body(s["image"], seam, s["camera"], pose, cfg)
    assert r.tv_bottom_hidden is True
