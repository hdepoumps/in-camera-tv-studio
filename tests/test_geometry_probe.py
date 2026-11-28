"""Tests for studio.geometry.probe: synthetic probe marker in front of the pattern, placement instructions."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import geometry_synth as syn  # noqa: E402

from studio.contracts import ProbePosition  # noqa: E402
from studio.geometry.optics import tv_blur_px  # noqa: E402
from studio.geometry.probe import exclusion_zone_tv_px, locate_probe, placement_instructions  # noqa: E402
from studio.i18n import tr  # noqa: E402

CENTER = np.array([0.02, 0.16, 0.34])   # TV frame: 34 cm in front of the panel, towards the top of the TV


def _tv_m_to_px(X, Y, cfg):
    W, H = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    return X / px + (W - 1) / 2, (H - 1) / 2 - Y / py


@pytest.fixture(scope="module")
def probe_scene():
    s = syn.standard_scene()
    cfg = s["cfg"]
    mk = cfg.hardware.probe.marker
    Rm = syn.axis_rotation([0, 1, 0], 12) @ syn.axis_rotation([1, 0, 0], -8)   # marker slightly turned
    obj = syn.marker_object(s["R"], s["t"], CENTER, mk.dictionary, mk.id, mk.size_m, Rm, fx=s["K"][0, 0])
    img = syn.render_tv(s["tv_image"], cfg, s["K"], s["dist"], s["R"], s["t"], objects=[obj], seed=3)
    return s, img


def test_location(probe_scene):
    s, img = probe_scene
    cfg = s["cfg"]
    pos = locate_probe(img, s["camera"], s["pose"], cfg)
    assert pos is not None
    assert np.linalg.norm(np.asarray(pos.position_tv_m) - CENTER) < 0.01
    assert pos.screen_gap_m == pytest.approx(CENTER[2], abs=0.01)
    assert pos.camera_distance_m == pytest.approx(np.linalg.norm(CENTER - s["C"]), abs=0.01)
    poly = np.asarray(pos.exclusion_zone_tv_px, np.float32)
    assert poly.shape[0] >= 16
    # The polygon surrounds the shadow of the probe centre seen from the camera.
    C = s["C"]
    Q = C + (CENTER - C) * (-C[2] / (CENTER[2] - C[2]))
    q = np.array(_tv_m_to_px(Q[0], Q[1], cfg), np.float32)
    assert cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(q[0]), float(q[1])), False) > 0
    pitch = cfg.hardware.tv.pixel_pitch_m[0]
    r_expected = cfg.hardware.probe.exclusion_radius_m * C[2] / (C[2] - CENTER[2]) / pitch
    upper = poly[poly[:, 1] < q[1] - 0.2 * r_expected]          # the sphere shadow (the stand goes downwards)
    r_mean = np.linalg.norm(upper - q, axis=1).mean()
    assert r_mean == pytest.approx(r_expected, rel=0.05)
    # the stand, from the probe down to the floor, is excluded too: the zone reaches the bottom of the panel
    H = cfg.hardware.tv.resolution_px[1]
    assert poly[:, 1].max() > H - 1
    below = poly[poly[:, 1] > q[1] + 1.5 * r_expected]
    w_expected = cfg.hardware.probe.stand_radius_m * C[2] / (C[2] - CENTER[2]) / pitch
    assert below[:, 0].max() - below[:, 0].min() == pytest.approx(2 * w_expected, rel=0.1)


def test_absent(probe_scene):
    s, _ = probe_scene
    assert locate_probe(s["image"], s["camera"], s["pose"], s["cfg"]) is None


def test_degenerate_exclusion_zone(probe_scene):
    s, _ = probe_scene
    C = s["C"]
    assert exclusion_zone_tv_px(C + np.array([0, 0, -0.05]), 0.12, C, s["cfg"]) == []   # camera inside the sphere


def test_instructions(probe_scene):
    s, _ = probe_scene
    cfg = s["cfg"]
    target = cfg.thresholds.tv_blur_target_px
    D = 2.6
    close = ProbePosition(position_tv_m=[0, 0.1, 0.15], camera_distance_m=D - 0.15, screen_gap_m=0.15,
                          exclusion_zone_tv_px=[])
    ins = placement_instructions(close, cfg, camera_to_tv_m=D)
    assert ins[0].text == "Move the chair back by {cm} cm: too close to the screen for moire"
    assert ins[0].level in ("action", "alert") and ins[0].step == "placement"
    cm = ins[0].params["cm"]
    assert tv_blur_px(0.15 + cm / 100, cfg, D - 0.15 - cm / 100) >= target
    assert tv_blur_px(0.15 + (cm - 1) / 100, cfg, D - 0.15 - (cm - 1) / 100) < target
    fr = tr(ins[0].text, "fr", **ins[0].params)
    assert str(cm) in fr and "chaise" in fr.lower()
    good = ProbePosition(position_tv_m=[0, 0.1, 0.40], camera_distance_m=2.2, screen_gap_m=0.40,
                         exclusion_zone_tv_px=[])
    ins = placement_instructions(good, cfg)
    assert ins[0].level == "info" and ins[0].text.startswith("Placement OK")
    behind = ProbePosition(position_tv_m=[0, 0, -0.1], camera_distance_m=2.7, screen_gap_m=-0.1,
                           exclusion_zone_tv_px=[])
    assert placement_instructions(behind, cfg)[0].level == "alert"
