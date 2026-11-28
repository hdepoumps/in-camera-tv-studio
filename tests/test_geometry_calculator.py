"""Tests for studio.geometry.calculator: worked example of the brief, shared regression cases, seam consistency."""
import json
from pathlib import Path

import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import SetupAssumptions
from studio.geometry.calculator import compute, pose_from_assumptions, setup_instructions
from studio.geometry.optics import tv_blur_px
from studio.geometry.seam import compute_seam

CASES = json.loads((Path(__file__).parent / "calculator_cases.json").read_text(encoding="utf-8"))
SCREEN_TOP = 1.486
BRIEF = {"hardware": {"tv": {"resolution_px": [3840, 2160], "active_area_m": [1.660, 0.934],
                             "active_bottom_height_m": SCREEN_TOP - 0.934},
                      "camera": {"resolution_px": [1080, 1920], "focal_mm_equiv": 60.0, "aperture_equiv": 6.3,
                                 "focal_px_estimate": 3200.0}},
         "thresholds": {"tv_blur_min_px": 2.0, "tv_blur_target_px": 3.0, "head_margin_px": 40}}
ASSUMPTIONS = SetupAssumptions(camera_height_m=1.15, camera_to_presenter_m=2.0, presenter_to_screen_m=0.6,
                               head_top_height_m=1.37, head_margin_m=0.05, table_height_m=0.75,
                               camera_to_table_m=1.70)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False, overrides=BRIEF)


def test_worked_example(cfg):
    r = compute(ASSUMPTIONS, cfg)
    assert r.head_on_tv_m == pytest.approx(1.436, abs=1e-3)
    assert r.screen_top_min_m == pytest.approx(1.486, abs=1e-3)
    assert r.screen_top_actual_m == pytest.approx(SCREEN_TOP, abs=1e-9)
    assert r.head_margin_on_tv_m == pytest.approx(SCREEN_TOP - r.head_on_tv_m)
    assert r.field_at_tv_m[0] == pytest.approx(0.8775, abs=1e-4)
    assert r.field_at_tv_m[1] == pytest.approx(1.56, abs=1e-4)
    assert r.tv_blur_px == pytest.approx(6.8, abs=0.1)
    assert r.seam_px == pytest.approx(546, abs=3)
    assert r.seam_pct == pytest.approx(28.4, abs=0.3)
    assert r.min_gap_2px_m == pytest.approx(0.176, abs=0.002)
    assert r.min_gap_3px_m == pytest.approx(0.264, abs=0.002)
    assert r.moire_verdict == "ok"
    assert not r.side_extension_needed
    # Table at 0.75 m, 1.70 m from the camera: y_table = 1.15 − 0.40·2.6/1.7.
    assert r.table_on_tv_m == pytest.approx(1.15 - 0.4 * 2.6 / 1.7, abs=1e-9)
    assert r.table_hides_bottom == (r.table_on_tv_m >= SCREEN_TOP - 0.934)
    assert all(isinstance(s, str) for s in r.instructions)


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_shared_cases(case):
    cfg = load_config(use_local=False, overrides=case["config"])
    r = compute(SetupAssumptions(**case["assumptions"]), cfg)
    tol = CASES["tolerances"]
    got = r.model_dump()
    for key, expected in case["expected"].items():
        if isinstance(expected, (bool, str)):
            assert got[key] == expected, key
        elif isinstance(expected, list):
            assert list(got[key]) == pytest.approx(expected, abs=tol.get(key, tol["default_abs"])), key
        else:
            assert got[key] == pytest.approx(expected, abs=tol.get(key, tol["default_abs"])), key
    texts = [i.text for i in setup_instructions(SetupAssumptions(**case["assumptions"]), cfg)]
    assert texts == case["instruction_texts"]


def test_verdicts_and_chair_instruction(cfg):
    too_close = ASSUMPTIONS.model_copy(update={"presenter_to_screen_m": 0.15, "camera_to_presenter_m": 2.45})
    r = compute(too_close, cfg)
    assert r.moire_verdict == "risk"
    ins = setup_instructions(too_close, cfg)
    chair = [i for i in ins if i.text.startswith("Move the chair back by")]
    assert chair and chair[0].level == "alert"
    cm = chair[0].params["cm"]
    D = 2.6
    assert tv_blur_px(0.15 + cm / 100, cfg, D - 0.15 - cm / 100) >= 3.0
    assert tv_blur_px(0.15 + (cm - 1) / 100, cfg, D - 0.15 - (cm - 1) / 100) < 3.0
    assert f"Move the chair back by {cm} cm" in r.instructions[0]
    borderline = ASSUMPTIONS.model_copy(update={"presenter_to_screen_m": 0.22, "camera_to_presenter_m": 2.38})
    assert compute(borderline, cfg).moire_verdict == "borderline"


def test_head_table_side(cfg):
    a = ASSUMPTIONS.model_copy(update={"head_top_height_m": 1.45})
    r = compute(a, cfg)
    assert r.screen_top_actual_m < r.screen_top_min_m
    texts = [i.text for i in setup_instructions(a, cfg)]
    assert "Raise the TV by {cm} cm" in texts
    r = compute(ASSUMPTIONS.model_copy(update={"table_height_m": 0.60}), cfg)
    assert not r.table_hides_bottom
    assert any(s.startswith("The table does not hide") for s in r.instructions)
    r = compute(ASSUMPTIONS.model_copy(update={"table_height_m": 0.90}), cfg)
    assert r.table_hides_bottom
    r = compute(ASSUMPTIONS.model_copy(update={"camera_to_presenter_m": 4.5}), cfg)
    assert r.side_extension_needed


def test_ok_and_french(cfg):
    good = ASSUMPTIONS.model_copy(update={"table_height_m": 0.90})
    ins = setup_instructions(good, cfg)
    assert [i.text for i in ins] == ["Setup OK: seam, head margin, table and moire are all fine."]
    fr = compute(good, cfg, locale="fr").instructions
    assert fr[0] != ins[0].text and fr[0]
    too_close = ASSUMPTIONS.model_copy(update={"presenter_to_screen_m": 0.15, "camera_to_presenter_m": 2.45})
    fr = compute(too_close, cfg, locale="fr").instructions
    assert "chaise" in fr[0].lower() and "{" not in fr[0]


def test_assumed_pose_consistent(cfg):
    cam, pose = pose_from_assumptions(ASSUMPTIONS, cfg)
    C = pose.camera_center_tv()
    assert np.allclose(C, [0, 1.15 - (SCREEN_TOP - 0.934 + 0.934 / 2), 2.6], atol=1e-12)
    assert np.allclose(pose.R(), np.diag([1.0, -1.0, -1.0]), atol=1e-12)
    assert pose.rvec == pytest.approx([np.pi, 0, 0])
    # Seam projected with the assumed pose (no distortion) = calculator formula.
    seam = compute_seam(cam, pose, cfg)
    assert seam.mean_y_px == pytest.approx(compute(ASSUMPTIONS, cfg).seam_px, abs=1e-6)
    assert seam.tilt_deg == pytest.approx(0.0, abs=1e-9)
    assert not seam.side_edges_visible
