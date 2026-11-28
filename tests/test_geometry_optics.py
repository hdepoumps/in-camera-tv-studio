"""Tests for studio.geometry.optics: regressions from the brief and consistency of the formulas."""
import numpy as np
import pytest

from studio.config import load_config
from studio.geometry.camera import estimated_camera
from studio.geometry.optics import (coc_camera_px, extension_blur_camera_px, extension_blur_function,
                                    gap_for_tv_blur, gap_for_tv_blur_fixed_tv, render_blur_function,
                                    render_blur_tv_px, tv_blur_px, tv_pitch_m)

BRIEF = {"hardware": {"tv": {"resolution_px": [3840, 2160], "active_area_m": [1.660, 0.934]},
                      "camera": {"resolution_px": [1080, 1920], "focal_mm_equiv": 60.0, "aperture_equiv": 6.3,
                                 "focal_px_estimate": 3200.0}},
         "setup_assumptions": {"camera_to_presenter_m": 2.0, "presenter_to_screen_m": 0.6}}


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False, overrides=BRIEF)


def test_tv_blur_regression(cfg):
    assert tv_blur_px(0.60, cfg, 2.0) == pytest.approx(6.8, abs=0.1)
    assert tv_blur_px(0.18, cfg, 2.0) == pytest.approx(2.05, abs=0.05)
    assert tv_blur_px(0.26, cfg, 2.0) == pytest.approx(2.95, abs=0.05)
    assert tv_blur_px(0.60, cfg) == pytest.approx(tv_blur_px(0.60, cfg, 2.0))   # default d_s from assumptions
    assert tv_blur_px(0.60, cfg, 2.0) == pytest.approx(600 / 88, rel=0.01)       # ≈ g[mm] / 88
    g = np.array([0.18, 0.26, 0.60])
    b = tv_blur_px(g, cfg, 2.0)
    assert isinstance(b, np.ndarray) and np.allclose(b, [tv_blur_px(float(x), cfg, 2.0) for x in g])
    assert isinstance(tv_blur_px(0.3, cfg), float)


def test_min_gap_regression(cfg):
    assert gap_for_tv_blur(2.0, cfg, 2.0) == pytest.approx(0.176, abs=0.002)
    assert gap_for_tv_blur(3.0, cfg, 2.0) == pytest.approx(0.264, abs=0.002)
    g = np.array([0.1, 0.3, 0.5])
    assert np.allclose(gap_for_tv_blur(tv_blur_px(g, cfg, 2.0), cfg, 2.0), g)


def test_gap_with_fixed_tv(cfg):
    D = 2.6
    g = gap_for_tv_blur_fixed_tv(3.0, cfg, D)
    assert tv_blur_px(g, cfg, D - g) == pytest.approx(3.0, rel=1e-9)


def test_coc_consistent_with_tv_blur(cfg):
    cam = estimated_camera(cfg)
    fx = cam.K_np()[0, 0]
    D, S = 2.6, 2.0
    # The panel blur at D seen in camera pixels = b_TV · p_TV / D · fx.
    expected = tv_blur_px(D - S, cfg, S) * tv_pitch_m(cfg) / D * fx
    assert coc_camera_px(D, S, cfg, cam) == pytest.approx(expected, rel=1e-9)
    assert coc_camera_px(S, S, cfg) == pytest.approx(0.0, abs=1e-12)
    Z = np.array([1.0, 2.0, 5.0, np.inf])
    b = coc_camera_px(Z, S, cfg)
    assert b.shape == (4,) and np.all(np.isfinite(b)) and b[1] == 0
    assert b[3] > b[2]
    f, N = 0.06, 6.3
    assert b[3] == pytest.approx(f * f / (N * (S - f)) * fx / f)
    # Camera with another fx: proportional.
    cam2 = cam.model_copy(update={"K": [[2 * fx, 0, cam.K[0][2]], [0, 2 * fx, cam.K[1][2]], [0, 0, 1]]})
    assert coc_camera_px(5.0, S, cfg, cam2) == pytest.approx(2 * coc_camera_px(5.0, S, cfg, cam))


def test_render_blur(cfg):
    cam = estimated_camera(cfg)
    fx = cam.K_np()[0, 0]
    D, S = 2.6, 2.0
    # At the panel depth nothing to add; between focus and panel neither (b < b_TV).
    assert render_blur_tv_px(D, cfg, cam, D, S) == pytest.approx(0.0, abs=1e-9)
    assert render_blur_tv_px(2.3, cfg, cam, D, S) == 0.0
    Z = np.array([3.0, 5.0, 20.0, 1000.0])
    br = render_blur_tv_px(Z, cfg, cam, D, S)
    assert np.all(np.diff(br) > 0)
    # Recomposition: b_render (in camera pixels) ⊕ b_TV = b(Z).
    br_cam = br * tv_pitch_m(cfg) * fx / D
    b_tv = coc_camera_px(D, S, cfg, cam)
    assert np.allclose(np.sqrt(br_cam ** 2 + b_tv ** 2), coc_camera_px(Z, S, cfg, cam), rtol=1e-9)
    assert np.allclose(extension_blur_camera_px(Z, cfg, cam, S), coc_camera_px(Z, S, cfg, cam))
    assert np.allclose(render_blur_function(cfg, cam, D, S)(Z), br)
    assert np.allclose(extension_blur_function(cfg, cam, S)(Z), coc_camera_px(Z, S, cfg, cam))
    # Defaults: D = d_s + g, S = d_s from the assumptions, estimated camera.
    assert render_blur_tv_px(5.0, cfg) == pytest.approx(render_blur_tv_px(5.0, cfg, cam, 2.6, 2.0))
    depth = np.full((3, 4), 7.0, np.float32)
    assert render_blur_tv_px(depth, cfg).shape == (3, 4)
