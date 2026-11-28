"""Tests for studio.geometry.frames: TV pixel <-> metre conventions (ARCHITECTURE.md §1)."""
import numpy as np
import pytest

from studio.config import load_config
from studio.geometry.frames import (active_area_corners_m, bezel_corners_m, floor_y_m, height_to_tv_y,
                                    points_m_to_tv_px, tv_m_to_px, tv_px_to_m, tv_px_to_points_m)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def test_pixel_centres_and_edges(cfg):
    W, H = cfg.hardware.tv.resolution_px
    w, h = cfg.hardware.tv.active_area_m
    # The centre of the active area sits between the two middle pixels.
    assert tv_px_to_m((W - 1) / 2, (H - 1) / 2, cfg) == pytest.approx((0.0, 0.0), abs=1e-15)
    # Outer edges of the first and last pixels = exact edges of the active area.
    X, Y = tv_px_to_m(-0.5, -0.5, cfg)
    assert (X, Y) == pytest.approx((-w / 2, h / 2), abs=1e-12)
    X, Y = tv_px_to_m(W - 0.5, H - 0.5, cfg)
    assert (X, Y) == pytest.approx((w / 2, -h / 2), abs=1e-12)
    # Pixel 0 centre is half a pitch inside the edge.
    px, py = cfg.hardware.tv.pixel_pitch_m
    assert tv_px_to_m(0, 0, cfg) == pytest.approx((-w / 2 + px / 2, h / 2 - py / 2), abs=1e-12)
    assert isinstance(tv_px_to_m(0, 0, cfg)[0], float)


def test_vectorised_and_inverse(cfg):
    rng = np.random.default_rng(0)
    u = rng.uniform(-10, 3850, (5, 7))
    v = rng.uniform(-10, 2170, (5, 7))
    X, Y = tv_px_to_m(u, v, cfg)
    assert X.shape == (5, 7) and Y.shape == (5, 7)
    u2, v2 = tv_m_to_px(X, Y, cfg)
    assert np.allclose(u2, u, atol=1e-9) and np.allclose(v2, v, atol=1e-9)
    pts = np.column_stack([u.ravel(), v.ravel()])
    P = tv_px_to_points_m(pts, cfg)
    assert P.shape == (35, 3) and np.all(P[:, 2] == 0)
    assert np.allclose(points_m_to_tv_px(P, cfg), pts, atol=1e-9)
    # Y up / v down, X right / u right.
    assert tv_px_to_m(10, 10, cfg)[1] > tv_px_to_m(10, 20, cfg)[1]
    assert tv_px_to_m(20, 10, cfg)[0] > tv_px_to_m(10, 10, cfg)[0]


def test_corners(cfg):
    w, h = cfg.hardware.tv.active_area_m
    b = cfg.hardware.tv.bezel_m
    c = active_area_corners_m(cfg)
    assert c.shape == (4, 3)
    assert np.allclose(c, [[-w / 2, h / 2, 0], [w / 2, h / 2, 0], [w / 2, -h / 2, 0], [-w / 2, -h / 2, 0]])
    W, H = cfg.hardware.tv.resolution_px
    assert np.allclose(points_m_to_tv_px(c, cfg), [[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5],
                                                   [-0.5, H - 0.5]], atol=1e-9)
    bc = bezel_corners_m(cfg)
    assert np.allclose(np.abs(bc[:, :2]), [w / 2 + b, h / 2 + b])
    assert np.allclose(np.sign(bc), np.sign(c))


def test_floor(cfg):
    tv = cfg.hardware.tv
    assert floor_y_m(cfg) == pytest.approx(-(tv.active_bottom_height_m + tv.active_area_m[1] / 2))
    assert height_to_tv_y(tv.active_bottom_height_m, cfg) == pytest.approx(-tv.active_area_m[1] / 2)
    assert np.allclose(height_to_tv_y(np.array([0.0, tv.active_bottom_height_m + tv.active_area_m[1]]), cfg),
                       [floor_y_m(cfg), tv.active_area_m[1] / 2])
