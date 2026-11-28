"""Tests of the TV image and the extension plate (studio.render.plate)."""
from __future__ import annotations

import sys
import types

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import CameraModel, Plate, TVPose
from studio.image_io import linear_to_srgb, srgb_to_linear, to_uint8
from studio.color.model import with_gain
from studio.render.plate import apply_lut_trilinear, build_extension_plate, build_tv_image, distortion_maps


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def identity_lut(n: int) -> np.ndarray:
    g = np.linspace(0, 1, n, dtype=np.float32)
    r, gg, b = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([r, gg, b], axis=-1)


def make_camera(W=1080, H=1920, dist=None) -> CameraModel:
    f = 3200.0 * H / 1920
    return CameraModel(width=W, height=H, K=[[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]],
                       dist=dist or [0.0] * 5)


def no_blur(z):
    return np.zeros_like(z)


def test_plate_identity_lut_unit_gain(cfg):
    cam = make_camera(108, 192)
    rng = np.random.default_rng(0)
    rgb = rng.random((192, 108, 3)).astype(np.float32)
    depth = np.full((192, 108), 5.0, np.float32)
    mask = np.zeros((192, 108), np.float32)
    mask[:50] = 1
    plate = build_extension_plate(rgb, depth, cfg, camera=cam, lut=identity_lut(33),
                                  gain=np.ones((192, 108), np.float32), mask=mask, blur_fn=no_blur,
                                  apply_lut_fn=apply_lut_trilinear)
    assert isinstance(plate, Plate)
    assert plate.rgb.dtype == np.float32 and plate.rgb.shape == rgb.shape
    np.testing.assert_allclose(plate.rgb, rgb, atol=1e-5)
    np.testing.assert_array_equal(plate.mask, mask)
    # Without a mask: zeros. A uint8 mask is normalised to 0..1.
    plate2 = build_extension_plate(rgb, depth, cfg, camera=cam, blur_fn=no_blur)
    assert plate2.mask.shape == (192, 108) and not plate2.mask.any()
    plate3 = build_extension_plate(rgb, depth, cfg, camera=cam, blur_fn=no_blur,
                                   mask=(mask * 255).astype(np.uint8))
    np.testing.assert_allclose(plate3.mask, mask)


def test_plate_linear_gain_and_lut_order(cfg):
    cam = make_camera(54, 96)
    rgb = np.full((96, 54, 3), 0.4, np.float32)
    depth = np.full((96, 54), 5.0, np.float32)
    gain = np.full((96, 54), 1.5, np.float32)
    plate = build_extension_plate(rgb, depth, cfg, camera=cam, gain=gain, blur_fn=no_blur)
    np.testing.assert_allclose(plate.rgb, linear_to_srgb(srgb_to_linear(np.float32(0.4)) * 1.5), atol=1e-5)
    # A channel-swapping LUT, applied after the (input-domain) gain.
    lut = identity_lut(17)[..., ::-1]
    rgb2 = np.zeros((96, 54, 3), np.float32)
    rgb2[..., 0] = 0.25
    seen = []

    def lut_fn(img, table):
        seen.append(img.copy())
        return apply_lut_trilinear(img, table)
    plate2 = build_extension_plate(rgb2, depth, cfg, camera=cam, lut=lut,
                                   gain=np.full((96, 54, 3), 2.0, np.float32), blur_fn=no_blur, apply_lut_fn=lut_fn)
    # the gain acts on the LIGHT, before the camera curve: the LUT sees the gain-corrected signal
    np.testing.assert_allclose(seen[0], with_gain(rgb2, np.float32(2.0)), atol=1e-6)
    expected_b = linear_to_srgb(srgb_to_linear(np.float32(0.25)) * 2.0)
    np.testing.assert_allclose(plate2.rgb[10, 10], [0, 0, expected_b], atol=1e-5)


def test_plate_blur_in_linear_light(cfg):
    cam = make_camera(54, 96)
    rgb = np.zeros((96, 54, 3), np.float32)
    rgb[:, 27:] = 1.0
    depth = np.full((96, 54), 5.0, np.float32)
    plate = build_extension_plate(rgb, depth, cfg, camera=cam, blur_fn=lambda z: np.full_like(z, 6.0))
    # At the edge, a linear-light blur gives ≈ 0.5 linear (≈ 0.735 encoded), not 0.5 encoded.
    edge = plate.rgb[48, 26:28, 0].mean()
    assert linear_to_srgb(np.float32(0.45)) < edge < linear_to_srgb(np.float32(0.55))


def test_distortion_moves_a_known_point_to_the_right_pixel(cfg):
    dist = [-0.12, 0.05, 0.001, -0.0015, 0.0]
    cam = make_camera(1080, 1920, dist)
    K = cam.K_np()
    u0, v0 = 180.3, 260.7                    # pinhole position of a known ray
    x, y = (u0 - K[0, 2]) / K[0, 0], (v0 - K[1, 2]) / K[1, 1]
    raw, _ = cv2.projectPoints(np.array([[x, y, 1.0]]), np.zeros(3), np.zeros(3), K, np.asarray(dist))
    ub, vb = raw.ravel()
    # Pinhole render: a Gaussian spot centred on (u0, v0).
    yy, xx = np.mgrid[0:1920, 0:1080].astype(np.float32)
    spot = np.exp(-((xx - u0) ** 2 + (yy - v0) ** 2) / (2 * 2.0 ** 2)).astype(np.float32)
    rgb = np.repeat(spot[..., None], 3, axis=2)
    depth = np.full((1920, 1080), 5.0, np.float32)
    plate = build_extension_plate(rgb, depth, cfg, camera=cam, blur_fn=no_blur)
    p = plate.rgb[..., 1]
    win = (slice(int(vb) - 15, int(vb) + 16), slice(int(ub) - 15, int(ub) + 16))
    w = p[win]
    w = np.where(w > 0.05 * w.max(), w, 0)
    ys, xs = np.mgrid[win[0], win[1]]
    uc, vc = (w * xs).sum() / w.sum(), (w * ys).sum() / w.sum()
    assert abs(uc - ub) < 0.25 and abs(vc - vb) < 0.25, (uc, vc, ub, vb)
    assert np.hypot(ub - u0, vb - v0) > 5      # the distortion really moves the point
    # The maps: raw pixel (ub, vb) points to (u0, v0) in the pinhole image.
    mx, my = distortion_maps(cam)
    i, j = int(round(vb)), int(round(ub))
    assert abs(mx[i, j] - (u0 + (j - ub))) < 0.1 and abs(my[i, j] - (v0 + (i - vb))) < 0.1


def test_gain_is_sampled_in_raw_geometry(cfg):
    """The gain map lives on the raw camera image: plate(raw) = render(map(raw)) × G(raw), in linear light."""
    cam = CameraModel(width=108, height=192, K=[[160, 0, 53.5], [0, 160, 95.5], [0, 0, 1]],
                      dist=[-0.2, 0.0, 0.0, 0.0, 0.0])
    rgb = np.full((192, 108, 3), 0.5, np.float32)
    depth = np.full((192, 108), 5.0, np.float32)
    gain = np.tile(np.linspace(0.5, 1.5, 108, dtype=np.float32)[None, :], (192, 1))
    plate = build_extension_plate(rgb, depth, cfg, camera=cam, gain=gain, blur_fn=no_blur)
    expected = linear_to_srgb(srgb_to_linear(np.float32(0.5)) * gain)
    np.testing.assert_allclose(plate.rgb[..., 0], expected, atol=1e-5)


def test_tv_image_without_and_with_blur(cfg):
    cam = make_camera()
    pose = TVPose(rvec=[np.pi, 0, 0], tvec=[0, 0, 2])
    rng = np.random.default_rng(1)
    rgb = rng.random((216, 384, 3)).astype(np.float32)
    depth = np.full((216, 384), 4.0, np.float32)
    img = build_tv_image(rgb, depth, cfg, camera=cam, pose=pose, blur_fn=no_blur)
    assert img.dtype == np.uint8 and img.shape == (216, 384, 3)
    np.testing.assert_array_equal(img, to_uint8(rgb))
    blurred = build_tv_image(rgb, depth, cfg, camera=cam, pose=pose, blur_fn=lambda z: np.full_like(z, 6.0))
    assert blurred.astype(np.float32).std() < img.astype(np.float32).std() / 2
    with pytest.raises(ValueError):
        build_tv_image(rgb, depth, cfg)          # the default blur needs camera and pose


def test_default_blur_model_uses_the_seam_depth_and_the_focus(cfg, monkeypatch):
    """Without blur_fn, the blur comes from `studio.geometry.optics.blur_model(cfg, camera, pose)` (lazy import):
    the panel distance is the camera z of the top edge of the panel, not |C_z| along the normal."""
    from studio.geometry import optics

    calls = {}
    real = optics.blur_model

    def spy(cfg_, camera=None, pose=None, optics_=None):
        m = real(cfg_, camera, pose, optics_)
        calls["model"] = m
        return m

    monkeypatch.setattr(optics, "blur_model", spy)
    cam = make_camera(54, 96)
    tilt = 0.12
    pose = TVPose(rvec=[np.pi + tilt, 0, 0], tvec=[0, 0.1, 2.4])
    rgb = np.full((96, 54, 3), 0.5, np.float32)
    depth = np.full((96, 54), 3.0, np.float32)
    build_tv_image(rgb, depth, cfg, camera=cam, pose=pose)
    m = calls["model"]
    top = pose.R() @ np.array([0.0, cfg.hardware.tv.active_area_m[1] / 2, 0.0]) + pose.t()
    assert m.tv_distance_m == pytest.approx(top[2])
    assert abs(m.tv_distance_m - abs(pose.camera_center_tv()[2])) > 0.02
    assert m.focus_m == pytest.approx(cfg.setup_assumptions.camera_to_presenter_m)
    # a measured focus distance and blur per CoC diameter are used when given
    m2 = optics.blur_model(cfg, cam, pose, {"focus_m": 2.4, "sigma_per_coc": 0.31, "tv_distance_m": 2.75})
    assert (m2.focus_m, m2.sigma_per_coc, m2.tv_distance_m) == (2.4, 0.31, 2.75)


def test_tv_and_plate_blur_agree_for_content_at_the_panel(cfg):
    """Content at the panel depth: the TV image gets no added blur and the plate the panel's own blur."""
    from studio.geometry import optics
    cam = make_camera()
    m = optics.blur_model(cfg, cam, None, {"focus_m": 2.4, "tv_distance_m": 2.75})
    assert float(m.tv_added_sigma_tv_px(2.75)) == pytest.approx(0.0, abs=1e-9)
    assert float(m.camera_sigma_px(2.75)) == pytest.approx(m.panel_sigma())
    behind = 2.75 + 0.05
    total = float(m.camera_sigma_px(behind))
    added_cam = float(m.tv_added_sigma_tv_px(behind)) / m.tv_px_per_camera_px()
    # what the camera records of the TV (added blur ⊕ panel blur) equals what the plate gets
    assert np.hypot(added_cam, m.panel_sigma()) == pytest.approx(total, rel=1e-9)


def test_tv_guard_band_brings_the_light_from_above_the_panel(cfg):
    """A bright area starting at the top edge of the TV: with the guard band, the blurred rows just below the edge
    receive its light, as a blur of the whole scene does; without it (replicated border) they are too dark."""
    cam = make_camera()
    pose = TVPose(rvec=[np.pi, 0, 0], tvec=[0, 0.1, 2.4])
    m = 24
    H, W = 120, 160
    big = np.full((H + 2 * m, W + 2 * m, 3), 0.6, np.float32)
    big[: m + 0] = 0.92                                 # bright above the TV top edge (guard band only)
    depth = np.full(big.shape[:2], 1000.0, np.float32)
    sigma = 8.0
    blur = lambda z: np.full_like(z, sigma * 4.0)       # noqa: E731  (σ × DIAMETER_TO_SIGMA)
    with_band = build_tv_image(big, depth, cfg, camera=cam, pose=pose, blur_fn=blur, margin_px=m)
    without = build_tv_image(big[m:-m, m:-m], depth[m:-m, m:-m], cfg, camera=cam, pose=pose, blur_fn=blur)
    reference = build_tv_image(big, depth, cfg, camera=cam, pose=pose, blur_fn=blur)[m:-m, m:-m]
    assert with_band.shape == (H, W, 3)
    row = 3
    assert abs(int(with_band[row, W // 2, 1]) - int(reference[row, W // 2, 1])) <= 1
    assert int(with_band[row, W // 2, 1]) > int(without[row, W // 2, 1]) + 10
