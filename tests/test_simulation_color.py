"""Virtual studio colour, noise and "camera view" reference."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.simulation import VirtualStudio
from studio.simulation import truth as T


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def studio(cfg):
    s = VirtualStudio(cfg, seed=5)
    s.table_present = False
    s.moire = False
    return s


def _show(studio, img, pattern_id=1, noise=False):
    studio.show(img, pattern_id)
    for _ in range(studio.latency_frames):
        studio.capture(noise=False)
    return studio.capture(noise=noise).image


def _panel_mask(studio, erosion=25):
    m = (studio.panel_coverage > 0.999).astype(np.uint8)
    return cv2.erode(m, np.ones((2 * erosion + 1, 2 * erosion + 1), np.uint8)).astype(bool)


def _camera_view_of_tv_image(studio, tv_u8):
    """What the panel (plane Z = 0, extended) shows for each undistorted pinhole pixel (independent ray casting)."""
    tr = studio.truth
    H, W = tr.height, tr.width
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    xu = (xx - tr.K[0, 2]) / tr.K[0, 0]
    yu = (yy - tr.K[1, 2]) / tr.K[1, 1]
    d = np.stack([xu, yu, np.ones_like(xu)], axis=-1) @ tr.R()     # rows: Rᵀ·(x, y, 1)
    C = tr.center()
    s = -C[2] / d[..., 2]
    X, Y = C[0] + s * d[..., 0], C[1] + s * d[..., 1]
    Wt, Ht = tr.tv_resolution
    pitch_x, pitch_y = tr.tv_pitch_m()
    u = X / pitch_x + (Wt - 1) / 2
    v = (Ht - 1) / 2 - Y / pitch_y
    src = tv_u8.astype(np.float32) / 255.0
    return cv2.remap(src, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def test_color_chain_monotonic_and_non_trivial(studio):
    g = np.linspace(0, 1, 33)
    out = studio.color_chain(np.stack([g, g, g], axis=1))
    assert np.all(np.diff(out, axis=0) > 0)
    assert np.max(np.abs(out - g[:, None])) > 0.03            # neither identity nor plain sRGB
    black = studio.color_chain(np.zeros(3))
    red = studio.color_chain(np.array([1.0, 0.0, 0.0]))
    assert red[1] > black[1] + 0.05                            # crosstalk: red leaks into green
    assert np.all(black > 0.02)                                # blacks lifted by ambient light


def test_color_chain_matches_frame_centre(cfg, studio):
    W, H = cfg.hardware.tv.resolution_px
    tr = studio.truth
    rgb = np.array([180, 120, 70], np.uint8)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = rgb
    frame = _show(studio, img).astype(np.float64) / 255
    # At the principal point vignetting = 1; the panel gain there is close to 1 (smooth non-uniformity).
    r, c = int(round(tr.K[1, 2])), int(round(tr.K[0, 2]))
    patch = frame[r - 3:r + 4, c - 3:c + 4].reshape(-1, 3).mean(axis=0)
    expected = studio.color_chain(rgb / 255.0)
    assert np.max(np.abs(patch - expected)) < 0.02


def test_vignetting(studio):
    g = studio.vignetting()
    tr = studio.truth
    assert g.shape == (tr.height, tr.width)
    assert g[int(round(tr.K[1, 2])), int(round(tr.K[0, 2]))] == pytest.approx(1.0, abs=1e-3)
    corners = [g[0, 0], g[0, -1], g[-1, 0], g[-1, -1]]
    assert min(corners) == pytest.approx(1 - tr.vignetting_corners, abs=1e-3)
    assert max(corners) < 0.9


def test_noise_statistics(cfg, studio):
    W, H = cfg.hardware.tv.resolution_px
    tr = studio.truth
    m = _panel_mask(studio)
    for level in (60, 128, 220):
        img = np.full((H, W, 3), level, np.uint8)
        clean = _show(studio, img, noise=False).astype(np.float64) / 255
        a = studio.capture(noise=True).image.astype(np.float64) / 255
        b = studio.capture(noise=True).image.astype(np.float64) / 255
        for c in range(3):
            d = (a[..., c] - b[..., c])[m]
            var = d.var() / 2
            enc = clean[..., c][m]
            expected = np.mean(tr.noise_a + tr.noise_b * enc) + 1 / (12 * 255 ** 2)   # + quantisation
            assert var == pytest.approx(expected, rel=0.12), (level, c)
            assert abs(np.mean(a[..., c][m] - enc)) < 0.3 / 255
            # Spatially white noise: neighbouring pixels are uncorrelated.
            da = (a[..., c] - clean[..., c])
            corr = np.corrcoef(da[:, :-1][m[:, :-1] & m[:, 1:]], da[:, 1:][m[:, :-1] & m[:, 1:]])[0, 1]
            assert abs(corr) < 0.05


def test_capture_consistent_with_expected_view_flat(cfg, studio):
    W, H = cfg.hardware.tv.resolution_px
    m = _panel_mask(studio)
    for rgb in ((128, 128, 128), (200, 90, 60), (40, 160, 210)):
        img = np.empty((H, W, 3), np.uint8)
        img[:] = rgb
        cap = _show(studio, img).astype(np.float64)
        ref = studio.expected_camera_view(np.broadcast_to(np.asarray(rgb, np.float32) / 255,
                                                          (studio.truth.height, studio.truth.width, 3)))
        diff = np.abs(cap - ref.astype(np.float64))[m]
        assert diff.max() <= 1.0, rgb


def test_capture_consistent_with_expected_view_gradient(cfg, studio):
    W, H = cfg.hardware.tv.resolution_px
    u = np.linspace(0, 1, W, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    img = np.stack([0.15 + 0.7 * u + 0 * v, 0.2 + 0.6 * v + 0 * u, 0.8 - 0.5 * u * v], axis=2)
    img_u8 = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
    cap = _show(studio, img_u8).astype(np.float64)
    ref = studio.expected_camera_view(_camera_view_of_tv_image(studio, img_u8)).astype(np.float64)
    m = _panel_mask(studio)
    diff = np.abs(cap - ref)[m]
    assert diff.mean() < 0.5
    assert diff.max() <= 2.0


def test_expected_view_depth_blur(studio):
    tr = studio.truth
    H, W = tr.height, tr.width
    rgb = np.full((H, W, 3), 0.3, np.float32)
    rgb[:, W // 2:] = 0.8
    sharp = studio.expected_camera_view(rgb, depth=np.full((H, W), tr.focus_m, np.float32))
    far = studio.expected_camera_view(rgb, depth=np.full((H, W), 1000.0, np.float32))

    def transition_width(img):
        p = img[H // 2, W // 2 - 40:W // 2 + 40, 1].astype(np.float64)
        p = (p - p.min()) / (p.max() - p.min())
        return int(np.sum((p > 0.1) & (p < 0.9)))

    assert transition_width(far) > transition_width(sharp) + 3
    assert 10 < T.coc_diameter_px(tr, 1000.0) < 25      # f/6.3 at 60 mm equivalent, focus near 2 m


def test_expected_view_with_noise_is_noisy(studio):
    tr = studio.truth
    rgb = np.full((tr.height, tr.width, 3), 0.5, np.float32)
    clean = studio.expected_camera_view(rgb).astype(np.float64)
    noisy = studio.expected_camera_view(rgb, noise=True).astype(np.float64)
    assert np.std(noisy - clean) > 0.5
