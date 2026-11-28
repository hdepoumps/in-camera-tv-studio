"""Models behind the seam, checked against the independent simulator: panel blur from the marker edges, lit top edge
of the panel (overscan), input-domain gain, seam correction, closed-loop seam check."""
from __future__ import annotations

import numpy as np
import pytest

from studio.color import model as cm
from studio.color.delta_e import delta_e_2000
from studio.color.lut import apply_lut, normalize_by_gain
from studio.config import load_config
from studio.contracts import Seam
from studio.geometry.edge import lit_edge_offset
from studio.geometry.pose import detect_tv_markers, estimate_tv_pose
from studio.geometry.psf import measure_panel_blur
from studio.geometry.seam import compute_seam
from studio.image_io import srgb_to_linear
from studio.patterns import black, flat, geometry_pattern
from studio.simulation import VirtualStudio
from studio.simulation import truth as T


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _grab(studio, pattern, n=8):
    studio.show(pattern.image, pattern.id)
    for _ in range(studio.latency_frames + 1):
        studio.capture()
    return np.mean([studio.capture().image.astype(np.float64) for _ in range(n)], axis=0) / 255.0


def _gray_inverse(studio):
    """camera-encoded -> light, by inverting the simulated centre response on the grey axis (what the LUT gives)."""
    g = np.linspace(0, 1, 257)
    out = studio.color_chain(np.stack([g, g, g], 1))

    def to_light(x):
        o = np.empty(np.shape(x), np.float64)
        for c in range(3):
            o[..., c] = np.interp(np.asarray(x)[..., c], out[:, c], g)
        return srgb_to_linear(o.astype(np.float32))
    return to_light


def test_panel_blur_is_measured_on_the_marker_edges(cfg):
    """The simulated lens has another f-number and sigma per CoC diameter than cfg: the measured blur follows the
    truth, not the configuration (before: nothing measured it, sigma = d / 2.5 was assumed)."""
    studio = VirtualStudio(cfg, seed=0)
    p = geometry_pattern(cfg, 1)
    img = _grab(studio, p)
    r = measure_panel_blur(img, p.meta["markers"], studio.true_camera(), studio.true_pose(), cfg,
                           to_light=_gray_inverse(studio))
    truth = float(T.blur_sigma_px(studio.truth, studio._panel_z))
    assert r is not None and r.edges >= 20
    assert r.sigma_px == pytest.approx(truth, rel=0.1), (r, truth)


def _seam_and_flats(cfg, overscan):
    studio = VirtualStudio(cfg, seed=0)
    studio.truth.overscan = overscan
    studio.refresh()
    g = _grab(studio, geometry_pattern(cfg, 1))
    pr = estimate_tv_pose(detect_tv_markers((g * 255).round().astype(np.uint8), cfg), studio.true_camera(), cfg)
    seam = compute_seam(studio.true_camera(), pr.pose, cfg)
    return studio, pr, seam, _grab(studio, flat(cfg, 0.5, 2)), _grab(studio, black(cfg, 3))


def test_overscan_is_caught_by_the_lit_edge(cfg):
    """A 2.5 % HDMI overscan is absorbed by the pose (tiny reprojection error) but row −0.5 is no longer the lit
    edge: the edge measured on flat minus black shows it."""
    _, pr0, seam0, f0, b0 = _seam_and_flats(cfg, 0.0)
    r0 = lit_edge_offset(f0, b0, seam0)
    assert r0 is not None and abs(r0.offset_px) < 0.5
    _, pr, seam, f, b = _seam_and_flats(cfg, 0.025)
    assert pr.reprojection_error_px < cfg.geometry.max_reprojection_error_px   # geometry looks perfect...
    r = lit_edge_offset(f, b, seam)
    assert r is not None and r.offset_px > 10 * cfg.geometry.max_seam_edge_offset_px   # ...but the edge is off


def _true_camera(studio, x, gain, lens=False):
    """What the simulated camera records of signal x where the gain is `gain`, applied to the light: to the panel
    emission (panel non-uniformity) or, with `lens`, to everything the lens sees (vignetting: ambient included)."""
    tr = studio.truth
    E, A = T.tv_emission(tr, x), T.panel_ambient(tr)
    lin = (E + A) * gain if lens else E * gain + A
    return T.camera_curve(tr, lin @ T.camera_matrix(tr).T)


def _centre_lut(studio, size=33):
    g = np.linspace(0, 1, size)
    r, gg, b = np.meshgrid(g, g, g, indexing="ij")
    x = np.stack([r, gg, b], -1).reshape(-1, 3)
    return studio.color_chain(x).reshape(size, size, size, 3).astype(np.float32)


@pytest.mark.parametrize("gain", [0.92, 0.85, 0.75])
@pytest.mark.parametrize("lens", [False, True])
def test_gain_in_the_light_domain_beats_the_decoded_domain(cfg, gain, lens):
    """The gain multiplies the light BEFORE the camera curve. Before: G was applied to sRGB-decoded camera values,
    wrong in the highlights (shoulder of the curve): ΔE up to 2.3 at G = 0.75."""
    studio = VirtualStudio(cfg, seed=0)
    lut = _centre_lut(studio)
    rng = np.random.default_rng(3)
    x = rng.random((2000, 3))
    truth = _true_camera(studio, x, gain, lens)
    flat_sent = np.full((1, 3), 0.5)
    flat_centre = _true_camera(studio, flat_sent, 1.0, lens)
    flat_here = _true_camera(studio, flat_sent, gain, lens)
    # old: ratio of sRGB-decoded flats, applied to the decoded LUT output
    g_out = srgb_to_linear(flat_here.astype(np.float32)) / srgb_to_linear(flat_centre.astype(np.float32))
    old = np.asarray(normalize_by_gain(cm.predict(lut, x), 1.0 / g_out), np.float64)
    # new: gain in the light domain, from the flat seen through the inverse centre response
    to_light = cm.light_from_camera(lut)
    g_in = to_light(flat_here) / to_light(flat_centre)
    new = cm.predict_camera(lut, x, np.broadcast_to(g_in, x.shape))
    de_old = np.asarray(delta_e_2000(old, truth))
    de_new = np.asarray(delta_e_2000(new, truth))
    assert de_new.max() < 0.8 * de_old.max(), (de_new.max(), de_old.max())
    if not lens:   # panel non-uniformity: the model is exact up to the TV transfer curve
        assert np.percentile(de_new, 95) < 0.5 * np.percentile(de_old, 95)
        assert de_new.max() < 0.5


def test_seam_correction_fits_a_top_band_gamma_and_tint(cfg):
    """Near its top edge the panel is seen under another vertical angle (gamma shift) and has another tint: a global
    LUT of the centre cannot reproduce it; the seam correction fitted on the top-band patches does."""
    studio = VirtualStudio(cfg, seed=0)
    tr = studio.truth
    lut = _centre_lut(studio)
    rng = np.random.default_rng(5)
    x = rng.random((27, 3))
    top_y = tr.active_area_m[1] / 2 - 0.03
    dg = float(T.viewing_gamma_shift(tr, np.zeros(1), np.full(1, top_y))[0])
    tint = T.panel_tint(tr, np.full(1, top_y))[0]

    def top_camera(sig):
        lin = T.tv_emission(tr, sig, dg) * tint + T.panel_ambient(tr)
        return T.camera_curve(tr, lin @ T.camera_matrix(tr).T)

    y = top_camera(x)
    params = cm.fit_seam_correction(x, y, lut, cfg)
    test = rng.random((500, 3))
    plain = np.asarray(delta_e_2000(cm.predict(lut, test), top_camera(test)))
    fixed = np.asarray(delta_e_2000(cm.predict_camera(lut, test, np.ones_like(test), params), top_camera(test)))
    assert fixed.mean() < 0.8 * plain.mean(), (fixed.mean(), plain.mean())


def test_seam_check_sees_a_colour_step_and_a_sharpness_step(cfg):
    """The closed-loop check compares the filmed TV with the plate just below the seam."""
    from studio.analysis.seam_check import check_seam, seam_check_ok
    import cv2
    h, w = 200, 120
    seam = Seam(points_px=[[0, 50.0], [w - 1, 52.0]], mean_y_px=51.0, tilt_deg=0.0)
    rng = np.random.default_rng(0)
    base = np.full((h, w, 3), 0.55, np.float32)
    base[:, ::8] = 0.75                                    # vertical detail
    plate = cv2.GaussianBlur(base, (0, 0), 1.0)
    frames = [np.clip(plate + rng.normal(0, 0.004, plate.shape), 0, 1) for _ in range(8)]
    same = check_seam(frames, plate, seam, cfg)
    assert same is not None and same.delta_e_mean < 0.5 and same.sharpness_ratio == pytest.approx(1.0, abs=0.08)
    assert seam_check_ok(same, cfg)
    tinted = [np.clip(f * np.array([1.06, 1.0, 0.92], np.float32), 0, 1) for f in frames]
    assert not seam_check_ok(check_seam(tinted, plate, seam, cfg), cfg)
    soft = [cv2.GaussianBlur(f.astype(np.float32), (0, 0), 1.6) for f in frames]
    r = check_seam(soft, plate, seam, cfg)
    assert r.sharpness_ratio < 1 / cfg.thresholds.seam_sharpness_ratio_max and not seam_check_ok(r, cfg)
