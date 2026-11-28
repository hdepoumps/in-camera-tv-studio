"""Virtual studio: head-position HDRI (room lights + TV as an area light), ABL, probe brackets (ARCHITECTURE.md §13)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from studio.config import load_config
from studio.simulation import VirtualStudio, equirect_directions, solid_angles
from studio.simulation import truth as T

WIDTH = 256


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def studio(cfg):
    return VirtualStudio(cfg, seed=2)


def _flat(cfg, level):
    W, H = cfg.hardware.tv.resolution_px
    return np.full((H, W, 3), level, np.uint8)


def _irradiance(hdr, normal):
    """Irradiance on a surface of normal `normal` at the head: Σ L · max(0, d·n) · dΩ (per channel)."""
    h, w = hdr.shape[:2]
    d = equirect_directions(w, h)
    cos = np.clip(d @ np.asarray(normal, dtype=np.float64), 0.0, None)
    return (hdr * (cos * solid_angles(w, h))[..., None]).sum(axis=(0, 1))


def _lum(rgb):
    return float(T.luminance(np.asarray(rgb)))


def test_hdri_shape_and_convention(studio):
    hdr = studio.capture_hdr_at_head(WIDTH)
    assert hdr.shape == (WIDTH // 2, WIDTH, 3) and hdr.dtype == np.float32
    assert np.isfinite(hdr).all() and hdr.min() >= 0
    # Pixel centres: phi = (u/W − 0.5)·2π, theta = (0.5 − v/H)·π with u = i + 0.5; centre column looks at +Z;
    # standard export handedness: phi grows towards the viewer's right, −X.
    d = equirect_directions(8, 4)
    np.testing.assert_allclose(d[1, 4], [-np.sin(np.pi / 8) * np.cos(np.pi / 8), np.sin(np.pi / 8),
                                         np.cos(np.pi / 8) ** 2], atol=1e-12)
    assert solid_angles(WIDTH, WIDTH // 2).sum() == pytest.approx(4 * np.pi, rel=1e-3)


@pytest.mark.parametrize("azimuth", [-40.0, 35.0])
def test_ring_light_on_the_configured_side(cfg, azimuth):
    s = VirtualStudio(cfg, seed=2)
    s.truth.ring_source_azimuth_deg = azimuth
    s.truth.ring_source_elevation_deg = 12.0
    s.truth.ring_source_cct_k = 5600.0
    hdr = s.capture_hdr_at_head(WIDTH)
    lum = hdr @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    bright = lum > 0.5 * s.truth.ring_source_luminance
    d = equirect_directions(WIDTH, WIDTH // 2)
    w = (solid_angles(WIDTH, WIDTH // 2) * bright)[..., None]
    c = (d * w).sum(axis=(0, 1))
    c /= np.linalg.norm(c)
    az, el = np.degrees(np.arctan2(c[0], c[2])), np.degrees(np.arcsin(c[1]))
    assert az == pytest.approx(azimuth, abs=1.5) and el == pytest.approx(12.0, abs=1.5)
    # Colour temperature: the disc is the Planckian colour of 5600 K.
    rgb = hdr[bright].mean(axis=0)
    np.testing.assert_allclose(rgb / _lum(rgb), T.cct_to_linear_rgb(5600.0), rtol=0.01)
    # Its solid angle: cone of half-angle atan(r / distance).
    omega = 2 * np.pi * (1 - np.cos(np.arctan2(s.truth.ring_source_radius_m, s.truth.ring_source_distance_m)))
    assert float((solid_angles(WIDTH, WIDTH // 2) * bright).sum()) == pytest.approx(omega, rel=0.1)


def test_tv_light_from_behind_proportional_to_brightness(cfg):
    s = VirtualStudio(cfg, seed=2)
    hdrs = {}
    for level in (0, 128, 255):
        s.show(_flat(cfg, level), level)           # the TV shows it at once (the camera latency does not apply)
        hdrs[level] = s.capture_hdr_at_head(WIDTH)
    back = {k: _lum(_irradiance(v - hdrs[0], (0, 0, -1))) for k, v in hdrs.items()}
    front = {k: _lum(_irradiance(v - hdrs[0], (0, 0, 1))) for k, v in hdrs.items()}
    assert back[255] > 0.5                                         # a strong source behind the presenter
    ratio = (128 / 255) ** s.truth.tv_gamma                        # TV display transform (power-law EOTF)
    assert back[128] / back[255] == pytest.approx(ratio, rel=0.01)
    assert front[255] < 0.1 * back[255]                            # only the bounce on the room comes from the front
    assert front[255] > 0                                          # ... which exists (tv_bounce)
    # The TV pixels themselves: behind (d_z < 0), around the wrap of the equirect.
    diff = (hdrs[255] - hdrs[0]).mean(axis=2)
    d = equirect_directions(WIDTH, WIDTH // 2)
    assert diff[d[..., 2] < -0.5].max() > 0.9 * s.truth.tv_max_luminance
    c = WIDTH // 2                                                 # camera side: only the faint bounce
    assert diff[WIDTH // 4 - 8:WIDTH // 4 + 8, c - 8:c + 8].max() < 0.03


def test_tv_panel_integration_matches_patch_sum(cfg):
    """Σ HDRI · cos · dΩ over the panel = Σ over small panel patches of L · dA · cosθ_e · cosθ_r / r²."""
    s = VirtualStudio(cfg, seed=2)
    s.truth.tv_bounce = False
    s.truth.ring_source_on = False
    white = s.capture_hdr_at_head(512, tv_image=_flat(cfg, 255))
    black = s.capture_hdr_at_head(512, tv_image=_flat(cfg, 0))
    P = s.head_position()
    tr = s.truth
    w, h = tr.active_area_m
    nx, ny = 480, 270
    X, Y = np.meshgrid((np.arange(nx) + 0.5) / nx * w - w / 2, h / 2 - (np.arange(ny) + 0.5) / ny * h)
    L = T.tv_emission(tr, np.ones(3)) * T.panel_gain(tr, X, Y)[..., None] * T.panel_tint(tr, Y)
    v = np.stack([X - P[0], Y - P[1], -P[2] * np.ones_like(X)], axis=-1)
    r = np.linalg.norm(v, axis=-1)
    for normal in ((0, 0, -1), (0.6, 0.0, -0.8), (0, 1, 0)):
        n = np.asarray(normal, dtype=np.float64)
        cos_r = np.clip((v @ n) / r, 0, None)
        cos_e = P[2] / r
        analytic = (L * (cos_e * cos_r / r ** 2 * (w / nx) * (h / ny))[..., None]).sum(axis=(0, 1))
        measured = _irradiance(white - black, n)
        np.testing.assert_allclose(measured, analytic, rtol=0.02)


def test_zones_add_up_without_abl(cfg):
    """The TV light transport is additive (§13: HDR_pred = room + Σ_k (level_k / level) · T_k)."""
    s = VirtualStudio(cfg, seed=2)
    W, H = cfg.hardware.tv.resolution_px
    cols, rows = cfg.lighting.tv_zones
    code = int(round(cfg.lighting.tv_zone_level * 255))
    black = s.capture_hdr_at_head(WIDTH, tv_image=_flat(cfg, 0))
    total = np.zeros_like(black)
    for j in range(rows):
        for i in range(cols):
            img = _flat(cfg, 0)
            img[j * H // rows:(j + 1) * H // rows, i * W // cols:(i + 1) * W // cols] = code
            total += s.capture_hdr_at_head(WIDTH, tv_image=img) - black
    full = s.capture_hdr_at_head(WIDTH, tv_image=_flat(cfg, code)) - black
    assert np.abs(total - full).sum() / np.abs(full).sum() < 0.01


def test_abl_dims_full_white_and_breaks_additivity(cfg):
    s = VirtualStudio(cfg, seed=2)
    W, H = cfg.hardware.tv.resolution_px
    window = _flat(cfg, 0)
    window[:H // 2, :W // 2] = 255                                 # 25 % window
    lit = {}
    for abl in (False, True):
        s.truth.abl = abl
        black = s.capture_hdr_at_head(WIDTH, tv_image=_flat(cfg, 0))
        lit[abl] = {name: _lum(_irradiance(s.capture_hdr_at_head(WIDTH, tv_image=img) - black, (0, 0, -1)))
                    for name, img in (("white", _flat(cfg, 255)), ("window", window))}
    factor = s.truth.abl_full_white_factor
    assert s.tv_abl_factor(_flat(cfg, 255)) == pytest.approx(factor)
    assert s.tv_abl_factor(window) == 1.0
    assert lit[True]["white"] == pytest.approx(factor * lit[False]["white"], rel=1e-3)
    assert lit[True]["window"] == pytest.approx(lit[False]["window"], rel=1e-3)
    # The camera sees the same dimming on the panel.
    mask = (s.panel_coverage > 0.999) & (s.occluder_alpha() < 1e-3)
    levels = {}
    for abl in (False, True):
        s.truth.abl = abl
        s.refresh()
        s.latency_frames = 0
        s.show(_flat(cfg, 255), 1)
        levels[abl] = float(s.capture(noise=False).image[mask].mean())
    assert levels[True] < levels[False] - 20
    s.truth.abl = False


def test_window_and_outdoor_light(cfg):
    s = VirtualStudio(cfg, seed=2)
    base = _lum(_irradiance(s.capture_hdr_at_head(WIDTH), (1, 0, 0)))
    s.truth.window_on = True
    with_window = _lum(_irradiance(s.capture_hdr_at_head(WIDTH), (1, 0, 0)))
    s.outdoor_light = 0.5
    dimmer = _lum(_irradiance(s.capture_hdr_at_head(WIDTH), (1, 0, 0)))
    assert with_window > base * 1.5
    assert dimmer < with_window * 0.6


def test_hdri_follows_the_playing_loop(cfg):
    s = VirtualStudio(cfg, seed=2)
    frames = [_flat(cfg, 30), _flat(cfg, 230)]
    s.play_loop(frames, 25.0, prepare=False)
    back = []
    for _ in range(4):
        back.append(_lum(_irradiance(s.capture_hdr_at_head(WIDTH), (0, 0, -1))))
        s.capture(noise=False)
    assert back[1] > 2 * back[0] and back[3] > 2 * back[2]
    assert back[0] == pytest.approx(back[2], rel=1e-6)


def test_brackets_have_the_exposure_ratios(cfg, studio):
    studio.show(_flat(cfg, 200), 1)
    hdr = studio.capture_hdr_at_head(WIDTH)
    times = list(studio.truth.probe_bracket_times_s)
    brackets = studio.capture_brackets(times, width=WIDTH, hdr=hdr)
    assert len(brackets) == len(times) and all(b.dtype == np.uint8 and b.shape == hdr.shape for b in brackets)
    lin = [_decode(b) for b in brackets]
    for i in range(len(times) - 1):
        a, b = lin[i], lin[i + 1]
        ok = (a > 0.004) & (a < 0.8) & (b > 0.004) & (b < 0.8)
        assert ok.sum() > 1000
        assert float(np.median(b[ok] / a[ok])) == pytest.approx(times[i + 1] / times[i], rel=0.03)
    # The shortest exposure keeps the ring light, the longest the dark floor.
    assert brackets[0].max() < 255 and np.percentile(brackets[-1], 5) > 10
    # Simple weighted merge recovers the HDRI (radiance = value / (time × sensitivity)).
    num = np.zeros_like(hdr, dtype=np.float64)
    den = np.zeros_like(hdr, dtype=np.float64)
    for x, t in zip(lin, times):
        wgt = ((x > 0.01) & (x < 0.9)).astype(np.float64)
        num += wgt * x / (t * studio.truth.probe_sensitivity)
        den += wgt
    merged = num / np.maximum(den, 1e-9)
    good = den > 0
    assert good.mean() > 0.99
    rel = np.abs(merged[good] - hdr[good]) / np.maximum(hdr[good], 1e-3)
    assert float(np.median(rel)) < 0.02


def _decode(img):
    x = img.astype(np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def test_brackets_merge_with_the_lighting_module(cfg, studio):
    """The HDR merge path (`studio.lighting.hdr.merge_brackets`) recovers the HDRI up to one scale factor."""
    hdr_module = pytest.importorskip("studio.lighting.hdr")
    hdr = studio.capture_hdr_at_head(WIDTH)
    times = list(studio.truth.probe_bracket_times_s)
    merged = hdr_module.merge_brackets(studio.capture_brackets(times, width=WIDTH, hdr=hdr), times)
    ok = (hdr > 0.02) & np.isfinite(merged) & (merged > 0)
    ratio = merged[ok] / hdr[ok]
    scale = float(np.median(ratio))
    assert scale > 0
    lo, hi = np.percentile(ratio / scale, [10, 90])
    assert lo > 0.8 and hi < 1.25


def test_hdri_capture_is_cached_and_fast(studio):
    studio.capture_hdr_at_head(512)
    t0 = time.perf_counter()
    studio.capture_hdr_at_head(512)
    assert time.perf_counter() - t0 < 0.5


def test_equirect_convention_matches_the_lighting_module():
    """Same directions and solid angles as `studio.lighting.analysis` (which takes (height, width))."""
    analysis = pytest.importorskip("studio.lighting.analysis")
    d_ref, omega_ref = analysis.equirect_directions(64, 128)
    np.testing.assert_allclose(equirect_directions(128, 64), d_ref, atol=1e-12)
    np.testing.assert_allclose(solid_angles(128, 64), omega_ref, rtol=1e-12)


@pytest.mark.parametrize("azimuth", [-30.0, 40.0])
def test_default_handedness_reads_the_simulated_export(cfg, azimuth):
    """The simulator synthesises a STANDARD 360 export (longitude towards the viewer's right): the lighting module
    with its default `lighting.mirror` finds the ring light on its true side (a wrong default fails here)."""
    from studio.lighting.analysis import analyze_hdri
    s = VirtualStudio(cfg, seed=2)
    s.truth.ring_source_azimuth_deg = azimuth
    s.truth.ring_source_elevation_deg = 12.0
    s.truth.tv_bounce = False
    hdr = s.capture_hdr_at_head(WIDTH, tv_image=_flat(cfg, 0))
    a = analyze_hdri(hdr, cfg)   # dominant direction: the ring light (the ceiling light pulls it up a little)
    assert np.sign(a.azimuth_deg) == np.sign(azimuth) and a.azimuth_deg == pytest.approx(azimuth, abs=8.0)
    # the export handedness itself: the image centre faces the camera, its right half looks towards -X
    d = equirect_directions(WIDTH, WIDTH // 2)
    assert d[WIDTH // 4, WIDTH // 2 + WIDTH // 8, 0] < 0
