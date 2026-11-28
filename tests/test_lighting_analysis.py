"""Analysis of synthetic HDRIs (directions built here, independently of the module)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from studio.config import load_config
from studio.lighting.analysis import analyze_hdri, cct_duv, equirect_directions


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def tv_dir(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])


def hdri(sources, H=256, W=512, background=0.05):
    """sources: [(azimuth, elevation, radius_deg, rgb)]; standard export: phi = (u/W - 0.5)*2pi at pixel centres,
    growing towards -X (the image centre faces the camera)."""
    u = np.arange(W) + 0.5
    v = np.arange(H) + 0.5
    phi = (u / W - 0.5) * 2 * np.pi
    th = (0.5 - v / H) * np.pi
    P, T = np.meshgrid(phi, th)
    d = np.stack([-np.sin(P) * np.cos(T), np.sin(T), np.cos(P) * np.cos(T)], axis=-1)
    img = np.full((H, W, 3), background, np.float32)
    for az, el, r, rgb in sources:
        img[d @ tv_dir(az, el) > math.cos(math.radians(r))] = rgb
    return img


def angle_deg(a, b):
    c = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


def test_direction_convention():
    d, _ = equirect_directions(4, 8)
    # pixel just right of / below the centre of a standard export: towards +Z, slightly -X (the viewer's right
    # when facing the camera), slightly down
    assert centre_ok(d[2, 4])
    assert equirect_directions(64, 128)[1].sum() == pytest.approx(4 * np.pi, rel=1e-3)
    dm, _ = equirect_directions(4, 8, mirror=False)
    assert dm[2, 4, 0] > 0


def centre_ok(centre):
    return centre[2] > 0.8 and centre[0] < 0 and centre[1] < 0


def test_known_source(cfg):
    a = analyze_hdri(hdri([(-40, 25, 4, (100.0, 100.0, 100.0))]), cfg)
    assert angle_deg(a.dominant_direction_tv, tv_dir(-40, 25)) < 5
    assert a.azimuth_deg == pytest.approx(-40, abs=5)
    assert a.elevation_deg == pytest.approx(25, abs=5)
    assert len(a.sources) == 1
    s = a.sources[0]
    assert angle_deg(s["direction_tv"], tv_dir(-40, 25)) < 5
    assert s["cct_k"] == pytest.approx(6500, abs=300)   # equal Rec.709 RGB = D65 white
    assert a.cct_k == pytest.approx(6500, abs=300)
    assert 0 < s["relative_intensity"] <= 1
    assert 0.5 < a.directional_fraction <= 1.0
    assert a.ambient_rgb_lin[0] == pytest.approx(0.05, rel=0.05)
    a.model_dump_json()


def test_source_on_the_wrap_seam(cfg):
    a = analyze_hdri(hdri([(180, 10, 5, (50.0, 50.0, 50.0))]), cfg)
    assert len(a.sources) == 1   # a single component despite the left/right wrap
    assert angle_deg(a.dominant_direction_tv, tv_dir(180, 10)) < 5


def test_mirror_and_offset(cfg):
    img = hdri([(60, 0, 4, (80.0, 80.0, 80.0))])
    assert analyze_hdri(img, cfg).azimuth_deg == pytest.approx(60, abs=5)
    assert analyze_hdri(img, cfg, mirror=False).azimuth_deg == pytest.approx(-60, abs=5)
    assert analyze_hdri(img, cfg, azimuth_offset_deg=-20).azimuth_deg == pytest.approx(40, abs=5)


def test_settings_from_a_future_lighting_section(cfg):
    class WithLighting:   # stands for a Config that has a `lighting:` section
        lighting = {"mirror": False}
        thresholds = cfg.thresholds

    img = hdri([(60, 0, 4, (80.0, 80.0, 80.0))])
    assert analyze_hdri(img, WithLighting()).azimuth_deg == pytest.approx(-60, abs=5)


def test_two_sources_and_temperatures(cfg):
    warm = np.array([1.0, 0.55, 0.25]) * 200     # warm (orange) source on the right, stronger; D65 on the left
    a = analyze_hdri(hdri([(70, 20, 4, tuple(warm)), (-70, 20, 3, (60.0, 60.0, 60.0))]), cfg)
    assert len(a.sources) == 2
    assert a.sources[0]["azimuth_deg"] == pytest.approx(70, abs=5)
    assert a.sources[0]["cct_k"] < 4000 < a.sources[1]["cct_k"]
    assert a.dominant_direction_tv[0] > 0
    assert a.directional_fraction < 0.95


def test_degenerate_inputs(cfg):
    for img in (np.zeros((64, 128, 3), np.float32), np.full((64, 128, 3), 0.3, np.float32),
                hdri([(0, 0, 5, (300.0, 0.0, 0.0))], H=64, W=128),
                np.full((64, 128, 3), 128, np.uint8)):
        a = analyze_hdri(img, cfg)
        values = [a.cct_k, a.duv, a.azimuth_deg, a.elevation_deg, a.directional_fraction,
                  *a.dominant_direction_tv, *a.ambient_rgb_lin]
        assert all(math.isfinite(v) for v in values)
        assert abs(np.linalg.norm(a.dominant_direction_tv) - 1) < 1e-6
        a.model_dump_json()
    assert analyze_hdri(np.full((64, 128, 3), 0.3, np.float32), cfg).directional_fraction == 0.0


def test_reference_cct():
    cct, duv = cct_duv([1.0, 1.0, 1.0])
    assert cct == pytest.approx(6504, abs=30) and abs(duv) < 0.005
    warm, _ = cct_duv([1.0, 0.7, 0.4])
    assert 3500 < warm < 4500


def test_large_image_is_downscaled(cfg):
    a = analyze_hdri(hdri([(-30, 15, 3, (100.0, 100.0, 100.0))], H=1024, W=2048), cfg)
    assert angle_deg(a.dominant_direction_tv, tv_dir(-30, 15)) < 5
