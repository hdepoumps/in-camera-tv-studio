"""Relighting (studio.lighting.relight) on the synthetic room of test_lighting_tv_light.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_lighting_tv_light as synth  # noqa: E402

from studio.config import load_config  # noqa: E402
from studio.contracts import RelightParams  # noqa: E402
from studio.lighting import relight, tv_light  # noqa: E402
from studio.lighting.analysis import cct_duv  # noqa: E402

RING_AZ, RING_EL = -45.0, 15.0
PREVIEW = (384, 216)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def scene(relight_section=None, key_direction=(0.5, 0.6, 0.62), cct=5600):
    s = {"id": "test", "key_light": {"direction": list(key_direction), "color_temperature_k": cct}}
    if relight_section is not None:
        s["blender"] = {"blend": "scene.blend", "loop_frames": 1, "fps": 25,
                        "relight": {"key_light": "KEY_LIGHT", **relight_section}}
    return s


def backdrop_linear():
    """Low-resolution linear backdrop (warm wall, brighter on the right), max 0.45 (no clipping up to x2)."""
    W, H = PREVIEW
    x = (np.arange(W) + 0.5) / W
    img = np.ones((H, W, 3)) * np.array([0.40, 0.30, 0.20])
    img *= (0.6 + 0.5 * x)[None, :, None]
    return np.clip(img, 0, 0.45)


class Preview:
    """render_tv_preview: the backdrop's light is key_intensity × 0.7 + ambient_intensity × 0.3 of the authored."""

    def __init__(self, key_share=0.7):
        self.base = backdrop_linear()
        self.key_share = key_share
        self.calls: list[RelightParams] = []

    def __call__(self, params):
        self.calls.append(params)
        k = self.key_share * params.key_intensity + (1 - self.key_share) * params.ambient_intensity
        return synth.srgb_encode_u8(self.base * k)


def to_tv(img, cfg):
    W, H = cfg.hardware.tv.resolution_px
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)


def direct_ratio(room, tv_image, cfg):
    """Back irradiance of the TV / key-side irradiance of the room, from the direct synthesis."""
    d, w = room.d, room.d_omega
    tv = (room.render(to_tv(tv_image, cfg)) - room.base) @ synth.Y709
    e_tv = float((tv * np.clip(-d[..., 2], 0, None) * w).sum())
    k = synth.unit_dir(RING_AZ, RING_EL)
    e_key = float(((room.base @ synth.Y709) * np.clip(d @ k, 0, None) * w).sum())
    return e_tv / e_key


def test_authored_without_room(cfg):
    p = relight.solve(None, None, scene(), cfg)
    assert p.source == "authored" and p.iterations == 0 and p.residual is None
    np.testing.assert_allclose(p.key_direction_tv, np.array([0.5, 0.6, 0.62]) / np.linalg.norm([0.5, 0.6, 0.62]))
    assert p.key_color_temperature_k == 5600 and p.key_intensity == 1.0 and p.ambient_intensity == 1.0


def test_follows_the_room_key_light(cfg):
    room, _, arrays = synth.shared_room(cfg)
    p = relight.solve(room.base, arrays, scene(), cfg)            # no preview: direction and colour only
    assert p.source == "measured" and p.iterations == 0 and p.residual is None
    assert synth.angle(p.key_direction_tv, synth.unit_dir(RING_AZ, RING_EL)) < 3.0
    room_cct = cct_duv((room.base * room.d_omega[..., None]).sum(axis=(0, 1)))[0]
    assert p.key_color_temperature_k == pytest.approx(room_cct, abs=50)
    assert np.dot(p.ambient_rgb_lin, synth.Y709) == pytest.approx(1.0, abs=1e-6)
    assert p.ambient_rgb_lin[0] > p.ambient_rgb_lin[2]           # the room's diffuse light is warm
    assert p.model_dump()["source"] == "measured" and isinstance(p.cache_key(), str)


def test_clamps_to_the_scene_ranges(cfg):
    room, _, arrays = synth.shared_room(cfg)
    s = scene({"world": False, "azimuth_range_deg": [-30, 30], "elevation_range_deg": [20, 60],
               "color_temperature_range_k": [4500, 5200]})
    p = relight.solve(room.base, arrays, s, cfg)
    az, el = relight.angles_deg(p.key_direction_tv)
    assert az == pytest.approx(-30, abs=1e-6) and el == pytest.approx(20, abs=1e-6)
    assert p.key_color_temperature_k == 5200
    assert p.ambient_rgb_lin == [1.0, 1.0, 1.0]                  # world fixed by the scene
    assert relight.clamp_azimuth(170, -60, 60) == 60
    assert relight.clamp_azimuth(-170, -60, 60) == -60
    assert relight.clamp_azimuth(-100, 20, 120) == 20
    assert relight.clamp_azimuth(-175, 90, 170) == 170           # nearest bound across the +-180 seam
    assert relight.clamp_azimuth(10, -60, 60) == 10


@pytest.mark.parametrize("world", [True, False])
def test_converges_when_the_tv_overpowers_the_ring_light(cfg, world):
    room, _, arrays = synth.shared_room(cfg, tv_peak=(3.0, 3.1, 3.3))
    preview = Preview()
    ratio0 = direct_ratio(room, preview(RelightParams(key_direction_tv=[0, 1, 0], key_color_temperature_k=5600,
                                                      key_intensity=1.0)), cfg)
    assert ratio0 > 1.3                                           # back-lit at the authored exposure
    preview.calls.clear()
    params, details = relight.solve_with_details(room.base, arrays, scene({"world": world}), cfg, preview)
    assert params.source == "measured"
    assert 1 <= params.iterations == len(preview.calls) <= cfg.lighting.relight_iterations
    assert params.residual is not None and params.residual <= relight.RelightSettings().tolerance
    assert 0.5 <= params.key_intensity < 1.0
    assert params.ambient_intensity == (pytest.approx(params.key_intensity) if world else 1.0)
    # checked against the direct synthesis (not the prediction): back light at most the key light
    ratio = direct_ratio(room, preview(params), cfg)
    assert ratio == pytest.approx(1.0, abs=0.05)
    assert details["history"][0]["ratio"] == pytest.approx(ratio0, rel=0.05)


def test_intensity_range_is_respected(cfg):
    room, _, arrays = synth.shared_room(cfg, tv_peak=(0.15, 0.15, 0.16))   # a very dim TV: wants > x2
    preview = Preview()
    params = relight.solve(room.base, arrays, scene({"world": True}), cfg, preview)
    assert params.key_intensity == pytest.approx(2.0) and params.ambient_intensity == pytest.approx(2.0)
    assert params.residual > relight.RelightSettings().tolerance          # band not reachable within the range
    assert params.iterations <= cfg.lighting.relight_iterations
    narrow = scene({"world": True, "intensity_range": [0.8, 1.25]})
    p2 = relight.solve(room.base, arrays, narrow, cfg, Preview())
    assert p2.key_intensity == pytest.approx(1.25)


def test_inside_the_band_nothing_changes(cfg):
    room, _, arrays = synth.shared_room(cfg)
    preview = Preview()
    ratio = direct_ratio(room, preview(RelightParams(key_direction_tv=[0, 1, 0], key_color_temperature_k=5600,
                                                     key_intensity=1.0)), cfg)
    assert 0.25 < ratio < 1.0
    preview.calls.clear()
    params = relight.solve(room.base, arrays, scene(), cfg, preview)
    assert params.iterations == 1 and params.residual == 0.0 and params.key_intensity == 1.0
    assert len(preview.calls) == 1


def test_settings_from_a_future_config_section(cfg):
    class WithRelight:
        class lighting:   # noqa: N801 - stands for a LightingConfig with a `relight` sub-section
            relight = {"back_to_key_ratio": [0.1, 0.2], "intensity_range": [0.25, 4.0], "tolerance": 0.01}
            relight_iterations = 5

    s = relight.relight_settings(WithRelight())
    assert s.back_to_key_ratio == (0.1, 0.2) and s.intensity_range == (0.25, 4.0)
    assert relight.relight_settings(cfg) == relight.RelightSettings()
    assert relight.direction_from_angles(*relight.angles_deg([0.3, -0.2, 0.9])) == pytest.approx(
        list(np.array([0.3, -0.2, 0.9]) / np.linalg.norm([0.3, -0.2, 0.9])))
    assert math.isclose(relight.angles_deg([1, 0, 0])[0], 90.0)


def test_rejects_a_bare_transport_model(cfg):
    room, _, arrays = synth.shared_room(cfg)
    model, _ = tv_light.build_transport({k: v for k, v in synth.shared_room(cfg)[1].items()}, cfg, save=False)
    with pytest.raises(TypeError):
        relight.solve(room.base, model, scene(), cfg, Preview())
    assert relight.solve(room.base, (model, arrays), scene(), cfg, Preview()).iterations >= 1
