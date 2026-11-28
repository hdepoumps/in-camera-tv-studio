"""Relay: quick indicators on synthetic raw frames."""
from __future__ import annotations

import numpy as np
import pytest

from relay.local_analysis import analyze_frame, flicker_indicator, moire_indicator
from relay.relay import relay_settings
from studio.config import load_config
from studio.image_io import linear_to_srgb, to_uint8


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def bands(amplitude, cycles, H=480, W=270, level=0.4):
    v = np.arange(H)[:, None]
    lin = level * (1 + amplitude * np.sin(2 * np.pi * cycles * v / H + 0.3))
    return np.repeat(np.repeat(lin, W, axis=1)[..., None], 3, axis=2).astype(np.float32)


def test_flicker_measured():
    lum = bands(0.03, 7)[..., 0]
    amp, f = flicker_indicator(lum, 1.5, 60)
    assert f == pytest.approx(7, abs=0.5)
    assert amp == pytest.approx(0.03, rel=0.2)
    amp0, _ = flicker_indicator(np.full((480, 270), 0.4), 1.5, 60)
    assert amp0 < 1e-6
    # vertical bands (rotated sensor) are read along the columns
    amp_v, f_v = flicker_indicator(lum.T.copy(), 1.5, 60, rows_axis=1)
    assert f_v == pytest.approx(7, abs=0.5) and amp_v == pytest.approx(0.03, rel=0.2)


def test_analyze_frame(cfg):
    img = to_uint8(linear_to_srgb(bands(0.03, 7)))
    r = analyze_frame(img, cfg, code_reader=lambda im, c: 42)
    assert r["pattern_code"] == 42 and r["code_reader_available"]
    assert r["size"] == [270, 480]
    assert r["flicker"]["ok"] is False             # 3 % > thresholds.flicker_amplitude_max
    assert r["flicker"]["cycles_per_frame"] == pytest.approx(7, abs=0.5)
    flat = analyze_frame(np.full((480, 270, 3), 128, np.uint8), cfg, code_reader=False)
    assert flat["flicker"]["ok"] is True and flat["code_reader_available"] is False and flat["pattern_code"] is None
    assert flat["clipping"] == {"high_fraction": 0.0, "low_fraction": 0.0}
    saturated = analyze_frame(np.full((64, 64, 3), 255, np.uint8), cfg, code_reader=False)
    assert saturated["clipping"]["high_fraction"] == 1.0


def test_flicker_threshold_from_cfg():
    strict = load_config(use_local=False, overrides={"thresholds": {"flicker_amplitude_max": 0.0001}})
    img = to_uint8(linear_to_srgb(bands(0.003, 7)))
    assert analyze_frame(img, strict, code_reader=False)["flicker"]["ok"] is False


def test_rotated_send_reads_bands_along_columns():
    cfg = load_config(use_local=False, overrides={"capture": {"relay": {"send_rotation_deg": 90}}})
    img = to_uint8(linear_to_srgb(bands(0.03, 7)))
    rotated = np.ascontiguousarray(np.transpose(img, (1, 0, 2)))   # bands now vertical
    r = analyze_frame(rotated, cfg, code_reader=False)
    assert r["flicker"]["cycles_per_frame"] == pytest.approx(7, abs=0.5)


def test_failing_code_reader(cfg):
    def broken(im, c):
        raise RuntimeError("module being written")
    r = analyze_frame(np.full((64, 64, 3), 128, np.uint8), cfg, code_reader=broken)
    assert r["pattern_code"] is None


def test_moire_and_sharpness(cfg):
    x = np.arange(270)[None, :]
    y = np.arange(480)[:, None]
    fine = ((x + y) % 2).astype(np.float32)            # pixel checkerboard: high-frequency energy
    smooth = np.repeat(0.5 * np.cos(2 * np.pi * y / 480.0), 270, axis=1).astype(np.float32)
    assert moire_indicator(fine, 0.5) > 0.9
    assert moire_indicator(smooth, 0.5) < 0.05
    img_fine = to_uint8(np.repeat(fine[..., None], 3, axis=2) * 0.6 + 0.2)
    img_smooth = to_uint8(np.repeat((smooth * 0.3 + 0.5)[..., None], 3, axis=2))
    r_fine = analyze_frame(img_fine, cfg, code_reader=False)
    r_smooth = analyze_frame(img_smooth, cfg, code_reader=False)
    assert r_fine["sharpness"]["laplacian_variance"] > r_smooth["sharpness"]["laplacian_variance"]
    assert r_fine["moire"]["high_freq_energy"] > r_smooth["moire"]["high_freq_energy"]


def test_settings_from_cfg():
    cfg = load_config(use_local=False, overrides={"capture": {"relay": {"jpeg_quality": 80, "analyze_every": 3}}})
    p = relay_settings(cfg)
    assert p.jpeg_quality == 80 and p.analyze_every == 3
    assert relay_settings(load_config(use_local=False)).jpeg_quality == 95   # from config/studio.yaml
