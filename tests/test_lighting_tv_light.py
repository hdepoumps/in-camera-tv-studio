"""TV light transport (studio.lighting.tv_light) on synthetic head-position HDRIs built here.

The synthetic room is independent of the module under test: its own equirect directions (convention of
ARCHITECTURE.md / studio.lighting.analysis), a ring-light disc on the left of the frame, a ceiling / floor glow, and
the TV as a planar area light at Z = 0 whose radiance is the displayed image decoded to linear (with a slight
angular fall-off and panel tint), rendered at the head position by ray-plane intersection.
"""
from __future__ import annotations

import functools
import math

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.lighting import tv_light
from studio.lighting.analysis import analyze_hdri, cct_duv

EQ_W, EQ_H = 512, 256
Y709 = np.array([0.2126, 0.7152, 0.0722])


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


# ---------------------------------------------------------------------------
# Synthetic room (shared with test_lighting_relight.py and test_lighting_validation.py)
# ---------------------------------------------------------------------------

def srgb_decode(x):
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb_encode_u8(lin):
    lin = np.clip(np.asarray(lin, np.float32), 0, 1)
    e = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(np.rint(e * 255), 0, 255).astype(np.uint8)


def unit_dir(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])


def sphere_dirs(H=EQ_H, W=EQ_W):
    u = np.arange(W) + 0.5
    v = np.arange(H) + 0.5
    phi = (u / W - 0.5) * 2 * np.pi
    th = (0.5 - v / H) * np.pi
    P, T = np.meshgrid(phi, th)
    d = np.stack([-np.sin(P) * np.cos(T), np.sin(T), np.cos(P) * np.cos(T)], axis=-1)   # standard export
    d_omega = (2 * np.pi / W) * (np.pi / H) * np.cos(T)
    return d, d_omega


class SyntheticRoom:
    """Head-position HDRI = room (ring light + ceiling / floor) + TV area light showing an image."""

    def __init__(self, cfg, head=(0.0, 0.25, 0.35), ring=(-45.0, 15.0, 6.0, (30.0, 29.0, 27.0)),
                 ceiling=(0.035, 0.030, 0.022), floor=(0.012, 0.011, 0.009), tv_peak=(0.95, 1.0, 1.08),
                 falloff=0.3, full_white_gain=1.0, zone_gain=None, sample_div=8):
        self.cfg = cfg
        self.full_white_gain = full_white_gain
        d, self.d_omega = sphere_dirs()
        self.d = d
        base = np.where(d[..., 1:2] > 0, np.array(ceiling), np.array(floor)).astype(np.float64)
        if ring is not None:
            az, el, r, rgb = ring
            base[d @ unit_dir(az, el) > math.cos(math.radians(r))] = rgb
        self.base = base
        tw, th = cfg.hardware.tv.active_area_m
        rw, rh = cfg.hardware.tv.resolution_px
        head = np.asarray(head, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -head[2] / d[..., 2]
            X = head[0] + t * d[..., 0]
            Y = head[1] + t * d[..., 1]
        self.inside = (d[..., 2] < -1e-6) & (np.abs(X) <= tw / 2) & (np.abs(Y) <= th / 2)
        u = X / (tw / rw) + (rw - 1) / 2
        v = (rh - 1) / 2 - Y / (th / rh)
        self.u_tv = np.where(self.inside, u, -1)
        self.div = sample_div
        self.mapx = np.where(self.inside, (u + 0.5) / sample_div - 0.5, 0).astype(np.float32)
        self.mapy = np.where(self.inside, (v + 0.5) / sample_div - 0.5, 0).astype(np.float32)
        self.emit = np.where(self.inside, np.clip(-d[..., 2], 0, 1) ** falloff, 0.0)[..., None] * np.array(tv_peak)
        self.tv_res = (int(rw), int(rh))
        self.zone_gain = zone_gain       # callable(u_tv) -> gain map: a panel that departs from the transport
        self.image = None

    def render(self, tv_image):
        img = np.asarray(tv_image)
        lut = srgb_decode(np.arange(256) / 255.0).astype(np.float32)
        lin = lut[img]
        rw, rh = self.tv_res
        small = cv2.resize(lin, (rw // self.div, rh // self.div), interpolation=cv2.INTER_AREA)
        s = cv2.remap(small, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tv = self.emit * s
        if self.full_white_gain < 1:
            # power limiting: the panel caps its mean light output at full_white_gain x a full-white screen
            p_full = float(srgb_decode(round(self.cfg.lighting.tv_zone_level * 255) / 255))
            p = float(lin.reshape(-1, 3).mean(axis=0, dtype=np.float64) @ Y709)
            tv = tv * min(1.0, self.full_white_gain * p_full / max(p, 1e-12))
        if self.zone_gain is not None:
            tv = tv * self.zone_gain(self.u_tv)[..., None]
        return (self.base + tv).astype(np.float32)

    # Display + provider interface (validation, session flow)
    async def show(self, image, pattern_id):
        self.image = np.asarray(image)

    def __call__(self, name):
        return self.render(self.image)


def backdrops(cfg):
    """Three bright backdrops (no large dark area) with structure inside the zones (cached, read-only)."""
    return _backdrops(tuple(cfg.hardware.tv.resolution_px))


@functools.lru_cache(maxsize=2)
def _backdrops(resolution):
    W, H = resolution
    xx, yy = np.meshgrid((np.arange(W, dtype=np.float32) + 0.5) / W, (np.arange(H, dtype=np.float32) + 0.5) / H)
    # warm sunset, bright on the left, with a sun disc inside the top-left zone
    c0, c1 = np.array([0.85, 0.45, 0.18], np.float32), np.array([0.30, 0.25, 0.55], np.float32)
    sunset = ((1 - xx)[..., None] * c0 + xx[..., None] * c1) * (0.55 + 0.45 * (1 - yy))[..., None]
    sunset[((xx - 0.15) ** 2 * 3.2 + (yy - 0.25) ** 2) < 0.01] = [1.0, 0.9, 0.7]
    # blue sky gradient
    s0, s1 = np.array([0.30, 0.50, 0.95], np.float32), np.array([0.80, 0.82, 0.85], np.float32)
    sky = (1 - yy)[..., None] * s0 + yy[..., None] * s1
    # warm interior with a bright window on the right and stripes
    interior = np.ones((H, W, 3), np.float32) * np.array([0.42, 0.32, 0.22], np.float32)
    interior *= (0.85 + 0.15 * np.sin(xx * 40))[..., None]
    interior[(xx > 0.7) & (xx < 0.9) & (yy > 0.1) & (yy < 0.6)] = [0.9, 0.95, 1.0]
    out = {"sunset": srgb_encode_u8(sunset), "sky": srgb_encode_u8(sky), "interior": srgb_encode_u8(interior)}
    for img in out.values():
        img.setflags(write=False)
    return out


def captures(cfg, room):
    return {name: room.render(img) for name, img in tv_light.transport_capture_images(cfg)}


_SHARED: dict = {}


def shared_room(cfg, **room_kwargs):
    """(room, captures, transport arrays) for these room settings, built once per test session (read-only)."""
    key = repr(sorted(room_kwargs.items()))
    if key not in _SHARED:
        room = SyntheticRoom(cfg, **room_kwargs)
        caps = captures(cfg, room)
        _, arrays = tv_light.build_transport(caps, cfg, save=False)
        _SHARED[key] = (room, caps, arrays)
    return _SHARED[key]


# independent measurements on the synthetic HDRIs
def energy_y(hdr, d_omega):
    return float(((np.asarray(hdr, np.float64) @ Y709) * d_omega).sum())


def light_vec(hdr, d, d_omega):
    Y = (np.clip(np.asarray(hdr, np.float64), 0, None) @ Y709) * d_omega
    return (Y[..., None] * d).sum(axis=(0, 1))


def angle(a, b):
    c = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


def mean_cct(hdr, d_omega):
    return cct_duv((np.asarray(hdr, np.float64) * d_omega[..., None]).sum(axis=(0, 1)))[0]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_capture_images(cfg):
    imgs = tv_light.transport_capture_images(cfg)
    cols, rows = cfg.lighting.tv_zones
    names = [n for n, _ in imgs]
    assert names[0] == "black" and names[-1] == "full_white" and len(imgs) == cols * rows + 2
    W, H = cfg.hardware.tv.resolution_px
    level = round(cfg.lighting.tv_zone_level * 255)
    for _, img in imgs:
        assert img.shape == (H, W, 3) and img.dtype == np.uint8
    assert imgs[0][1].max() == 0
    zones = np.stack([img for n, img in imgs[1:-1]]).astype(int)
    assert set(np.unique(zones)) == {0, level}
    np.testing.assert_array_equal(zones.sum(axis=0), imgs[-1][1].astype(int))   # zones tile the panel
    assert (imgs[-1][1] == level).all()
    assert len({tv_light.display_id(i) for i in range(len(imgs))}) == len(imgs)
    assert all(not 0 <= tv_light.display_id(i) <= 249 and tv_light.display_id(i) != -1 for i in range(len(imgs)))


def test_zone_coefficients_use_the_linear_level(cfg):
    imgs = dict(tv_light.transport_capture_images(cfg))
    grid = tuple(cfg.lighting.tv_zones)
    lvl = float(srgb_decode(round(cfg.lighting.tv_zone_level * 255) / 255))
    assert lvl == pytest.approx(0.52, abs=0.01)
    c = tv_light.zone_coefficients(imgs["zone_r0_c1"], grid, lvl)
    expected = np.zeros((grid[0] * grid[1], 3))
    expected[1] = 1.0
    np.testing.assert_allclose(c, expected, atol=1e-6)
    np.testing.assert_allclose(tv_light.zone_coefficients(imgs["full_white"], grid, lvl), 1.0, atol=1e-6)


def test_transport_recovered(cfg):
    room = SyntheticRoom(cfg)
    caps = captures(cfg, room)
    transport, arrays = tv_light.build_transport(caps, cfg, save=False)
    assert transport.zones == tuple(cfg.lighting.tv_zones)
    assert transport.equirect_size == (EQ_W, EQ_H)
    np.testing.assert_allclose(arrays["room"], room.base, atol=1e-6)
    black = caps["black"].astype(np.float64)
    for k, name in enumerate(tv_light.zone_names(cfg)):
        truth = caps[name] - black
        np.testing.assert_allclose(arrays["zones"][k], np.clip(truth, 0, None), atol=1e-5)
        assert truth.sum() > 0
    add = arrays["additivity"]
    assert add["available"] and add["ok"] and not add["brightness_limiting"]
    assert add["ratio_y"] == pytest.approx(1.0, abs=1e-3)
    # a zone image is predicted exactly
    for name, img in tv_light.transport_capture_images(cfg):
        np.testing.assert_allclose(tv_light.predict_hdr(arrays, img, cfg), caps[name], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["sunset", "sky", "interior"])
def test_prediction_matches_direct_synthesis(cfg, name):
    room, _, arrays = shared_room(cfg)
    img = backdrops(cfg)[name]
    direct = room.render(img)
    pred = tv_light.predict_hdr(arrays, img, cfg)
    d, w = room.d, room.d_omega
    # whole light (room + TV)
    assert angle(light_vec(direct, d, w), light_vec(pred, d, w)) < 10.0
    assert energy_y(direct, w) / energy_y(pred, w) == pytest.approx(1.0, abs=0.15)
    assert abs(mean_cct(direct, w) - mean_cct(pred, w)) < 300
    a_d, a_p = analyze_hdri(direct), analyze_hdri(pred)
    assert angle(a_d.dominant_direction_tv, a_p.dominant_direction_tv) < 10.0
    assert abs(a_d.cct_k - a_p.cct_k) < 300
    # TV light alone: the part the transport has to get right
    tv_d, tv_p = direct - room.base, pred - room.base
    assert angle(light_vec(tv_d, d, w), light_vec(tv_p, d, w)) < 10.0
    assert energy_y(tv_d, w) / energy_y(tv_p, w) == pytest.approx(1.0, abs=0.15)
    # TV light alone can be very blue (sky: > 13000 K) where kelvins are meaningless: compare in mireds
    # (300 K at 6500 K = 7 mired)
    mired = 1e6 / mean_cct(np.clip(tv_d, 0, None), w) - 1e6 / mean_cct(np.clip(tv_p, 0, None), w)
    assert abs(mired) < 7
    # the module's own measurements agree with the independent ones
    assert tv_light.angle_deg(tv_light.light_vector(pred), light_vec(pred, d, w)) < 0.1
    assert float(tv_light.sphere_energy_rgb(pred) @ Y709) == pytest.approx(energy_y(pred, w), rel=1e-6)


def test_zones_matter_for_an_asymmetric_backdrop(cfg):
    """A single-coefficient TV model misses the side of the light; the zone model does not."""
    room, _, arrays = shared_room(cfg, ring=None)
    img = backdrops(cfg)["sunset"]
    tv_d = room.render(img) - room.base
    tv_p = tv_light.predict_hdr(arrays, img, cfg) - arrays["room"]
    lvl = float(arrays["level_lin"])
    uniform = srgb_decode(img / 255.0).reshape(-1, 3).mean(axis=0) / lvl
    tv_u = np.einsum("c,khwc->hwc", uniform, arrays["zones"])
    d, w = room.d, room.d_omega
    err_zones = angle(light_vec(tv_d, d, w), light_vec(tv_p, d, w))
    err_uniform = angle(light_vec(tv_d, d, w), light_vec(tv_u, d, w))
    assert err_zones < 0.5 * err_uniform
    assert err_zones < 5.0


def test_brightness_limiting_detected(cfg):
    room = SyntheticRoom(cfg, full_white_gain=0.7)
    caps = captures(cfg, room)
    rep = tv_light.additivity_report(caps, cfg)
    assert rep["brightness_limiting"] and not rep["ok"]
    assert rep["ratio_y"] == pytest.approx(0.7, abs=0.01)
    assert all(r == pytest.approx(0.7, abs=0.01) for r in rep["ratio_rgb"])
    assert rep["warning"] == tv_light.TEXT_BRIGHTNESS_LIMITING and rep["warning_params"]["pct"] == "70"
    _, arrays = tv_light.build_transport(caps, cfg, save=False)
    assert arrays["additivity"]["brightness_limiting"]
    full = dict(tv_light.transport_capture_images(cfg))["full_white"]
    w = room.d_omega
    # corrected prediction of the full-white screen; a single zone is not dimmed
    assert energy_y(tv_light.predict_hdr(arrays, full, cfg), w) == pytest.approx(energy_y(caps["full_white"], w),
                                                                                rel=0.01)
    tv_measured = energy_y(caps["full_white"] - caps["black"], w)
    tv_uncorrected = energy_y(tv_light.predict_hdr(arrays, full, cfg, brightness_limiting=False) - caps["black"], w)
    assert tv_uncorrected / tv_measured == pytest.approx(1 / 0.7, rel=0.01)
    zone = dict(tv_light.transport_capture_images(cfg))["zone_r1_c1"]
    np.testing.assert_allclose(tv_light.predict_hdr(arrays, zone, cfg), caps["zone_r1_c1"], rtol=1e-4, atol=1e-5)
    # an additive panel passes
    assert tv_light.additivity_report(captures(cfg, SyntheticRoom(cfg)), cfg)["ok"]
    # without a full-white capture the check is simply not available
    caps.pop("full_white")
    assert tv_light.additivity_report(caps, cfg)["available"] is False


def test_presenter_irradiance_axes(cfg):
    d, w = sphere_dirs()
    uniform = np.ones((EQ_H, EQ_W, 3), np.float32)
    for v in tv_light.presenter_irradiance(uniform).values():
        assert v == pytest.approx(math.pi, rel=0.01)     # E = pi * L for a uniform sphere
    for (az, el), expected in [((90, 0), "right"), ((-90, 0), "left"), ((0, 0), "front"), ((180, 0), "back"),
                               ((0, 80), "top")]:
        img = np.zeros((EQ_H, EQ_W, 3), np.float32)
        img[d @ unit_dir(az, el) > math.cos(math.radians(8))] = 10.0
        e = tv_light.presenter_irradiance(img)
        assert max(e, key=e.get) == expected
        n = np.array(tv_light.PRESENTER_NORMALS[expected])
        truth = float(((img @ Y709) * np.clip(d @ n, 0, None) * w).sum())
        assert e[expected] == pytest.approx(truth, rel=1e-6)
    # the TV (behind the presenter) lights the back
    room = SyntheticRoom(cfg, ring=None)
    tv = room.render(backdrops(cfg)["sky"]) - room.base
    e = tv_light.presenter_irradiance(tv)
    assert e["back"] > 5 * e["front"]


def test_save_and_load(cfg, tmp_path):
    local = cfg.model_copy(update={"session": cfg.session.model_copy(update={"lighting_folder": str(tmp_path)})})
    room = SyntheticRoom(cfg, full_white_gain=0.8)
    transport, arrays = tv_light.build_transport(captures(cfg, room), local, stamp="20260101-120000")
    folder = tmp_path / "20260101-120000"
    assert (folder / "transport.json").is_file() and (folder / "transport.npz").is_file()
    assert (folder / transport.files["room_hdr"]).is_file()
    assert (folder / "capture_full_white.hdr").is_file()
    assert any("brightness limiting" in n for n in transport.notes)
    # a second capture with the same stamp gets its own folder; the newest is loaded
    tv_light.build_transport(captures(cfg, SyntheticRoom(cfg)), local, stamp="20260101-120000")
    assert len(tv_light.transport_folders(local)) == 2
    loaded_t, loaded = tv_light.load_transport(local, folder)
    assert loaded_t.zones == transport.zones and loaded_t.files == transport.files
    assert loaded["additivity"]["brightness_limiting"]
    img = backdrops(cfg)["interior"]
    np.testing.assert_allclose(tv_light.predict_hdr(loaded, img, cfg), tv_light.predict_hdr(arrays, img, cfg),
                               rtol=1e-5, atol=1e-6)
    assert tv_light.load_transport(local) is not None
    empty = cfg.model_copy(update={"session": cfg.session.model_copy(update={"lighting_folder": str(tmp_path / "x")})})
    assert tv_light.load_transport(empty) is None


def test_low_resolution_previews_and_downscaling(cfg):
    room, caps, arrays = shared_room(cfg)
    img = backdrops(cfg)["sunset"]
    small = cv2.resize(img, (384, 216), interpolation=cv2.INTER_AREA)
    w = room.d_omega
    assert energy_y(tv_light.predict_hdr(arrays, small, cfg), w) == pytest.approx(
        energy_y(tv_light.predict_hdr(arrays, img, cfg), w), rel=0.01)
    # captures larger than the analysis width are stored downscaled (2:1 kept)
    big = {k: cv2.resize(v, (2048, 1024), interpolation=cv2.INTER_LINEAR) for k, v in caps.items()}
    t, a = tv_light.build_transport(big, cfg, save=False)
    assert t.equirect_size == (1024, 512) and a["zones"].shape[1:] == (512, 1024, 3)
    # the analysis settings tolerate the TV-light keys of the lighting section
    assert tv_light.analysis_settings(cfg).analysis_width_px == 1024


def test_equirect_handedness_checked_on_the_transport(cfg):
    """A standard export read with the default `lighting.mirror` passes; the same captures mirrored (or read with
    the other setting) are refused: the left zones of the TV must light the head from -X."""
    room = SyntheticRoom(cfg)
    caps = captures(cfg, room)
    transport, _ = tv_light.build_transport(caps, cfg, save=False)
    assert transport.equirect_mirror is True
    assert any("handedness checked" in n for n in transport.notes)
    names = tv_light.zone_names(cfg)
    black = caps["black"]
    zones = np.stack([np.clip(caps[n] - black, 0, None) for n in names])
    h = tv_light.check_handedness(zones, names, cfg)
    assert h["ok"] is True and h["x_left"] < 0 < h["x_right"]
    mirrored = {k: np.ascontiguousarray(v[:, ::-1]) for k, v in caps.items()}
    with pytest.raises(tv_light.TransportError) as err:
        tv_light.build_transport(mirrored, cfg, save=False)
    assert err.value.params == {"value": "true", "other": "false"}
    other = cfg.model_copy(update={"lighting": cfg.lighting.model_copy(update={"mirror": False})})
    with pytest.raises(tv_light.TransportError):
        tv_light.build_transport(caps, other, save=False)
