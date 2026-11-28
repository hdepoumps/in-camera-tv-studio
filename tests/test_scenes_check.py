"""Tests of scenes/check_scenes.py and of the scenes themselves (every scene must pass the stricter design targets)."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.config import load_config  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # needed before exec: dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


cs = _load("check_scenes", ROOT / "scenes" / "check_scenes.py")

# Design targets of the proposals (stricter than the configuration floor): see scenes/README.md.
DESIGN_MIN_LSTAR = 35.0
DESIGN_MEAN_LSTAR = 55.0
EXPECTED_SCENES = {
    "cartes-bright-library", "cartes-reading-room", "cartes-lavender-studio", "cartes-stylized-hemicycle",
    "fanfa-festive-street", "fanfa-sunny-arena", "fanfa-bodega", "fanfa-banda-bandstand",
}


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def reports(cfg):
    return {r.id: r for r in cs.check_all(cfg, step_px=8.0)}


def minimal_scene(**over):
    s = {
        "version": 1, "id": "neutral-test", "name": "Test", "brand": "neutral", "description": "Test scene.",
        "translations": {"fr": {"name": "Test", "description": "Scène de test."}},
        "palette": {"paper": "#efe9dd"},
        "background": {"type": "gradient", "top": "#f3eee6", "bottom": "#efe9dd"},
        "lights": [{"type": "hemisphere", "color": "#ffffff", "intensity": 1.8, "ground_color": "#efe6d6"},
                   {"type": "directional", "color": "#ffffff", "intensity": 1.4, "direction": [0.5, -0.5, -0.707]}],
        "key_light": {"direction": [-0.5, 0.5, 0.707], "color_temperature_k": 4500},
        "objects": [{"id": "wall", "type": "box", "position": [0, 0.5, -3], "size": [8, 4, 0.1],
                     "material": {"color": "#e9e1d2"}}],
    }
    s.update(over)
    return s


# ---------------------------------------------------------------------------
# The scenes of the repository
# ---------------------------------------------------------------------------

def test_all_expected_scenes_exist(cfg):
    ids = {p.parent.name for p in cs.list_scenes(cfg)}
    assert EXPECTED_SCENES <= ids


def test_every_scene_passes(reports):
    for sid, r in reports.items():
        assert r.ok, (sid, [(i.path, i.message) for i in r.errors()])


def test_no_design_warning(reports):
    # seam contrast, caption area, design mean, key light, primitive budget...: none at the reference pose
    for sid, r in reports.items():
        assert not r.warnings(), (sid, [(i.path, i.message) for i in r.warnings()])


def test_luminance_targets(reports):
    for sid, r in reports.items():
        m = r.metrics
        assert m["camera_mean_lstar"] >= DESIGN_MEAN_LSTAR, sid
        assert m["tv_mean_lstar"] >= DESIGN_MEAN_LSTAR, sid
        assert m["camera_dark_fraction"] < 0.01 and m["tv_dark_fraction"] < 0.01, sid
        assert m["min_lstar_threshold"] >= DESIGN_MIN_LSTAR, sid
        surfaces = {k: v for k, v in m["color_lstar"].items() if not k.endswith(".emissive")}
        assert min(surfaces.values()) >= DESIGN_MIN_LSTAR, (sid, min(surfaces.items(), key=lambda kv: kv[1]))


def test_extension_band_covered(reports):
    for sid, r in reports.items():
        m = r.metrics
        assert m["band_image_fraction"] > 0.2, sid                 # the camera sees above the TV
        assert m["band_min_lstar"] >= DESIGN_MIN_LSTAR, sid
        assert m.get("band_background_min_lstar", 100.0) >= DESIGN_MIN_LSTAR, sid
        assert m["content_y_max_m"] >= 0.467 + 1.0, sid             # content 1 m above the top of the TV
        assert m["backdrop_z_max_m"] <= 0.0, sid


def test_scene_content_rules(cfg):
    for path in cs.list_scenes(cfg):
        s = cs.load_scene(path)
        assert s["id"] == path.parent.name
        assert s["translations"]["fr"]["name"] and s["translations"]["fr"]["description"]
        assert 3200 <= s["key_light"]["color_temperature_k"] <= 5600
        assert s["constraints"]["min_lstar"] >= DESIGN_MIN_LSTAR
        gltf = [o for _, o, _ in cs.walk_objects(s["objects"]) if isinstance(o, dict) and o.get("type") == "gltf"]
        assert gltf, s["id"]
        for o in gltf:
            assert o["src"] is None or isinstance(o["src"], str)
            assert o["fallback"] and o["pixal3d"]["brief"] and o["target_height_m"] > 0
            brief = o["pixal3d"]["brief"]
            assert "neutral" in brief
            assert "three-quarter" in brief or "straight front view" in brief   # single-view or multi-view source
        assert len(cs.flatten_shapes(s["objects"])) <= 70
        # no French leftovers in the structure (keys are checked by validate_structure)
        text = json.dumps({k: v for k, v in s.items() if k != "translations"}, ensure_ascii=False)
        for word in ("materiau", "couleur", "dimensions", "substitut", "lumiere"):
            assert word not in text, (s["id"], word)


def test_props_are_visible(reports):
    for sid, r in reports.items():
        cam = r.metrics["slot_camera_share"]
        tv = r.metrics["slot_tv_share"]
        assert any(v > 0.005 for v in cam.values()), sid          # at least one prop really in the frame
        for slot, share in cam.items():
            assert share > 0 or tv[slot] > 0, (sid, slot)         # nothing invisible in both views


def test_ring_light_side_matches_key_light(reports, cfg):
    for path in cs.list_scenes(cfg):
        s = cs.load_scene(path)
        side = reports[s["id"]].metrics["ring_light_side"]
        x = s["key_light"]["direction"][0]
        assert side == ("left" if x < 0 else "right"), s["id"]
        desc = s["key_light"]["description"]
        assert f"ring light on the {side}" in desc, s["id"]


# ---------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------

def test_lstar_reference_values():
    assert cs.lstar_hex("#ffffff") == pytest.approx(100.0, abs=0.01)
    assert cs.lstar_hex("#000000") == pytest.approx(0.0, abs=0.01)
    assert cs.lstar_hex("#777777") == pytest.approx(50.03, abs=0.1)
    # brand darks that must stay out of large areas
    assert cs.lstar_hex("#9b151e") < 35 and cs.lstar_hex("#4b2a7f") < 35 and cs.lstar_hex("#3a342a") < 30


def test_check_colors_flags_dark_surface(cfg):
    s = minimal_scene()
    s["objects"][0]["material"]["color"] = "#3a342a"
    s["palette"]["ink"] = "#3a342a"
    issues, lstars = cs.check_colors(s, cfg)
    levels = {i.path: i.level for i in issues}
    assert levels["objects[0].material.color"] == "error"
    assert levels["palette.ink"] == "warning"
    assert lstars["objects[0].material.color"] < 30


def test_scene_threshold_raised_by_constraints(cfg):
    assert cs.scene_min_lstar(minimal_scene(), cfg) == cfg.scenes.min_lstar
    assert cs.scene_min_lstar(minimal_scene(constraints={"min_lstar": 42}), cfg) == 42


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

def test_valid_minimal_scene():
    assert not [i for i in cs.validate_structure(minimal_scene()) if i.level == "error"]


@pytest.mark.parametrize("mutate,path", [
    (lambda s: s["objects"][0].update(materiau={"couleur": "#ffffff"}), "objects[0].materiau"),
    (lambda s: s["objects"][0]["material"].update(color="#fff"), "objects[0].material.color"),
    (lambda s: s["objects"].append(dict(s["objects"][0])), "objects[1].id"),
    (lambda s: s.update(background={"type": "gradient", "top": "#ffffff"}), "background.bottom"),
    (lambda s: s.update(brand="other"), "brand"),
    (lambda s: s["objects"].append({"id": "slot", "type": "gltf", "position": [0, 0, -1], "src": None}),
     "objects[1].fallback"),
    (lambda s: s["objects"].append({"id": "slot", "type": "gltf", "position": [0, 0, -1], "src": None,
                                    "fallback": {"id": "g", "type": "group", "position": [0, 0, 0], "children": []}}),
     "objects[1].fallback[0]"),
    (lambda s: s["key_light"].pop("color_temperature_k"), "key_light.color_temperature_k"),
])
def test_structure_errors(mutate, path):
    s = minimal_scene()
    mutate(s)
    errors = [i.path for i in cs.validate_structure(s) if i.level == "error"]
    assert path in errors, errors


def test_folder_name_must_match_id(tmp_path):
    folder = tmp_path / "other-name"
    folder.mkdir()
    errors = [i.path for i in cs.validate_structure(minimal_scene(), folder) if i.level == "error"]
    assert "id" in errors


# ---------------------------------------------------------------------------
# Ray casting
# ---------------------------------------------------------------------------

def _shape(obj):
    (s,) = cs.flatten_shapes([obj])
    return s


def test_box_hit_distance_and_normal():
    s = _shape({"id": "b", "type": "box", "position": [0, 0, -5], "size": [2, 2, 2], "material": {"color": "#ffffff"}})
    O = np.array([0.0, 0.0, 2.0])
    D = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    t, n, back = cs.intersect(s, O, D)
    assert t[0] == pytest.approx(6.0)
    assert np.allclose(n[0], [0, 0, 1])
    assert math.isinf(t[1]) and not back[0]


def test_rotated_plane_floor():
    s = _shape({"id": "f", "type": "plane", "position": [0, -1, -2], "size": [4, 4], "rotation_deg": [-90, 0, 0],
                "material": {"color": "#ffffff"}})
    O = np.array([0.0, 0.0, 0.0])
    d = np.array([[0.0, -1.0, -1.0]]) / math.sqrt(2)
    t, n, back = cs.intersect(s, O, d)
    assert t[0] == pytest.approx(math.sqrt(2))
    assert np.allclose(n[0], [0, 1, 0], atol=1e-9) and not back[0]
    # the same plane seen from below is its back face
    t2, _, back2 = cs.intersect(s, np.array([0.0, -2.0, -2.0]), np.array([[0.0, 1.0, 0.0]]))
    assert t2[0] == pytest.approx(1.0) and back2[0]


def test_cone_and_sphere():
    cone = _shape({"id": "c", "type": "cylinder", "position": [0, 0, -4], "radius": 1.0, "radius_top": 0.0,
                   "height": 2.0, "material": {"color": "#ffffff"}})
    O = np.array([0.0, 0.0, 0.0])
    D = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    t, _, _ = cs.intersect(cone, O, D)
    assert t[0] == pytest.approx(3.5)          # radius 0.5 at mid height: z = -4 + 0.5
    O2 = np.array([0.0, 0.9, 0.0])            # near the apex: radius 0.05
    t2, _, _ = cs.intersect(cone, O2, D[:1])
    assert t2[0] == pytest.approx(3.95)
    sph = _shape({"id": "s", "type": "sphere", "position": [0, 0, -4], "radius": 1.0, "material": {"color": "#ffffff"}})
    t3, n3, _ = cs.intersect(sph, O, D[:1])
    assert t3[0] == pytest.approx(3.0) and np.allclose(n3[0], [0, 0, 1])


def test_fallback_in_slot_frame():
    slot = {"id": "slot", "type": "gltf", "position": [1.0, 0.0, -3.0], "rotation_deg": [0, 90, 0], "src": None,
            "fallback": [{"id": "part", "type": "box", "position": [1.0, 0.0, 0.0], "size": [0.1, 0.1, 0.1],
                          "material": {"color": "#ffffff"}}]}
    (s,) = cs.flatten_shapes([slot])
    assert np.allclose(s.center, [1.0, 0.0, -4.0])    # +X local becomes -Z after a 90 deg yaw


def test_euler_order_is_xyz():
    R = cs.euler_xyz_matrix([90, 90, 0])
    Rx = cs.euler_xyz_matrix([90, 0, 0])
    Ry = cs.euler_xyz_matrix([0, 90, 0])
    assert np.allclose(R, Rx @ Ry)


def test_gradient_background():
    bg = {"type": "gradient", "top": "#ffffff", "bottom": "#000000"}
    D = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    rgb = cs.linear_to_srgb(cs.background_linear(bg, D))
    assert np.allclose(rgb[0], 1.0) and np.allclose(rgb[1], 0.0)
    assert np.allclose(rgb[2], 0.5, atol=1e-6)        # elevation 0 -> s = 0.5 in encoded sRGB


# ---------------------------------------------------------------------------
# View analysis
# ---------------------------------------------------------------------------

def test_assumed_pose_matches_architecture(cfg):
    K, R, t, C = cs.assumed_pose(cfg)
    a = cfg.setup_assumptions
    tv = cfg.hardware.tv
    assert C[1] == pytest.approx(a.camera_height_m - (tv.active_bottom_height_m + tv.active_area_m[1] / 2))
    assert C[2] == pytest.approx(a.camera_to_presenter_m + a.presenter_to_screen_m)
    assert np.allclose(-R.T @ t, C)
    # the camera looks horizontally: the point straight ahead at lens height projects on the principal point
    uv = cs.project(np.array([[0.0, C[1], -5.0]]), K, R, t)[0]
    assert np.allclose(uv, [K[0, 2], K[1, 2]])


def test_dark_background_in_band_is_an_error(cfg):
    s = minimal_scene(background={"type": "color", "top": "#202020"})
    s["objects"][0]["size"] = [8, 1.0, 0.1]
    s["objects"][0]["position"] = [0, -0.5, -3]       # the wall stops below the seam: the band sees the background
    issues, m = cs.analyze_views(s, cfg, step_px=16)
    paths = [i.path for i in issues if i.level == "error"]
    assert "extension_band" in paths
    assert m["band_object_coverage"] < 1.0


def test_light_scene_passes_and_object_in_front_fails(cfg):
    issues, m = cs.analyze_views(minimal_scene(), cfg, step_px=16)
    assert not [i for i in issues if i.level == "error"], issues
    assert m["band_object_coverage"] == pytest.approx(1.0)
    s = minimal_scene()
    s["objects"].append({"id": "front", "type": "box", "position": [2.0, 0, 0.05], "size": [0.2, 0.2, 0.2],
                         "material": {"color": "#ffffff"}})
    issues, _ = cs.analyze_views(s, cfg, step_px=16)
    assert any(i.path == "objects" and i.level == "error" for i in issues)


def test_dark_notable_surface_is_an_error(cfg):
    s = minimal_scene()
    s["objects"].append({"id": "dark-panel", "type": "box", "position": [0, 0.3, -2.0], "size": [0.6, 0.6, 0.05],
                         "material": {"color": "#5a5248"}})   # L* ~ 35 but rendered darker than the threshold 40
    s["constraints"] = {"min_lstar": 40}
    issues, _ = cs.analyze_views(s, cfg, step_px=16)
    assert any(i.path.endswith(":dark-panel") and i.level == "error" for i in issues)


def test_render_preview_shapes(cfg):
    s = cs.load_scene(cs.list_scenes(cfg)[0])
    cam = cs.render_preview(s, cfg, "camera", width=54)
    tv = cs.render_preview(s, cfg, "tv", width=64)
    assert cam.shape == (96, 54, 3) and cam.dtype == np.uint8
    assert tv.shape == (36, 64, 3)


def test_cli_exit_codes(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cs, "load_config", lambda path=None, overrides=None, use_local=True:
                        load_config(path, overrides, use_local=False))
    assert cs.main(["cartes-bright-library", "--step-px", "16"]) == 0
    out = capsys.readouterr().out
    assert "[OK  ] cartes-bright-library" in out and "ring light left" in out


def test_check_all_detects_bad_scene(tmp_path):
    bad = minimal_scene(id="neutral-bad")
    bad["objects"][0]["material"]["color"] = "#222222"
    (tmp_path / "neutral-bad").mkdir()
    (tmp_path / "neutral-bad" / "scene.json").write_text(json.dumps(bad), encoding="utf-8")
    cfg2 = load_config(use_local=False, overrides={"scenes": {"folder": str(tmp_path)}})
    (r,) = cs.check_all(cfg2, step_px=16)
    assert not r.ok
    assert "FAIL" in cs.format_report(r)
