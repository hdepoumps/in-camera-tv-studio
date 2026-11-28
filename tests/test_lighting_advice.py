"""Ring light placement advice and its French catalog."""
from __future__ import annotations

import json
import string
from pathlib import Path

import pytest

from studio.config import load_config
from studio.contracts import LightingAnalysis
from studio.i18n import tr
from studio.lighting.advice import (SCREEN_REMINDER, advice_templates, ring_light_advice, ring_light_instructions,
                                    ring_light_placement)

CATALOG = Path(__file__).resolve().parent.parent / "locales" / "fr" / "lighting.json"


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def room(cct):
    return LightingAnalysis(cct_k=cct, duv=0.0, dominant_direction_tv=[0, 1, 0], azimuth_deg=0, elevation_deg=90,
                            directional_fraction=0.2, ambient_rgb_lin=[0.1, 0.1, 0.1])


def render(instr, locale="en"):
    return tr(instr.text, locale, **instr.params)


def test_left(cfg):
    i = ring_light_advice(None, {"direction": [-0.5, 0.3, 0.8], "color_temperature_k": 5600}, cfg)
    text = render(i)
    assert "on the left of the frame" in text and "as seen from the camera" in text
    assert "about 30° off axis" in text          # atan2(0.5, 0.8) = 32° -> rounded to 5°
    assert "slightly above your head" in text
    assert "never at the screen" in text
    assert i.level == "action" and i.step == "lighting" and i.params["angle"] == 30


def test_right(cfg):
    i = ring_light_advice(None, {"direction": [0.7, 0.05, 0.7], "color_temperature_k": 5600}, cfg)
    text = render(i)
    assert "on the right of the frame" in text and "45°" in text and "at the height of your face" in text
    p = ring_light_placement([0.7, 0.05, 0.7], cfg)
    assert p["side"] == "right" and p["angle_deg"] == 45 and not p["backlit"]


def test_axis_and_backlight(cfg):
    assert ring_light_placement([0.0, 0.5, 1.0], cfg)["side"] == "axis"
    assert "in line with the camera" in render(ring_light_advice(None, {"direction": [0.0, 0.5, 1.0]}, cfg))
    p = ring_light_placement([-0.3, 0.6, -0.7], cfg)
    assert p["side"] == "left" and p["backlit"] and p["angle_deg"] == 90 and p["height"] == "well_above"
    text = render(ring_light_advice(None, {"direction": [-0.3, 0.6, -0.7]}, cfg))
    assert "behind you" in text and "on the left of the frame" in text and "90°" in text


def test_white_balance(cfg):
    backdrop = {"direction": [-0.5, 0.3, 0.8], "color_temperature_k": 5600}
    warm_room = render(ring_light_advice(room(4500), backdrop, cfg))
    assert "white balance" in warm_room and "warmer" in warm_room and "1100 K apart" in warm_room
    assert "cooler" in render(ring_light_advice(room(6500), backdrop, cfg))
    assert "white balance" not in render(ring_light_advice(room(5450), backdrop, cfg))
    parts = ring_light_instructions(room(4500), backdrop, cfg)
    assert [p.text == SCREEN_REMINDER for p in parts] == [False, False, True]


def test_threshold_comes_from_settings(cfg):
    class WithLighting:   # stands for a Config with a future `lighting:` section
        lighting = {"max_temperature_difference_k": 50.0}

    backdrop = {"direction": [-0.5, 0.3, 0.8], "color_temperature_k": 5600}
    assert "white balance" in render(ring_light_advice(room(5450), backdrop, WithLighting()))


def test_no_direction(cfg):
    text = render(ring_light_advice(None, {}, cfg))
    assert "to one side" in text and "45°" in text and "never at the screen" in text
    assert "to one side" in render(ring_light_advice(room(5000), None, cfg))


def test_french_translation(cfg):
    i = ring_light_advice(room(4500), {"direction": [-0.5, 0.3, 0.8], "color_temperature_k": 5600}, cfg)
    fr = render(i, "fr")
    assert "à gauche de l'image" in fr and "30°" in fr and "balance des blancs" in fr and "jamais vers l'écran" in fr
    assert "{" not in fr


def test_catalog_complete_with_same_placeholders():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))

    def fields(s):
        return {f for _, f, _, _ in string.Formatter().parse(s) if f}

    for en in advice_templates():
        assert en in catalog, en
        assert fields(catalog[en]) == fields(en), en
