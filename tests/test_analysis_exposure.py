"""Tests for studio.analysis.exposure: clipping, face under/over exposure, ISO steps."""
import numpy as np
import pytest

from studio.analysis import exposure as ex
from studio.analysis.exposure import ISO_STEPS, exposure_advice, iso_step
from studio.config import load_config
from studio.i18n import tr

W, H = 1080, 1920
FACE = (420, 700, 240, 300)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _image(background=0.5, face=0.58, white_fraction=0.0):
    img = np.full((H, W, 3), background, np.float32)
    x, y, w, h = FACE
    img[y:y + h, x:x + w] = face
    if white_fraction:
        img[:int(white_fraction * H), :] = 1.0
    return (img * 255 + 0.5).astype(np.uint8)


def test_correct_exposure(cfg):
    out = exposure_advice(_image(), FACE, cfg)
    assert len(out) == 1 and out[0].level == "info" and out[0].text == ex.EXPOSURE_OK


def test_clipping_lowers_iso(cfg):
    out = exposure_advice(_image(white_fraction=0.1), FACE, cfg, current_iso=400)
    first = out[0]
    assert first.text == ex.CLIPPED_ISO and first.level == "alert"
    iso = first.params["iso"]
    assert isinstance(iso, int) and iso in ISO_STEPS and iso < 400
    assert isinstance(first.params["pct"], float) and first.params["pct"] > 5
    assert f"lower the ISO to {iso}" in tr(first.text, "en", **first.params)


def test_dark_image_raises_iso_without_known_iso(cfg):
    out = exposure_advice(_image(background=0.12, face=0.5), FACE, cfg)
    i = next(x for x in out if x.text == ex.UNDER_EV)
    assert i.params["ev"] > 0


def test_overexposed_face_dims_ring_light(cfg):
    out = exposure_advice(_image(face=0.85), FACE, cfg, current_iso=200)
    assert [x.text for x in out] == [ex.FACE_OVER]   # the background is fine: the ISO is left alone
    assert 0 < out[0].params["pct"] < 100


def test_underexposed_face(cfg):
    out = exposure_advice(_image(face=0.3), FACE, cfg)
    assert any(x.text in (ex.FACE_UNDER, ex.FACE_UNDER_FAR) and x.params["pct"] > 0 for x in out)


def test_without_roi(cfg):
    assert exposure_advice(_image(), None, cfg)[0].level == "info"


def test_iso_step():
    assert iso_step(210) == 200
    assert iso_step(290) == 320
    assert iso_step(100) == 100


def test_params_are_json_friendly(cfg):
    import json

    for img in (_image(white_fraction=0.1), _image(face=0.3), _image(background=0.9)):
        for inst in exposure_advice(img, FACE, cfg, current_iso=800):
            json.dumps(inst.model_dump())
