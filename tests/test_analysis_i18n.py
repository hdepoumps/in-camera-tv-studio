"""Every presenter-facing string of studio.analysis has a French translation with the same placeholders."""
import json
import string
from pathlib import Path

import pytest

from studio.analysis import blacks, exposure, moire
from studio.i18n import tr

CATALOG = Path(__file__).resolve().parent.parent / "locales" / "fr" / "analysis.json"

MESSAGES = [
    moire.MOIRE_VISIBLE, moire.MOIRE_UNREADABLE,
    blacks.BLACKS_LIFTED, blacks.REFLECTION_VISIBLE, blacks.TV_NOT_FOUND,
    exposure.CLIPPED_ISO, exposure.CLIPPED_EV, exposure.OVER_ISO, exposure.OVER_EV, exposure.UNDER_ISO,
    exposure.UNDER_EV, exposure.FACE_CLIPPED, exposure.FACE_OVER, exposure.FACE_UNDER, exposure.FACE_UNDER_FAR,
    exposure.EXPOSURE_OK,
]


def _placeholders(text):
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


@pytest.fixture(scope="module")
def catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


@pytest.mark.parametrize("text", MESSAGES)
def test_translated_with_same_placeholders(catalog, text):
    assert text in catalog
    assert catalog[text] != text
    assert _placeholders(catalog[text]) == _placeholders(text)


def test_catalog_has_no_stale_entries(catalog):
    assert set(catalog) == set(MESSAGES)


def test_tr_formats_french():
    out = tr(exposure.CLIPPED_ISO, "fr", pct=3.2, iso=200)
    assert "200" in out and "3.2" in out and "ISO" in out and out != exposure.CLIPPED_ISO.format(pct=3.2, iso=200)
