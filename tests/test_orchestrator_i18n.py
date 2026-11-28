"""Every presenter-facing text of the orchestrator has a French translation with the same placeholders."""
from __future__ import annotations

import json
import string
from pathlib import Path

import pytest

import studio.__main__ as cli
from studio.orchestrator import app, pilot, sequence, session

CATALOG = Path(__file__).resolve().parent.parent / "locales" / "fr" / "orchestrator.json"


def _texts() -> list[str]:
    out = []
    for mod in (session, sequence, pilot, app, cli):
        out += [v for k, v in vars(mod).items() if k.startswith("TEXT_") and isinstance(v, str)]
    out += [title for _key, title in session.STEPS]
    return out


def _fields(text: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f}


def test_catalog_complete_and_consistent():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    texts = _texts()
    assert len(texts) > 50
    missing = [t for t in texts if t not in catalog]
    assert not missing, missing
    for en, fr in catalog.items():
        assert _fields(en) == _fields(fr), en
        assert fr.strip(), en


@pytest.mark.parametrize("text", _texts())
def test_texts_format_with_their_placeholders(text):
    params = {f: "x" for f in _fields(text)}
    text.format(**params)
