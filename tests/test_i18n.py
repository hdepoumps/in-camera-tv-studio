"""Translation coverage: every presenter-facing English string (Python and web) has a French entry (tools/check_i18n.py)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from studio.config import load_config
from studio.contracts import Instruction
from studio.i18n import tr
from studio.orchestrator.session import Session

ROOT = Path(__file__).resolve().parent.parent


def _checker():
    spec = importlib.util.spec_from_file_location("check_i18n", ROOT / "tools" / "check_i18n.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_i18n"] = mod      # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def report():
    return _checker().check("fr")


def test_scanner_finds_known_strings():
    ck = _checker()
    py, web = ck.python_keys(), ck.web_keys()
    from studio.analysis import blacks, exposure
    from studio.orchestrator import sequence
    assert sequence.TEXT_REMOVE_PROBE in py                    # TEXT_* constant
    assert blacks.BLACKS_LIFTED in py                          # local `instruction = ...` resolved to a constant
    assert exposure.CLIPPED_ISO in py                          # constant passed to a helper
    assert "Placement OK: {cm} cm from the screen, panel blur {blur} TV pixels." in py   # Instruction(text=...)
    assert "Criteria" in web                                   # t("...")
    assert "Mean colour difference" in web                     # *_LABELS object value


def test_no_missing_translation(report):
    assert not report["missing_python"], report["missing_python"]
    assert not report["missing_web"], report["missing_web"]


def test_catalog_consistent(report):
    assert not report["placeholder_mismatch"], report["placeholder_mismatch"]
    assert not report["empty"], report["empty"]
    assert not report["conflicts"], report["conflicts"]


def test_no_unused_entry(report):
    assert not report["unused"], report["unused"]


def test_set_locale_switches_server_instructions():
    cfg = load_config(use_local=False, overrides={"ui": {"locale": "en"}})
    session = Session(cfg, "simulation")
    sent: list[dict] = []
    session.subscribe(sent.append)
    text = "Move the chair back by {cm} cm: too close to the screen for moire"
    session.instruct(Instruction(text=text, level="action", params={"cm": 8}))
    assert sent[-1]["type"] == "instruction" and sent[-1]["text"] == text.format(cm=8)
    session.set_locale("fr")
    fr = [m for m in sent if m["type"] == "instruction"][-1]["text"]
    assert fr == tr(text, "fr", cm=8) and fr != text.format(cm=8)
    state = [m for m in sent if m["type"] == "state"][-1]
    assert state.get("locale", state.get("state", {}).get("locale")) == "fr"
