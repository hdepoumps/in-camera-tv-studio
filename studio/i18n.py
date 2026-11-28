"""Minimal gettext-style translation for presenter-facing messages.

Code always writes messages in ENGLISH and passes them through `tr()`; the English text is the key.
Translations live in locales/<locale>.json and locales/<locale>/*.json (one fragment per module, merged),
as {"English text with {placeholders}": "Translated text"}.
Missing entries fall back to English. The locale comes from cfg.ui.locale.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

LOCALES_DIR = Path(__file__).resolve().parent.parent / "locales"


@lru_cache(maxsize=8)
def _catalog(locale: str) -> dict[str, str]:
    if locale == "en":
        return {}
    merged: dict[str, str] = {}
    files = [LOCALES_DIR / f"{locale}.json", *sorted((LOCALES_DIR / locale).glob("*.json"))]
    for path in files:
        if path.exists():
            merged.update(json.loads(path.read_text(encoding="utf-8")))
    return merged


def nested(text: str, **params: Any) -> dict[str, Any]:
    """A translatable text used as a parameter of another one: `tr` translates it into the same locale."""
    return {"text": text, "params": params}


def _is_nested(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("text"), str) and set(value) <= {"text", "params"}


def tr(text: str, locale: str = "en", **params: Any) -> str:
    """Translate `text` into `locale` and interpolate `params` ({name} placeholders).

    A parameter built with `nested(text, **params)` is translated into the same locale before interpolation."""
    if params:
        params = {k: tr(v["text"], locale, **(v.get("params") or {})) if _is_nested(v) else v
                  for k, v in params.items()}
    translated = _catalog(locale).get(text, text)
    try:
        return translated.format(**params) if params else translated
    except (KeyError, IndexError, ValueError):
        return text.format(**params) if params else text
