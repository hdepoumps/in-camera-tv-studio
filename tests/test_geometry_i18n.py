"""The French catalog of studio.geometry covers every presenter-facing English template, placeholders unchanged."""
import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CATALOG = json.loads((ROOT / "locales" / "fr" / "geometry.json").read_text(encoding="utf-8"))
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _templates() -> set[str]:
    """English templates in studio/geometry: `text=` keywords and first arguments of *Error(...) calls."""
    out: set[str] = set()
    for path in (ROOT / "studio" / "geometry").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg == "text" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    out.add(kw.value.value)
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name.endswith("Error") and name != "ValueError" and node.args \
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                out.add(node.args[0].value)
    return out


def test_every_template_translated():
    templates = _templates()
    assert len(templates) >= 15
    missing = sorted(t for t in templates if t not in CATALOG)
    assert not missing, missing


@pytest.mark.parametrize("english", sorted(CATALOG))
def test_placeholders_identical(english):
    french = CATALOG[english]
    assert french and french != english
    assert sorted(PLACEHOLDER.findall(french)) == sorted(PLACEHOLDER.findall(english))
