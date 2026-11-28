"""The gallery's UI strings and the scenes' names / descriptions have a complete French translation."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GALLERY = ROOT / "web" / "src" / "gallery"
CATALOG = ROOT / "locales" / "fr" / "gallery.json"
# t("...") calls with a literal key (not obj.t(...), not split(...), ...)
T_CALL = re.compile(r'(?<![\w.$])t\(\s*"((?:[^"\\]|\\.)*)"')
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _keys() -> set[str]:
    keys: set[str] = set()
    for f in sorted(GALLERY.glob("*.ts")):
        keys |= {json.loads(f'"{k}"') for k in T_CALL.findall(f.read_text(encoding="utf-8"))}
    return keys


def test_gallery_strings_are_translated():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    keys = _keys()
    assert len(keys) > 20
    missing = sorted(k for k in keys if k not in catalog)
    assert not missing, missing
    for k in keys:
        assert set(PLACEHOLDER.findall(k)) == set(PLACEHOLDER.findall(catalog[k])), k
        assert catalog[k].strip()


def test_catalog_has_no_stale_entries():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    # "Language" etc. belong to shared catalogs; every entry here must be used by the gallery
    assert not sorted(set(catalog) - _keys())


def test_t_calls_use_literal_keys():
    # a t(variable) call could not be checked against the catalog
    for f in GALLERY.glob("*.ts"):
        src = f.read_text(encoding="utf-8")
        assert not re.search(r'(?<![\w.$])t\(\s*[^"\s)]', src), f.name


def test_scene_translations():
    for path in sorted((ROOT / "scenes").glob("*/scene.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        fr = s["translations"]["fr"]
        assert fr["name"] and fr["description"], s["id"]
        assert fr["name"] != s["name"] or s["name"] == "Bodega", s["id"]


def test_no_machine_paths_in_module_files():
    files = [*(ROOT / "scenes").glob("*.md"), *(ROOT / "scenes").glob("*.py"), *(ROOT / "scenes").glob("*/scene.json"),
             *GALLERY.glob("*"), ROOT / "web" / "gallery.html", CATALOG]
    for f in files:
        text = f.read_text(encoding="utf-8")
        for forbidden in ("C:\\Users", "C:/Users", "D:\\AI", "ComfyUI-Desktop"):
            assert forbidden not in text, (f.name, forbidden)
