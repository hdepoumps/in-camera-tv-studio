"""Translation coverage check (Python and web).

Collects the English strings that reach the presenter and checks them against the merged French catalog
(locales/fr.json + locales/fr/*.json, the same merge as studio.i18n and web/src/shared/i18n.ts):

- Python (studio/, AST): first argument of `tr(...)`, `text` of `Instruction(...)`, `instruction=` / `message=`
  arguments, the first argument of exceptions whose `__init__(self, text, ...)` carries a translatable text
  (GeometryError, CalibrationError...), and module constants named TEXT_* / MSG_*. Names are resolved to module
  constants (strings, tuples, lists or dict values of strings); a few runtime providers add the texts built
  programmatically (session step titles, ring-light advice combinations).
- Web (web/src, regex): `t("...")`, `text: "..."`, `label: "..."`, `yes="..."` / `no="..."` and the values of
  `*_LABELS` objects (same forms as web/src/calculator/uiStrings.ts).

Reports keys missing from the catalog, catalog keys no code uses, placeholder mismatches and conflicting duplicate
entries between catalog files. Exit code 1 when something is missing or inconsistent (unused keys only warn unless
--strict).

    python tools/check_i18n.py [--strict] [--json]
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
import re
import string
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
LOCALES = ROOT / "locales"
PY_DIRS = [ROOT / "studio"]
WEB_DIR = ROOT / "web" / "src"

CONSTANT_PREFIXES = ("TEXT_", "MSG_")
TEXT_KEYWORDS = ("instruction", "message")              # keyword arguments carrying a presenter text
TEXT_VARIABLES = ("instruction", "text", "message")     # local variables holding one
IGNORED_CALLS = ("filterwarnings", "simplefilter")      # `message=` there is a regular expression
BUILTIN_ERRORS = {n for n in dir(builtins) if n.endswith(("Error", "Exception"))}

WEB_PATTERNS = [
    re.compile(r"\bt\(\s*\"((?:[^\"\\]|\\.)+)\""),
    re.compile(r"\bt\(\s*'((?:[^'\\]|\\.)+)'"),
    re.compile(r"\b(?:text|label):\s*\"((?:[^\"\\]|\\.)+)\""),
    re.compile(r"\b(?:yes|no)=\"([^\"]+)\""),
]
WEB_LABELS_BLOCK = re.compile(r"\b[A-Z_]*LABELS\b[^=]*=\s*\{([^}]*)\}")
WEB_LABEL_VALUE = re.compile(r":\s*\"((?:[^\"\\]|\\.)+)\"")


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

@dataclass
class Catalog:
    entries: dict[str, str] = field(default_factory=dict)
    sources: dict[str, list[str]] = field(default_factory=dict)
    conflicts: list[tuple[str, str, str]] = field(default_factory=list)   # (key, file, other file)


def load_catalog(locale: str = "fr") -> Catalog:
    cat = Catalog()
    files = [LOCALES / f"{locale}.json", *sorted((LOCALES / locale).glob("*.json"))]
    for path in files:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT).as_posix()
        for k, v in data.items():
            if k in cat.entries and cat.entries[k] != v:
                cat.conflicts.append((k, rel, cat.sources[k][0]))
            cat.entries.setdefault(k, v)
            cat.sources.setdefault(k, []).append(rel)
    return cat


def placeholders(text: str) -> set[str]:
    try:
        return {f for _, f, _, _ in string.Formatter().parse(text) if f}
    except ValueError:
        return set(re.findall(r"\{(\w+)\}", text))


# ---------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------

def _py_files() -> list[Path]:
    out: list[Path] = []
    for d in PY_DIRS:
        out += [p for p in d.rglob("*.py") if "__pycache__" not in p.parts]
    return sorted(out)


def _module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    consts: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    consts[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            consts[node.target.id] = node.value
    return consts


class _PyScanner:
    def __init__(self) -> None:
        self.trees: dict[Path, ast.Module] = {p: ast.parse(p.read_text(encoding="utf-8"), str(p)) for p in _py_files()}
        self.consts = {p: _module_constants(t) for p, t in self.trees.items()}
        self.global_consts: dict[str, list[ast.expr]] = {}
        for c in self.consts.values():
            for k, v in c.items():
                self.global_consts.setdefault(k, []).append(v)
        self.text_classes = self._text_exception_classes()
        self.keys: dict[str, set[str]] = {}

    def _text_exception_classes(self) -> set[str]:
        """Classes whose __init__ takes `text` first (exceptions carrying a translatable presenter message)."""
        names: set[str] = set()
        for tree in self.trees.values():
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        args = [a.arg for a in item.args.args]
                        if len(args) >= 2 and args[1] == "text":
                            names.add(node.name)
        # subclasses inherit the constructor
        changed = True
        while changed:
            changed = False
            for tree in self.trees.values():
                for node in ast.walk(tree):
                    if isinstance(node, ast.ClassDef) and node.name not in names:
                        bases = {b.id if isinstance(b, ast.Name) else getattr(b, "attr", None) for b in node.bases}
                        if bases & names and not any(isinstance(i, ast.FunctionDef) and i.name == "__init__"
                                                     for i in node.body):
                            names.add(node.name)
                            changed = True
        return names

    def strings(self, node: ast.AST | None, path: Path, depth: int = 0) -> list[str]:
        """English strings an expression can evaluate to (statically)."""
        if node is None or depth > 6:
            return []
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = self.strings(node.left, path, depth + 1), self.strings(node.right, path, depth + 1)
            return [a + b for a in left for b in right]
        if isinstance(node, ast.IfExp):
            return self.strings(node.body, path, depth + 1) + self.strings(node.orelse, path, depth + 1)
        if isinstance(node, ast.BoolOp):
            return [s for v in node.values for s in self.strings(v, path, depth + 1)]
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return [s for e in node.elts for s in self.strings(e, path, depth + 1)]
        if isinstance(node, ast.Dict):
            return [s for v in node.values for s in self.strings(v, path, depth + 1)]
        if isinstance(node, ast.Subscript):
            return self.strings(node.value, path, depth + 1)
        if isinstance(node, ast.Name):
            local = self.consts[path].get(node.id)
            if local is not None:
                return self.strings(local, path, depth + 1)
            return self._global(node.id, depth)
        if isinstance(node, ast.Attribute):
            return self._global(node.attr, depth)
        return []

    def _global(self, name: str, depth: int) -> list[str]:
        values = self.global_consts.get(name, [])
        if len(values) != 1:
            return []
        p = next(p for p, c in self.consts.items() if c.get(name) is values[0])
        return self.strings(values[0], p, depth + 1)

    def _add(self, texts: Iterable[str], where: str) -> None:
        for t in texts:
            if t.strip():
                self.keys.setdefault(t, set()).add(where)

    def scan(self) -> dict[str, set[str]]:
        for path, tree in self.trees.items():
            rel = path.relative_to(ROOT).as_posix()
            for name, value in self.consts[path].items():
                if name.startswith(CONSTANT_PREFIXES):
                    self._add(self.strings(value, path), f"{rel}:{name}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in TEXT_VARIABLES
                                                        for t in node.targets):
                    self._add(self.strings(node.value, path), f"{rel}:{node.lineno}")
                if not isinstance(node, ast.Call):
                    continue
                fname = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
                if fname in IGNORED_CALLS:
                    continue
                where = f"{rel}:{node.lineno}"
                # message constants passed to a helper (e.g. _iso_instruction(..., CLIPPED_ISO, ...)); built-in
                # exceptions carry developer messages
                is_builtin_error = fname in BUILTIN_ERRORS
                for arg in [] if is_builtin_error else [*node.args, *(kw.value for kw in node.keywords)]:
                    if isinstance(arg, ast.Name) and arg.id.isupper() and arg.id in self.consts[path]:
                        self._add([t for t in self.strings(arg, path) if _sentence(t)], where)
                if fname in ("tr", "nested") and node.args:
                    self._add(self.strings(node.args[0], path), where)
                if fname == "Instruction":
                    for kw in node.keywords:
                        if kw.arg == "text":
                            self._add(self.strings(kw.value, path), where)
                    if node.args:
                        self._add(self.strings(node.args[0], path), where)
                if fname in self.text_classes and node.args:
                    self._add(self.strings(node.args[0], path), where)
                for kw in node.keywords:
                    if kw.arg in TEXT_KEYWORDS:
                        self._add(self.strings(kw.value, path), where)
        return self.keys


def runtime_python_keys() -> dict[str, set[str]]:
    """Texts built programmatically (not visible to the static scan)."""
    out: dict[str, set[str]] = {}
    sys.path.insert(0, str(ROOT))
    from studio.orchestrator import session
    for _key, title in session.STEPS:
        out.setdefault(title, set()).add("studio/orchestrator/session.py:STEPS")
    from studio.lighting import advice
    for t in advice.advice_templates():
        out.setdefault(t, set()).add("studio/lighting/advice.py:advice_templates()")
    return out


def python_keys() -> dict[str, set[str]]:
    keys = _PyScanner().scan()
    for k, w in runtime_python_keys().items():
        keys.setdefault(k, set()).update(w)
    return keys


# ---------------------------------------------------------------------------
# Web
# ---------------------------------------------------------------------------

def _web_files() -> list[Path]:
    files = [p for p in WEB_DIR.rglob("*") if p.suffix in (".ts", ".tsx")]
    return sorted(p for p in files if not p.name.endswith((".test.ts", ".test.tsx")) and p.name != "uiStrings.ts")


def _unescape(s: str) -> str:
    try:
        return json.loads(f'"{s}"')
    except ValueError:
        return s


def web_keys() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for path in _web_files():
        src = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT).as_posix()
        found: list[str] = []
        for rx in WEB_PATTERNS:
            found += [_unescape(m.group(1)) for m in rx.finditer(src)]
        for block in WEB_LABELS_BLOCK.finditer(src):
            found += [_unescape(m.group(1)) for m in WEB_LABEL_VALUE.finditer(block.group(1))]
        for t in found:
            if t.strip():
                out.setdefault(t, set()).add(rel)
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _sentence(text: str) -> bool:
    """Looks like a presenter sentence: starts with a capital letter and has several words."""
    return bool(re.match(r"[A-Z]", text)) and " " in text.strip()


def _translatable(text: str) -> bool:
    """A key worth translating: contains a letter and is not a bare identifier (e.g. 'delta_e_mean')."""
    if not re.search(r"[A-Za-z]", text):
        return False
    return not re.fullmatch(r"[a-z0-9_.\-/]+", text)


def check(locale: str = "fr") -> dict[str, Any]:
    cat = load_catalog(locale)
    py_all, web_all = python_keys(), web_keys()
    py = {k: v for k, v in py_all.items() if _translatable(k)}
    web = {k: v for k, v in web_all.items() if _translatable(k)}
    used = set(py_all) | set(web_all)
    missing_py = sorted(k for k in py if k not in cat.entries)
    missing_web = sorted(k for k in web if k not in cat.entries)
    # bare identifiers ("running", "ok", "yes") are runtime values translated with t(value) / tr(value)
    unused = sorted(k for k in cat.entries if k not in used and _translatable(k))
    bad_placeholders = sorted(k for k, v in cat.entries.items() if placeholders(k) != placeholders(v))
    empty = sorted(k for k, v in cat.entries.items() if not str(v).strip())
    return {
        "locale": locale, "catalog_size": len(cat.entries), "python_keys": len(py), "web_keys": len(web),
        "missing_python": [{"text": k, "where": sorted(py[k])} for k in missing_py],
        "missing_web": [{"text": k, "where": sorted(web[k])} for k in missing_web],
        "unused": [{"text": k, "files": cat.sources[k]} for k in unused],
        "placeholder_mismatch": bad_placeholders, "empty": empty,
        "conflicts": [{"text": k, "file": f, "other": o} for k, f, o in cat.conflicts],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--locale", default="fr")
    ap.add_argument("--strict", action="store_true", help="unused catalog keys are errors too")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    r = check(args.locale)
    if args.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        print(f"catalog {r['locale']}: {r['catalog_size']} entries; python keys {r['python_keys']}, "
              f"web keys {r['web_keys']}")
        for title, items in (("missing (python)", r["missing_python"]), ("missing (web)", r["missing_web"])):
            for it in items:
                print(f"  {title}: {it['text']!r}  [{', '.join(it['where'][:3])}]")
        for it in r["unused"]:
            print(f"  unused: {it['text']!r}  [{', '.join(it['files'])}]")
        for k in r["placeholder_mismatch"]:
            print(f"  placeholder mismatch: {k!r}")
        for k in r["empty"]:
            print(f"  empty translation: {k!r}")
        for it in r["conflicts"]:
            print(f"  conflicting duplicate: {it['text']!r} in {it['file']} and {it['other']}")
    errors = (r["missing_python"] or r["missing_web"] or r["placeholder_mismatch"] or r["empty"] or r["conflicts"]
              or (args.strict and r["unused"]))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
