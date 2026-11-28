"""Loads config/studio.yaml (+ optional config/local.yaml override)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from studio.contracts import Config

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "config" / "studio.yaml"
LOCAL_PATH = ROOT / "config" / "local.yaml"


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict[str, Any]] = None,
                use_local: bool = True) -> Config:
    """Load the configuration. `overrides` (nested dict) is applied last (tests, CLI).

    config/local.yaml is merged only for the default path and when `use_local` is true
    (tests pass use_local=False so a developer's local settings never change results).
    """
    path = Path(path) if path else DEFAULT_PATH
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if use_local and path == DEFAULT_PATH and LOCAL_PATH.exists():
        data = _merge(data, yaml.safe_load(LOCAL_PATH.read_text(encoding="utf-8")) or {})
    if overrides:
        data = _merge(data, overrides)
    data.setdefault("root", str(ROOT))
    return Config.model_validate(data)


def project_path(cfg: Config, relative: str | Path) -> Path:
    p = Path(relative)
    return p if p.is_absolute() else Path(cfg.root) / p
