"""Orchestrator: session state, calibration sequence, FastAPI server (ARCHITECTURE.md §5, §7)."""
from __future__ import annotations

from typing import Any

from .distribution import Distributor, Subscription
from .sequence import CalibrationSequence
from .session import Session
from .storage import Storage

__all__ = ["create_app", "Session", "CalibrationSequence", "Distributor", "Subscription", "Storage"]


def create_app(cfg: Any, mode: str = "real") -> Any:
    """FastAPI application (FastAPI imported lazily)."""
    from .app import create_app as _create
    return _create(cfg, mode)
