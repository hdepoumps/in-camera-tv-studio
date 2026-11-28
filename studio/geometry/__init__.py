"""Geometry: TV frame, camera model, TV pose, seam, optics, setup calculator, 360 probe, body analysis.

Submodules: `frames`, `camera`, `pose`, `seam`, `optics`, `calculator`, `probe`, `body`
(see ARCHITECTURE.md §1 and §5). Import functions from their submodule.
"""
from __future__ import annotations

from typing import Any


class GeometryError(RuntimeError):
    """A geometry step failed. `text` is an English, presenter-facing template translated by `studio.i18n.tr`.

    `str(error)` is the English text with `params` interpolated.
    """

    def __init__(self, text: str, **params: Any) -> None:
        self.text = text
        self.params = params
        super().__init__(text.format(**params) if params else text)

    def translated(self, locale: str = "en") -> str:
        from studio.i18n import tr
        return tr(self.text, locale, **self.params)
