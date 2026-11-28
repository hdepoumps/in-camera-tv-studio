"""Camera-stream analyses: flicker, moire, blacks and reflections, drift, exposure.

Each submodule exposes its function (`flicker.analyze`, `moire.analyze`, `blacks.analyze`, `drift.DriftMonitor`,
`exposure.exposure_advice`): import from the submodule. Presenter-facing texts are English module constants,
translated at display time by `studio.i18n.tr` (French catalog: locales/fr/analysis.json).
"""
from studio.analysis import blacks, drift, exposure, flicker, moire  # noqa: F401

__all__ = ["blacks", "drift", "exposure", "flicker", "moire"]
