"""Physically lit top edge of the panel, measured on the filmed flat, against the computed seam.

The seam is HDMI row v = −0.5 projected through the pose. If the TV zooms the picture (overscan) or maps the HDMI
pixels onto the panel with an offset, the markers still give a consistent pose (a uniform zoom is absorbed as a
scale change), but row −0.5 is no longer the lit edge: a strip of bezel or of the panel's edge falloff would stay
visible between the extension and the filmed TV.

Measurement: D = light(flat) − light(black), mean of the channels, in linear light (room light, wall and bezel
cancel out: only the panel's own emission remains). In every seam column, searching `SEARCH_PX` around the
predicted seam, the lit edge is where D crosses half of the panel level below it (50 % of a blurred step), with
sub-pixel interpolation. The result is the median offset (measured − computed, camera pixels, + = lower).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from studio.contracts import Seam

# Algorithm parameters (not hardware values).
SEARCH_PX = 30          # rows searched above and below the computed seam
PLATEAU_FROM_PX = 6     # the panel level is the median of D from the crossing + this many rows ...
PLATEAU_ROWS = 10       # ... over this many rows
MIN_LEVEL = 0.03        # minimum panel emission (linear) of a usable column
MIN_COLUMNS = 20


@dataclass
class EdgeMeasurement:
    offset_px: float        # median (measured lit edge − computed seam), camera pixels, + = measured edge lower
    spread_px: float        # median absolute deviation over the columns
    columns: int


def lit_edge_offset(flat_image: np.ndarray, black_image: np.ndarray, seam: Seam,
                    to_light: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                    search_px: int = SEARCH_PX) -> Optional[EdgeMeasurement]:
    """Offset between the lit top edge of the panel and the computed seam, or None when it cannot be measured."""
    from studio.image_io import srgb_to_linear, to_float

    conv = to_light or srgb_to_linear
    d = np.asarray(conv(to_float(np.asarray(flat_image))), np.float64) - \
        np.asarray(conv(to_float(np.asarray(black_image))), np.float64)
    if d.ndim == 3:
        d = d.mean(axis=2)
    h, w = d.shape
    offsets = []
    for x, y_seam in np.asarray(seam.points_px, np.float64):
        col = int(round(x))
        r0 = int(np.floor(y_seam)) - search_px
        r1 = int(np.ceil(y_seam)) + search_px + PLATEAU_FROM_PX + PLATEAU_ROWS
        if col < 0 or col >= w or r0 < 0 or r1 >= h:
            continue
        prof = d[r0:r1 + 1, col]
        level = float(np.median(prof[-PLATEAU_ROWS:]))
        if level < MIN_LEVEL:
            continue
        half = 0.5 * level
        above = prof < half
        # last row above half before the panel (top-down search): the crossing nearest to the plateau
        idx = np.nonzero(above[:-(PLATEAU_FROM_PX + PLATEAU_ROWS)])[0]
        if len(idx) == 0:
            continue
        k = int(idx[-1])
        if k + 1 >= len(prof) or prof[k + 1] < half:
            continue
        frac = (half - prof[k]) / max(prof[k + 1] - prof[k], 1e-9)
        # the crossing is at a pixel CENTRE coordinate: row r0 + k + frac. The seam (row −0.5 edge of the active
        # area) is the edge itself, so they compare directly.
        offsets.append(r0 + k + frac - y_seam)
    if len(offsets) < MIN_COLUMNS:
        return None
    o = np.asarray(offsets)
    med = float(np.median(o))
    return EdgeMeasurement(offset_px=med, spread_px=float(np.median(np.abs(o - med))), columns=len(o))
