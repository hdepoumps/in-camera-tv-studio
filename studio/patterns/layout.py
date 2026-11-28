"""Single source of truth for the markers drawn on the TV (geometry grid, identification codes, ChArUco board).

Shared by the pattern generator, the pose estimator AND the simulator.
Coordinates in TV pixels, OpenCV convention (integer = pixel centre); corners in ArUco order (TL, TR, BR, BL);
corners = outer edge of the marker's black border (what detectMarkers returns). A marker with corners
(x0 - 0.5, y0 - 0.5) is drawn into the slice image[y0:y0+side, x0:x0+side].
Each marker is surrounded by a white quiet zone of `quiet_zone_px` pixels (drawn by the generator).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from studio.contracts import Config, TVMarker


def dictionary(name: str) -> cv2.aruco.Dictionary:
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"Unknown ArUco dictionary: {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def slice_start(center: float, side: int) -> int:
    """Index of the first pixel column/row of a `side`-pixel square centred on `center`."""
    return int(round(center - side / 2))


def _square(center_x: float, center_y: float, side: int) -> list[list[float]]:
    """Corners (outer edges, OpenCV convention) of the square drawn in slice [x0:x0+side, y0:y0+side]."""
    x0 = slice_start(center_x, side) - 0.5
    y0 = slice_start(center_y, side) - 0.5
    return [[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]]


def _grid_centers(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    W, H = cfg.hardware.tv.resolution_px
    g = cfg.patterns.geometry_markers
    half = g.size_px / 2
    xs = np.linspace(g.margin_px + half, W - g.margin_px - half, g.columns)
    ys = np.linspace(g.margin_px + half, H - g.margin_px - half, g.rows)
    return xs, ys


def quiet_zone_px(size_px: float) -> int:
    """Width of the white margin around a marker (about one and a half modules)."""
    return int(round(size_px / 5))


def geometry_markers(cfg: Config) -> list[TVMarker]:
    """columns x rows grid, ids 0.. in reading order (row by row, top to bottom)."""
    g = cfg.patterns.geometry_markers
    xs, ys = _grid_centers(cfg)
    out: list[TVMarker] = []
    i = 0
    for y in ys:
        for x in xs:
            out.append(TVMarker(id=i, dictionary=g.dictionary, corners_px=_square(x, y, g.size_px)))
            i += 1
    return out


def probe_half_width_tv_px(cfg: Config) -> float:
    """Expected half width (TV pixels) of the area hidden by the probe, seen from the assumed camera position.

    The probe stands where the presenter's head will be (presenter_to_screen_m in front of the panel); its exclusion
    radius is magnified by D / d when projected from the camera onto the panel.
    """
    s = cfg.setup_assumptions
    D = s.camera_to_presenter_m + s.presenter_to_screen_m
    pitch_x = cfg.hardware.tv.active_area_m[0] / cfg.hardware.tv.resolution_px[0]
    return cfg.hardware.probe.exclusion_radius_m * D / s.camera_to_presenter_m / pitch_x


def code_slots(cfg: Config) -> list[TVMarker]:
    """Two slots for the identification code, in the top row of the geometry grid, either side of the probe.

    The bottom of the TV is hidden by the table and the centre by the probe; the camera (narrow portrait field)
    only sees the middle of the panel. The codes therefore sit in the two gaps between grid columns that are nearest
    to the centre while staying clear of the probe area (`probe_half_width_tv_px`), so that they fall inside the
    camera field at the assumed setup. `id` is -1: the actual id is the id of the displayed pattern.
    """
    c = cfg.patterns.codes
    W = cfg.hardware.tv.resolution_px[0]
    xs, ys = _grid_centers(cfg)
    y = ys[0]
    mids = (xs[:-1] + xs[1:]) / 2
    centre = (W - 1) / 2
    clearance = probe_half_width_tv_px(cfg) + c.size_px / 2 + quiet_zone_px(c.size_px)
    left = [m for m in mids if m <= centre - clearance]
    right = [m for m in mids if m >= centre + clearance]
    if not left or not right:          # degenerate grid: fall back to the outermost gaps
        left, right = [mids[0]], [mids[-1]]
    xs_code = (max(left), min(right))
    return [TVMarker(id=-1, dictionary=c.dictionary, corners_px=_square(x, y, c.size_px)) for x in xs_code]


@dataclass
class CharucoBoardTV:
    board: cv2.aruco.CharucoBoard
    origin_px: tuple[int, int]   # top-left corner of the board on the TV (slice start)
    square_px: int
    size_px: tuple[int, int]     # width, height of the board in TV pixels
    square_m: float              # side of one square in metres on the panel


def charuco_board(cfg: Config, margin_px: int = 60) -> CharucoBoardTV:
    W, H = cfg.hardware.tv.resolution_px
    ch = cfg.patterns.charuco
    square = int(min((W - 2 * margin_px) / ch.squares_x, (H - 2 * margin_px) / ch.squares_y))
    pitch_x, _ = cfg.hardware.tv.pixel_pitch_m
    square_m = square * pitch_x
    board = cv2.aruco.CharucoBoard((ch.squares_x, ch.squares_y), square_m, square_m * ch.marker_ratio,
                                   dictionary(ch.dictionary))
    width, height = square * ch.squares_x, square * ch.squares_y
    return CharucoBoardTV(board=board, origin_px=((W - width) // 2, (H - height) // 2), square_px=square,
                          size_px=(width, height), square_m=square_m)


def reserved_rects(cfg: Config) -> list[tuple[int, int, int, int]]:
    """Rectangles (x0, y0, x1, y1) as numpy slices [y0:y1, x0:x1] that no other motif may cover: codes + quiet zone."""
    out = []
    for m in code_slots(cfg):
        p = np.asarray(m.corners_px)
        z = quiet_zone_px(cfg.patterns.codes.size_px)
        x0, y0 = int(p[:, 0].min() + 0.5), int(p[:, 1].min() + 0.5)
        x1, y1 = int(p[:, 0].max() + 0.5), int(p[:, 1].max() + 0.5)
        out.append((x0 - z, y0 - z, x1 + z, y1 + z))
    return out
