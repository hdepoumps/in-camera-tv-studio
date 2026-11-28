"""Pattern generators (ARCHITECTURE.md §4).

Every pattern is an RGB uint8 image at the TV resolution (`hardware.tv.resolution_px`) on the
`patterns.neutral_background` grey (never black, except the "black" pattern). The identification code is drawn
last (`codes.add_code`), so no other motif covers the reserved rectangles.
Pixel convention (OpenCV): the slice [a:b] covers [a - 0.5, b - 0.5]; its centre is a + (b - a - 1) / 2.

Imports only the configuration, the contracts, `studio.image_io` and `studio.patterns.layout` / `codes`
(the simulator imports this package).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Optional, Sequence, Union

import cv2
import numpy as np

from studio.contracts import Config, Pattern, TVMarker
from studio.image_io import linear_to_srgb, to_uint8
from studio.patterns import layout
from studio.patterns.codes import add_code, draw_marker, marker_slice

log = logging.getLogger(__name__)

# Levels fixed by the project brief (encoded sRGB). They have no key in config/studio.yaml (see contract gaps).
FLASH_LEVEL = 0.90
# Gap between patches and margin to the screen edges, as a fraction of `color.patch_size_px`.
PATCH_GAP_FRACTION = 0.25
# Seed of the deterministic shuffle that decorrelates patch colour and position.
PATCH_SHUFFLE_SEED = 0

Polygons = Optional[Union[Sequence[Sequence[float]], Sequence[Sequence[Sequence[float]]], np.ndarray]]


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

def tv_size(cfg: Config) -> tuple[int, int]:
    """(width, height) of the TV output in pixels."""
    W, H = cfg.hardware.tv.resolution_px
    return int(W), int(H)


def capture_duration_s(cfg: Config) -> float:
    """Nominal display time of a pattern: settle time + `frames_per_pattern` camera frames."""
    return float(cfg.patterns.settle_time_s + cfg.patterns.frames_per_pattern / cfg.hardware.camera.fps)


def quantized_rgb(value: float | Sequence[float]) -> list[float]:
    """RGB 0..1 actually sent to the TV (8-bit quantised)."""
    v = np.broadcast_to(np.asarray(value, dtype=np.float64), (3,))
    if np.any(v < 0) or np.any(v > 1):
        raise ValueError(f"Colour outside [0, 1]: {value}")
    return [float(x) / 255.0 for x in to_uint8(v)]


def solid_image(cfg: Config, rgb: float | Sequence[float] | None = None) -> np.ndarray:
    """TV image filled with one colour (default `patterns.neutral_background`)."""
    W, H = tv_size(cfg)
    colour = to_uint8(np.broadcast_to(np.asarray(cfg.patterns.neutral_background if rgb is None else rgb,
                                                 dtype=np.float32), (3,)))
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[...] = colour
    return img


def hidden_bottom_row(cfg: Config) -> int:
    """First pixel row of the bottom part hidden by the table (rows >= this value are hidden)."""
    _, H = tv_size(cfg)
    return int(np.floor(H * (1.0 - cfg.patterns.hidden_bottom_fraction)))


def patch_geometry(cfg: Config) -> tuple[int, int, int]:
    """(side, gap, margin) of the patches in TV pixels."""
    side = int(cfg.color.patch_size_px)
    gap = max(1, int(round(side * PATCH_GAP_FRACTION)))
    return side, gap, gap


def normalize_polygons(exclusion_tv_px: Polygons) -> list[np.ndarray]:
    """Accept None, one polygon (N x 2) or a list of polygons; return a list of N x 2 arrays."""
    if exclusion_tv_px is None:
        return []
    try:
        arr = np.asarray(exclusion_tv_px, dtype=np.float64)
    except ValueError:   # list of polygons with different vertex counts
        return [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in exclusion_tv_px]
    if arr.size == 0:
        return []
    if arr.ndim == 2:
        return [arr.reshape(-1, 2)]
    if arr.ndim == 3:
        return [p.reshape(-1, 2) for p in arr]
    raise ValueError("Malformed exclusion polygon: expected N x 2 or a list of N x 2")


def forbidden_mask(cfg: Config, exclusion_tv_px: Polygons = None, visible_tv_px: Polygons = None) -> np.ndarray:
    """Boolean H x W mask of the pixels no patch may cover: reserved code rectangles, polygons, hidden bottom.

    `visible_tv_px`: polygon(s) of the part of the panel the camera sees (from the measured pose); everything
    outside them is forbidden too. None = the whole panel.
    """
    W, H = tv_size(cfg)
    m = np.zeros((H, W), dtype=np.uint8)
    visible = [np.round(p * 16).astype(np.int32) for p in normalize_polygons(visible_tv_px) if len(p) >= 3]
    if visible:
        allowed = np.zeros((H, W), dtype=np.uint8)
        for poly in visible:
            cv2.fillPoly(allowed, [poly], 1, lineType=cv2.LINE_8, shift=4)
        m[allowed == 0] = 1
    for (x0, y0, x1, y1) in layout.reserved_rects(cfg):
        m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 1
    shift = 4
    polys = [np.round(p * (1 << shift)).astype(np.int32) for p in normalize_polygons(exclusion_tv_px) if len(p) >= 3]
    if polys:
        cv2.fillPoly(m, polys, 1, lineType=cv2.LINE_8, shift=shift)
        # The rasteriser can miss sub-pixel slivers of a polygon: also mark its outline.
        cv2.polylines(m, polys, True, 1, thickness=1, lineType=cv2.LINE_8, shift=shift)
    m[hidden_bottom_row(cfg):, :] = 1
    return m.astype(bool)


@dataclass(frozen=True)
class PatchSlot:
    """Patch slot: slice image[y0:y0+side, x0:x0+side]."""
    x0: int
    y0: int
    side: int

    @property
    def center_px(self) -> list[float]:
        return [self.x0 + (self.side - 1) / 2.0, self.y0 + (self.side - 1) / 2.0]


def free_slots(cfg: Config, exclusion_tv_px: Polygons = None, visible_tv_px: Polygons = None) -> list[PatchSlot]:
    """Available patch slots, top to bottom then left to right.

    Grid of pitch `side + gap`, centred horizontally, first row `margin` below the top edge. A slot is kept when it
    and the gap around it touch neither a reserved rectangle, nor an exclusion polygon, nor the hidden bottom.
    """
    W, H = tv_size(cfg)
    side, gap, margin = patch_geometry(cfg)
    pitch = side + gap
    n_cols = (W - 2 * margin + gap) // pitch
    if n_cols <= 0:
        return []
    x_start = (W - (n_cols * pitch - gap)) // 2
    forbidden = forbidden_mask(cfg, exclusion_tv_px, visible_tv_px)
    integral = cv2.integral(forbidden.astype(np.uint8))   # (H+1, W+1)
    bottom = hidden_bottom_row(cfg)
    out: list[PatchSlot] = []
    y = margin
    while y + side <= bottom:
        for c in range(n_cols):
            x = x_start + c * pitch
            a0, b0 = max(x - gap, 0), max(y - gap, 0)
            a1, b1 = min(x + side + gap, W), min(y + side + gap, H)
            total = integral[b1, a1] - integral[b0, a1] - integral[b1, a0] + integral[b0, a0]
            if total == 0:
                out.append(PatchSlot(x, y, side))
        y += pitch
    return out


def _draw_patches(img: np.ndarray, slots: Iterable[PatchSlot], colours: Iterable[Sequence[float]]) -> None:
    for slot, rgb in zip(slots, colours):
        img[slot.y0:slot.y0 + slot.side, slot.x0:slot.x0 + slot.side] = to_uint8(np.asarray(rgb, dtype=np.float32))


def _patch_meta(slot: PatchSlot, rgb: Sequence[float], index: int, top_band: bool) -> dict[str, Any]:
    """Patch entry in the exact format of ARCHITECTURE.md §4."""
    return {"center_px": slot.center_px, "half_side_px": slot.side / 2.0, "rgb": quantized_rgb(rgb),
            "index": int(index), "top_band": bool(top_band)}


# ---------------------------------------------------------------------------
# Patch colours
# ---------------------------------------------------------------------------

def grid_colors(cfg: Config) -> np.ndarray:
    """G³ grid in encoded sRGB at linspace(0, 1, G), ordered r (slowest), g, b (fastest)."""
    G = int(cfg.color.patch_grid)
    v = np.linspace(0.0, 1.0, G)
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r, g, b], axis=-1).reshape(-1, 3)


def ramp_colors(cfg: Config) -> np.ndarray:
    """`color.gray_ramp` greys from 0 to 1."""
    v = np.linspace(0.0, 1.0, int(cfg.color.gray_ramp))
    return np.repeat(v[:, None], 3, axis=1)


def top_band_colors(cfg: Config) -> np.ndarray:
    """Colours repeated in the top band (`color.top_band_repeats`), taken from the grid.

    When the count is a cube k³ (27 = 3³), a regular k³ sub-grid avoiding the extremes; otherwise an even sampling
    of the grid.
    """
    n = int(cfg.color.top_band_repeats)
    G = int(cfg.color.patch_grid)
    grid = grid_colors(cfg)
    if n <= 0:
        return np.zeros((0, 3))
    k = int(round(n ** (1.0 / 3.0)))
    if k ** 3 == n and k <= G:
        idx = [int(round((i + 0.5) * G / k - 0.5)) for i in range(k)]
        sel = [ir * G * G + ig * G + ib for ir in idx for ig in idx for ib in idx]
    else:
        sel = np.round(np.linspace(0, len(grid) - 1, n)).astype(int).tolist()
    return grid[sel]


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def flat(cfg: Config, level_or_rgb: float | Sequence[float], id: int, *, name: Optional[str] = None,
         kind: str = "flat", duration_s: Optional[float] = None) -> Pattern:
    """Uniform flat (grey level or RGB, encoded sRGB 0..1) with its code. meta["rgb"] = value sent to the TV."""
    rgb = quantized_rgb(level_or_rgb)
    img = solid_image(cfg, rgb)
    add_code(img, id, cfg)
    if name is None:
        name = f"flat_{int(round(rgb[0] * 100))}" if rgb[0] == rgb[1] == rgb[2] else "flat_rgb"
    return Pattern(id=int(id), name=name, kind=kind, image=img,
                   duration_s=capture_duration_s(cfg) if duration_s is None else float(duration_s),
                   meta={"rgb": rgb})


def flash(cfg: Config) -> Pattern:
    """Opening and closing flash: 90 % white flat, code 0."""
    return flat(cfg, FLASH_LEVEL, 0, name="flash", kind="flash")


def black(cfg: Config, id: int) -> Pattern:
    """Black screen (reflections and black lift test); the codes and their white quiet zones are kept."""
    W, H = tv_size(cfg)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    add_code(img, id, cfg)
    return Pattern(id=int(id), name="black", kind="black", image=img, duration_s=capture_duration_s(cfg),
                   meta={"rgb": [0.0, 0.0, 0.0]})


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def geometry_pattern(cfg: Config, id: int) -> Pattern:
    """Grid of `layout.geometry_markers` with their white quiet zones, on the neutral background.

    meta["markers"] = list of TVMarker actually drawn (a marker that would cover a reserved code rectangle is
    skipped; none does with the reference layout).
    """
    img = solid_image(cfg)
    H, W = img.shape[:2]
    z = layout.quiet_zone_px(cfg.patterns.geometry_markers.size_px)
    reserved = layout.reserved_rects(cfg)
    markers: list[TVMarker] = []
    for m in layout.geometry_markers(cfg):
        x0, y0, side = marker_slice(m.corners_px)
        if any(_overlaps((x0, y0, x0 + side, y0 + side), r) for r in reserved):
            log.warning("Geometry marker %d overlaps a code slot: skipped", m.id)
            continue
        markers.append(m)
        img[max(y0 - z, 0):min(y0 + side + z, H), max(x0 - z, 0):min(x0 + side + z, W)] = 255
    for m in markers:
        draw_marker(img, m.dictionary, m.id, m.corners_px)
    add_code(img, id, cfg)
    return Pattern(id=int(id), name="geometry", kind="geometry", image=img, duration_s=capture_duration_s(cfg),
                   meta={"markers": markers})


def charuco_pattern(cfg: Config, id: int = -1) -> Pattern:
    """ChArUco board `layout.charuco_board` placed at its origin, without code (id -1)."""
    b = layout.charuco_board(cfg)
    img = solid_image(cfg)
    width, height = b.size_px
    board = b.board.generateImage((width, height), marginSize=0, borderBits=1)
    if board.shape[:2] != (height, width):
        raise RuntimeError(f"Unexpected ChArUco board size: {board.shape}")
    x0, y0 = b.origin_px
    img[y0:y0 + height, x0:x0 + width] = board[..., None]
    ch = cfg.patterns.charuco
    return Pattern(id=int(id), name="charuco", kind="charuco", image=img, duration_s=capture_duration_s(cfg),
                   meta={"origin_px": [int(x0), int(y0)], "square_px": int(b.square_px),
                         "size_px": [int(width), int(height)], "square_m": float(b.square_m),
                         "squares": [int(ch.squares_x), int(ch.squares_y)], "dictionary": ch.dictionary})


def moire_pattern(cfg: Config, id: int, period_px: int = 2, orientation: Literal["h", "v"] = "h") -> Pattern:
    """Fine black and white lines over the whole screen (50 % mean light for an even period).

    "h": horizontal lines (intensity varies with v); "v": vertical lines (intensity varies with u).
    """
    if orientation not in ("h", "v"):
        raise ValueError(f"Unknown orientation: {orientation!r} (expected 'h' or 'v')")
    period_px = int(period_px)
    if period_px < 2:
        raise ValueError("The moire period must be at least 2 pixels")
    W, H = tv_size(cfg)
    n = H if orientation == "h" else W
    profile = np.where((np.arange(n) % period_px) < period_px / 2.0, 255, 0).astype(np.uint8)
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[...] = profile[:, None, None] if orientation == "h" else profile[None, :, None]
    add_code(img, id, cfg)
    mean = float(profile.mean() / 255.0)   # white fraction = mean in linear light
    return Pattern(id=int(id), name=f"moire_{orientation}", kind="moire", image=img,
                   duration_s=capture_duration_s(cfg),
                   meta={"period_px": period_px, "orientation": orientation, "mean_linear": mean,
                         "equivalent_srgb_level": float(linear_to_srgb(np.float32(mean)))})


def _patch_items(cfg: Config, top_band_only: bool, seed: int) -> list[tuple[int, np.ndarray, bool]]:
    """Patches to place (global index, rgb, top_band): top band first, then the rest shuffled."""
    grid, ramp, band = grid_colors(cfg), ramp_colors(cfg), top_band_colors(cfg)
    n_g, n_r = len(grid), len(ramp)
    band_items = [(n_g + n_r + i, c, True) for i, c in enumerate(band)]
    if top_band_only:
        return band_items
    others = [(i, c, False) for i, c in enumerate(grid)] + [(n_g + i, c, False) for i, c in enumerate(ramp)]
    order = np.random.default_rng(seed).permutation(len(others))
    return band_items + [others[i] for i in order]


def patch_pages(cfg: Config, first_id: int, exclusion_tv_px: Polygons = None, *, top_band_only: bool = False,
                seed: int = PATCH_SHUFFLE_SEED, visible_tv_px: Polygons = None) -> list[Pattern]:
    """Patch pages: G³ grid + grey ramp + patches repeated in the top band.

    The repeated patches fill the first slots (just below the top edge); the others are shuffled (deterministic
    `seed`) to decorrelate colour and position. As many pages as needed, at most `color.max_patches_per_page`
    patches per page, ids first_id, first_id + 1... `meta["patches"]` follows ARCHITECTURE.md §4; `index` is unique
    (0..G³-1 grid, then ramp, then top band). `exclusion_tv_px`: polygon(s) in TV pixels where no patch is placed;
    `visible_tv_px`: polygon(s) of the panel area seen by the camera (patches only inside).
    """
    slots = free_slots(cfg, exclusion_tv_px, visible_tv_px)
    capacity = min(len(slots), int(cfg.color.max_patches_per_page))
    if capacity <= 0:
        raise ValueError("No free room for the patches (exclusions too large?)")
    items = _patch_items(cfg, top_band_only, seed)
    chunks = [items[i:i + capacity] for i in range(0, len(items), capacity)]
    pages: list[Pattern] = []
    for k, chunk in enumerate(chunks):
        img = solid_image(cfg)
        _draw_patches(img, slots, [c for _, c, _ in chunk])
        page_id = int(first_id) + k
        add_code(img, page_id, cfg)
        meta = [_patch_meta(slot, c, i, b) for slot, (i, c, b) in zip(slots, chunk)]
        name = f"top_band_{k + 1}" if top_band_only else f"patches_{k + 1}"
        pages.append(Pattern(id=page_id, name=name, kind="patches", image=img, duration_s=capture_duration_s(cfg),
                             meta={"patches": meta, "page": k, "page_count": len(chunks)}))
    return pages


def gray_ramp(cfg: Config, id: int, *, exclusion_tv_px: Polygons = None, visible_tv_px: Polygons = None) -> Pattern:
    """Ramp of `color.gray_ramp` grey patches, darkest to lightest, in the free slots.

    meta["patches"] uses the same global indices as the ramp patches of `patch_pages`.
    """
    slots = free_slots(cfg, exclusion_tv_px, visible_tv_px)
    greys = ramp_colors(cfg)
    if len(slots) < len(greys):
        raise ValueError(f"Not enough room for the ramp: {len(slots)} slots for {len(greys)} greys")
    img = solid_image(cfg)
    _draw_patches(img, slots, greys)
    add_code(img, id, cfg)
    offset = len(grid_colors(cfg))
    meta = [_patch_meta(slot, c, offset + i, False) for i, (slot, c) in enumerate(zip(slots, greys))]
    return Pattern(id=int(id), name="gray_ramp", kind="ramp", image=img, duration_s=capture_duration_s(cfg),
                   meta={"patches": meta})
