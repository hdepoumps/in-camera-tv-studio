"""Pattern generators: sizes, reserved zones, patches."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.image_io import to_uint8
from studio.patterns import (add_code, black, charuco_pattern, flash, flat, free_slots, geometry_pattern, gray_ramp,
                             moire_pattern, patch_pages, reserved_rects)
from studio.patterns.generators import hidden_bottom_row, patch_geometry
from studio.patterns.layout import charuco_board, geometry_markers, quiet_zone_px

# Probe exclusion zone (irregular octagon around the centre of the screen), TV pixels.
PROBE_POLYGON = [[1900 + 260 * np.cos(a), 900 + 300 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def cfg_small():
    """Smaller TV: no size may be hard-coded."""
    return load_config(use_local=False, overrides={
        "hardware": {"tv": {"resolution_px": [1920, 1080]}},
        "patterns": {"geometry_markers": {"size_px": 150, "margin_px": 60}, "codes": {"size_px": 110}},
        "color": {"patch_size_px": 60},
    })


@pytest.fixture(scope="module")
def pages(cfg):
    return patch_pages(cfg, 7)


@pytest.fixture(scope="module")
def probe_pages(cfg):
    return patch_pages(cfg, 7, exclusion_tv_px=PROBE_POLYGON)


def patch_slice(p):
    """Slice (x0, y0, x1, y1) described by center_px / half_side_px (OpenCV convention)."""
    cu, cv = p["center_px"]
    d = p["half_side_px"]
    x0, y0 = int(round(cu - d + 0.5)), int(round(cv - d + 0.5))
    return x0, y0, x0 + int(round(2 * d)), y0 + int(round(2 * d))


def check_codes(p, cfg):
    """Each reserved rectangle holds exactly the white quiet zone + the pattern's code."""
    expected = np.zeros_like(p.image)
    add_code(expected, p.id, cfg)
    for (x0, y0, x1, y1) in reserved_rects(cfg):
        assert np.array_equal(p.image[y0:y1, x0:x1], expected[y0:y1, x0:x1]), f"reserved zone altered ({p.name})"


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def all_patches(pages):
    return [q for p in pages for q in p.meta["patches"]]


def test_sizes_and_background(cfg):
    W, H = cfg.hardware.tv.resolution_px
    bg = to_uint8(np.asarray(cfg.patterns.neutral_background, dtype=np.float32))
    for p in [geometry_pattern(cfg, 1), flat(cfg, 0.18, 2), moire_pattern(cfg, 5), moire_pattern(cfg, 6, orientation="v"),
              gray_ramp(cfg, 11), black(cfg, 12), flash(cfg), charuco_pattern(cfg)]:
        assert p.image.shape == (H, W, 3) and p.image.dtype == np.uint8, p.name
        assert p.duration_s > 0
        if p.kind != "charuco":
            check_codes(p, cfg)
    g = geometry_pattern(cfg, 1)
    assert np.array_equal(g.image[H // 2, W // 2], bg)
    assert np.array_equal(gray_ramp(cfg, 11).image[H - 1, W - 1], bg)
    assert bg.min() > 0   # never black


def test_flat_flash_black(cfg):
    a = flat(cfg, 0.5, 3)
    assert a.kind == "flat" and a.meta["rgb"] == [128 / 255] * 3
    assert np.all(a.image[-1, :, :] == 128)
    f = flash(cfg)
    assert f.id == 0 and f.kind == "flash" and f.meta["rgb"][0] == pytest.approx(0.9, abs=1 / 255)
    b = black(cfg, 12)
    assert b.kind == "black" and np.all(b.image[-1] == 0)
    c = flat(cfg, (0.2, 0.4, 0.6), 4)
    assert c.meta["rgb"] == pytest.approx([0.2, 0.4, 0.6], abs=0.5 / 255)
    with pytest.raises(ValueError):
        flat(cfg, 1.2, 3)
    with pytest.raises(ValueError):
        flat(cfg, 0.5, 250)   # outside DICT_4X4_250


def test_geometry(cfg):
    p = geometry_pattern(cfg, 1)
    expected = geometry_markers(cfg)
    assert p.kind == "geometry"
    assert [m.id for m in p.meta["markers"]] == [m.id for m in expected]
    z = quiet_zone_px(cfg.patterns.geometry_markers.size_px)
    reserved = reserved_rects(cfg)
    for m in p.meta["markers"]:
        c = np.asarray(m.corners_px)
        x0, y0 = int(c[:, 0].min() + 0.5), int(c[:, 1].min() + 0.5)
        x1, y1 = int(c[:, 0].max() + 0.5), int(c[:, 1].max() + 0.5)
        assert not any(overlaps((x0, y0, x1, y1), r) for r in reserved)
        ref = cv2.aruco.generateImageMarker(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, m.dictionary)), m.id, x1 - x0, borderBits=1)
        assert np.array_equal(p.image[y0:y1, x0:x1, 0], ref)
        # white quiet zone (outside the reserved rectangles, already checked)
        assert np.all(p.image[max(y0 - z, 0):y0, x0:x1] == 255)
        assert np.all(p.image[y1:y1 + z, x0:x1] == 255)


def test_charuco(cfg):
    p = charuco_pattern(cfg)
    b = charuco_board(cfg)
    x0, y0 = b.origin_px
    width, height = b.size_px
    assert p.id == -1 and p.kind == "charuco"
    ref = b.board.generateImage((width, height), marginSize=0, borderBits=1)
    assert np.array_equal(p.image[y0:y0 + height, x0:x0 + width, 1], ref)
    det = cv2.aruco.CharucoDetector(b.board)
    corners, ids, _, _ = det.detectBoard(cv2.cvtColor(p.image, cv2.COLOR_RGB2GRAY))
    ch = cfg.patterns.charuco
    assert ids is not None and len(ids) > 0.9 * (ch.squares_x - 1) * (ch.squares_y - 1)
    # Chessboard corner k sits between pixels: origin + square * (k + 1) - 0.5 (OpenCV convention)
    sq = b.square_px
    for cid, c in zip(ids.reshape(-1), corners.reshape(-1, 2)):
        i, j = int(cid) % (ch.squares_x - 1), int(cid) // (ch.squares_x - 1)
        assert c == pytest.approx([x0 + sq * (i + 1) - 0.5, y0 + sq * (j + 1) - 0.5], abs=0.6)


@pytest.mark.parametrize("orientation", ["h", "v"])
def test_moire(cfg, orientation):
    p = moire_pattern(cfg, 5, period_px=2, orientation=orientation)
    W, H = cfg.hardware.tv.resolution_px
    bottom = p.image[hidden_bottom_row(cfg):, :, 0].astype(np.float64)
    assert bottom.mean() / 255 == pytest.approx(0.5, abs=1e-3)
    assert p.kind == "moire" and p.meta["period_px"] == 2 and p.meta["orientation"] == orientation
    assert p.meta["mean_linear"] == pytest.approx(0.5)
    line = p.image[H - 1, :, 0] if orientation == "v" else p.image[:, W - 1, 0]
    assert set(np.unique(line)) == {0, 255} and line[0] != line[1]
    check_codes(p, cfg)
    with pytest.raises(ValueError):
        moire_pattern(cfg, 5, orientation="x")
    with pytest.raises(ValueError):
        moire_pattern(cfg, 5, period_px=1)


def test_patch_count_and_uniqueness(cfg, pages):
    G, R, B = cfg.color.patch_grid, cfg.color.gray_ramp, cfg.color.top_band_repeats
    patches = all_patches(pages)
    assert len(patches) == G ** 3 + R + B == 729 + 33 + 27
    assert sorted(q["index"] for q in patches) == list(range(len(patches)))
    assert sum(q["top_band"] for q in patches) == B
    assert [p.id for p in pages] == list(range(7, 7 + len(pages)))
    for p in pages:
        assert 0 < len(p.meta["patches"]) <= cfg.color.max_patches_per_page
        assert p.kind == "patches"
        check_codes(p, cfg)
    # colours: the whole linspace(0, 1, G) grid and the ramp are present
    rgbs = [tuple(np.round(np.asarray(q["rgb"]) * 255).astype(int)) for q in patches if not q["top_band"]]
    levels = to_uint8(np.linspace(0, 1, G).astype(np.float32))
    grid = {(int(r), int(g), int(b)) for r in levels for g in levels for b in levels}
    assert grid <= set(rgbs)
    ramp = to_uint8(np.linspace(0, 1, R).astype(np.float32))
    assert {(int(v),) * 3 for v in ramp} <= set(rgbs)
    # the top band repeats grid colours
    band = {tuple(np.round(np.asarray(q["rgb"]) * 255).astype(int)) for q in patches if q["top_band"]}
    assert len(band) == B and band <= grid
    # exact metadata format (ARCHITECTURE.md §4)
    q = patches[0]
    assert set(q) == {"center_px", "half_side_px", "rgb", "index", "top_band"}
    assert len(q["center_px"]) == 2 and len(q["rgb"]) == 3 and isinstance(q["half_side_px"], float)


def test_patches_drawn_and_placed(cfg, probe_pages):
    W, H = cfg.hardware.tv.resolution_px
    reserved = reserved_rects(cfg)
    bottom = hidden_bottom_row(cfg)
    assert bottom == int(H * (1 - cfg.patterns.hidden_bottom_fraction))
    side, gap, _ = patch_geometry(cfg)
    poly = np.asarray(PROBE_POLYGON, np.float32).reshape(-1, 1, 2)
    for p in probe_pages:
        check_codes(p, cfg)
        rects = []
        for q in p.meta["patches"]:
            x0, y0, x1, y1 = patch_slice(q)
            rects.append((x0, y0, x1, y1))
            assert x1 - x0 == side == cfg.color.patch_size_px
            assert 0 <= x0 and x1 <= W and 0 <= y0, "patch outside the screen"
            assert y1 - 0.5 < H * (1 - cfg.patterns.hidden_bottom_fraction) and y1 <= bottom, "patch in hidden bottom"
            assert not any(overlaps((x0, y0, x1, y1), r) for r in reserved), "patch on a code"
            # Whole square (pixel edges, plus the gap) outside the probe polygon, checked geometrically
            us = np.linspace(x0 - 0.5 - gap, x1 - 0.5 + gap, 25)
            vs = np.linspace(y0 - 0.5 - gap, y1 - 0.5 + gap, 25)
            for u in us:
                for v in vs:
                    assert cv2.pointPolygonTest(poly, (float(u), float(v)), False) < 0, "patch in probe polygon"
            for (u, v) in PROBE_POLYGON:
                assert not (x0 - 0.5 <= u <= x1 - 0.5 and y0 - 0.5 <= v <= y1 - 0.5)
            ref = np.round(np.asarray(q["rgb"]) * 255).astype(np.uint8)
            assert np.all(p.image[y0:y1, x0:x1] == ref)
        for i in range(len(rects)):   # disjoint patches on a page
            for j in range(i + 1, len(rects)):
                assert not overlaps(rects[i], rects[j])
    assert len(all_patches(probe_pages)) == 789
    # Nothing but the background in the hidden bottom (patches never go there)
    bg = to_uint8(np.asarray(cfg.patterns.neutral_background, dtype=np.float32))
    for p in probe_pages:
        assert np.all(p.image[bottom:] == bg)


def test_top_band_below_top_edge(cfg, pages):
    band = [q for q in all_patches(pages) if q["top_band"]]
    others = [q for q in all_patches(pages) if not q["top_band"]]
    assert min(q["center_px"][1] for q in band) < cfg.color.patch_size_px   # first row, just below the top edge
    assert max(q["center_px"][1] for q in band) < min(np.median([q["center_px"][1] for q in others]),
                                                      0.25 * cfg.hardware.tv.resolution_px[1])
    only = patch_pages(cfg, 3, top_band_only=True)
    assert len(only) == 1 and len(all_patches(only)) == cfg.color.top_band_repeats
    assert all(q["top_band"] for q in all_patches(only))


def test_gray_ramp(cfg):
    p = gray_ramp(cfg, 11, exclusion_tv_px=PROBE_POLYGON)
    qs = p.meta["patches"]
    assert p.kind == "ramp" and len(qs) == cfg.color.gray_ramp
    levels = [q["rgb"][0] for q in qs]
    assert levels == sorted(levels) and levels[0] == 0 and levels[-1] == 1
    assert all(q["rgb"][0] == q["rgb"][1] == q["rgb"][2] for q in qs)
    check_codes(p, cfg)


def test_exclusion_list_and_capacity(cfg):
    n0 = len(free_slots(cfg))
    left = [[-0.5, -0.5], [1000, -0.5], [1000, 2159.5], [-0.5, 2159.5]]
    right = [[2840, -0.5], [3839.5, -0.5], [3839.5, 2159.5], [2840, 2159.5]]
    slots = free_slots(cfg, [left, right])
    assert 0 < len(slots) < n0
    assert all(s.x0 > 1000 and s.x0 + s.side < 2840 for s in slots)
    pages = patch_pages(cfg, 7, exclusion_tv_px=[left, right])
    assert len(all_patches(pages)) == 789 and len(pages) > 4
    with pytest.raises(ValueError):
        patch_pages(cfg, 7, exclusion_tv_px=[[-1, -1], [4000, -1], [4000, 3000], [-1, 3000]])


def test_other_resolution(cfg_small):
    W, H = cfg_small.hardware.tv.resolution_px
    pages = patch_pages(cfg_small, 7)
    assert len(all_patches(pages)) == 789
    for p in pages + [geometry_pattern(cfg_small, 1), moire_pattern(cfg_small, 5), black(cfg_small, 9)]:
        assert p.image.shape == (H, W, 3)
        check_codes(p, cfg_small)
    for q in all_patches(pages):
        assert patch_slice(q)[3] <= hidden_bottom_row(cfg_small)
