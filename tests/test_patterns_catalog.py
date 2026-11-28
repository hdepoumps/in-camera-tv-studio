"""Pattern sequences and PNG export."""
from __future__ import annotations

import json

import numpy as np
import pytest

from studio.config import load_config
from studio.image_io import read_image
from studio.patterns import (FLICKER_DURATION_S, UNIFORMITY_LEVELS, empty_calibration_sequence, export_patterns,
                             recalibration_sequence)
from studio.patterns.codes import dictionary_size

PROBE_RECT = [[1700, 650], [2150, 650], [2150, 1250], [1700, 1250]]


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def sequence(cfg):
    return empty_calibration_sequence(cfg, exclusion_tv_px=PROBE_RECT)


def test_order_and_kinds(sequence):
    kinds = [p.kind for p in sequence]
    n_pages = kinds.count("patches")
    assert n_pages >= 1
    expected = (["flash", "geometry", "flat", "flat", "flicker", "moire", "moire"] + ["patches"] * n_pages
                + ["ramp", "black", "flash"])
    assert kinds == expected
    assert [p.meta["rgb"][0] for p in sequence[2:4]] == pytest.approx(list(UNIFORMITY_LEVELS), abs=1 / 255)
    assert [p.meta["orientation"] for p in sequence if p.kind == "moire"] == ["h", "v"]


def test_ids(cfg, sequence):
    assert sequence[0].id == 0 and sequence[-1].id == 0
    ids = [p.id for p in sequence[1:-1]]
    assert len(set(ids)) == len(ids)
    assert min(ids) >= 1 and max(ids) <= 249 and max(ids) < dictionary_size(cfg.patterns.codes.dictionary)
    assert ids == list(range(1, len(ids) + 1))


def test_durations_and_images(cfg, sequence):
    W, H = cfg.hardware.tv.resolution_px
    for p in sequence:
        assert p.duration_s > 0 and p.kind and p.name
        assert p.image.shape == (H, W, 3) and p.image.dtype == np.uint8
    fl = next(p for p in sequence if p.kind == "flicker")
    assert fl.duration_s == FLICKER_DURATION_S == 3.0
    assert fl.meta["n_frames"] >= FLICKER_DURATION_S * cfg.hardware.camera.fps
    assert fl.meta["rgb"][0] == pytest.approx(0.5, abs=1 / 255)
    # never a black background, except the black pattern (and the moire lines)
    for p in sequence:
        if p.kind not in ("black", "moire"):
            assert p.image[-1, -1].min() > 0, p.name


def test_sequence_patches(sequence):
    patches = [q for p in sequence if p.kind == "patches" for q in p.meta["patches"]]
    assert len(patches) == 729 + 33 + 27
    assert len({q["index"] for q in patches}) == len(patches)


def test_recalibration(cfg):
    seq = recalibration_sequence(cfg)
    kinds = [p.kind for p in seq]
    assert kinds[:3] == ["moire", "moire", "flat"] and kinds[-1] == "black"
    patches = [q for p in seq if p.kind == "patches" for q in p.meta["patches"]]
    assert len(patches) == cfg.color.top_band_repeats and all(q["top_band"] for q in patches)
    ids = [p.id for p in seq]
    assert len(set(ids)) == len(ids) and 0 not in ids
    assert [p.kind for p in recalibration_sequence(cfg, zones=["black", "flat"])] == ["flat", "black"]
    with pytest.raises(ValueError):
        recalibration_sequence(cfg, zones=["unknown"])
    # zones given as an exclusion polygon (presenter's silhouette over the left top band)
    silhouette = [[-0.5, -0.5], [1500, -0.5], [1500, 1000], [-0.5, 1000]]
    seq2 = recalibration_sequence(cfg, zones=[silhouette])
    band = [q for p in seq2 if p.kind == "patches" for q in p.meta["patches"]]
    assert len(band) == cfg.color.top_band_repeats
    assert all(q["center_px"][0] - q["half_side_px"] > 1500 for q in band)


def test_export(tmp_path):
    small = load_config(use_local=False, overrides={
        "hardware": {"tv": {"resolution_px": [1920, 1080]}},
        "patterns": {"geometry_markers": {"size_px": 150, "margin_px": 60}, "codes": {"size_px": 110}},
        "color": {"patch_size_px": 60},
    })
    paths = export_patterns(small, tmp_path / "patterns")
    assert paths and all(p.exists() and p.suffix == ".png" for p in paths)
    assert read_image(paths[0]).shape == (1080, 1920, 3)
    index = json.loads((tmp_path / "patterns" / "index.json").read_text(encoding="utf-8"))
    assert len(index["patterns"]) == len(paths)
    assert any(p["kind"] == "charuco" for p in index["patterns"])
    geo = next(p for p in index["patterns"] if p["kind"] == "geometry")
    assert isinstance(geo["meta"]["markers"][0]["corners_px"], list)
