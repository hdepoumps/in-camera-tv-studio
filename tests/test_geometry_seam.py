"""Tests for studio.geometry.seam: seam (independent ground truth, estimated pose) and extension mask."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import geometry_synth as syn  # noqa: E402

from studio.config import load_config  # noqa: E402
from studio.contracts import CameraModel, Seam  # noqa: E402
from studio.geometry.pose import detect_tv_markers, estimate_tv_pose, pose_angles  # noqa: E402
from studio.geometry.seam import compute_seam, extension_mask, seam_y_at  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return syn.standard_scene()


def _truth(scene, R, t, xs):
    """y of the true seam at abscissae xs, by independent projection (synthesis)."""
    w, h = scene["cfg"].hardware.tv.active_area_m
    X = np.linspace(-3, 3, 200001)
    p = syn.project(np.column_stack([X, np.full_like(X, h / 2), 0 * X]), scene["K"], scene["dist"], R, t)
    o = np.argsort(p[:, 0])
    return np.interp(xs, p[o, 0], p[o, 1])


def test_true_seam(scene):
    s = compute_seam(scene["camera"], scene["pose"], scene["cfg"])
    p = np.asarray(s.points_px)
    assert p[0, 0] == pytest.approx(-0.5) and p[-1, 0] == pytest.approx(scene["camera"].width - 0.5)
    assert np.all(np.diff(p[:, 0]) > 0)
    truth = _truth(scene, scene["R"], scene["t"], p[:, 0])
    assert np.abs(p[:, 1] - truth).max() < 0.05
    assert s.mean_y_px == pytest.approx(truth.mean(), abs=0.05)
    slope = np.polyfit(p[:, 0], truth, 1)[0]
    assert s.tilt_deg == pytest.approx(np.degrees(np.arctan(slope)), abs=1e-3)
    # The tilt sign matches the TV roll.
    assert np.sign(s.tilt_deg) == np.sign(pose_angles(scene["R"])["roll"])
    assert not s.side_edges_visible


def test_seam_from_estimated_pose(scene):
    cfg = scene["cfg"]
    res = estimate_tv_pose(detect_tv_markers(scene["image"], cfg), scene["camera"], cfg)
    s = compute_seam(scene["camera"], res.pose, cfg)
    p = np.asarray(s.points_px)
    truth = _truth(scene, scene["R"], scene["t"], p[:, 0])
    assert np.abs(p[:, 1] - truth).max() <= 0.5


def test_seam_matches_image_edge(scene):
    """The visible top edge in the image (dark bezel -> light content) falls on the seam."""
    s = compute_seam(scene["camera"], scene["pose"], scene["cfg"])
    gray = cv2.cvtColor(scene["image"], cv2.COLOR_RGB2GRAY).astype(np.float64)
    for x in (200, 540, 900):
        yc = seam_y_at(s, x)
        y0 = int(round(yc)) - 6                          # inside the dark bezel (about 10 px high here)
        col = gray[y0:y0 + 16, x]
        top, bottom = col[:3].mean(), col[-4:].mean()    # dark bezel (above); grey pattern background (below)
        level = (bottom + top) / 2
        k = int(np.argmax(col > level))                  # first crossing of half height, interpolated
        y_meas = y0 + k - 1 + (level - col[k - 1]) / (col[k] - col[k - 1])
        assert abs(y_meas - yc) < 0.5, (x, y_meas, yc)


def test_side_edges_visible(scene):
    cfg = scene["cfg"]
    R, t, _ = syn.true_pose(cfg, offset=(0.0, 0.0, 3.0))    # camera moved back: TV narrower than the field
    pose = syn.pose_of(R, t)
    s = compute_seam(scene["camera"], pose, cfg)
    assert s.side_edges_visible
    p = np.asarray(s.points_px)
    assert p[0, 0] == pytest.approx(-0.5) and p[-1, 0] == pytest.approx(scene["camera"].width - 0.5)
    truth = _truth(scene, R, t, p[:, 0])   # edge line extended beyond the panel
    assert np.abs(p[:, 1] - truth).max() < 0.05


def _straight_seam(y: float, width: int) -> Seam:
    return Seam(points_px=[[-0.5, y], [width - 0.5, y]], mean_y_px=y, tilt_deg=0.0)


def test_mask_feather():
    cfg = load_config(use_local=False, overrides={"compositing": {"seam_feather_px": 6, "seam_inset_px": 6}})
    cam = CameraModel(width=40, height=100, K=[[100, 0, 19.5], [0, 100, 49.5], [0, 0, 1]])
    m = extension_mask(_straight_seam(30.0, 40), cam, cfg)
    assert m.shape == (100, 40) and m.dtype == np.float32
    col = m[:, 7]
    boundary = 36.0
    assert np.all(col[: int(boundary - 3)] == 1.0)
    assert np.all(col[int(boundary + 3) + 1:] == 0.0)
    assert col[36] == pytest.approx(0.5)
    assert np.all(np.diff(col) <= 0)
    assert col[30] == 1.0    # the top edge itself is covered by the extension
    # Symmetric smoothstep around the boundary.
    assert col[35] + col[37] == pytest.approx(1.0, abs=1e-6)


def test_mask_tilted_and_hard(scene):
    cfg = load_config(use_local=False, overrides={"compositing": {"seam_feather_px": 0, "seam_inset_px": 2}})
    cam = CameraModel(width=50, height=80, K=[[100, 0, 24.5], [0, 100, 39.5], [0, 0, 1]])
    s = Seam(points_px=[[-0.5, 20.0], [49.5, 40.0]], mean_y_px=30.0, tilt_deg=21.8)
    m = extension_mask(s, cam, cfg)
    assert set(np.unique(m)) <= {0.0, 1.0}
    for x in (0, 25, 49):
        yb = seam_y_at(s, x) + 2
        assert m[int(np.ceil(yb)) - 1, x] == 1.0 and m[int(np.ceil(yb)) + 1, x] == 0.0
    # With the actual seam of the scene and the default config.
    cfg = scene["cfg"]
    s = compute_seam(scene["camera"], scene["pose"], cfg)
    m = extension_mask(s, scene["camera"], cfg)
    assert m.shape == (scene["camera"].height, scene["camera"].width)
    assert m[: int(s.mean_y_px) - 30].min() == 1.0 and m[int(s.mean_y_px) + 30:].max() == 0.0
    # Mask is 0.5 exactly seam_inset_px below the seam at every column.
    xs = np.arange(scene["camera"].width)
    yb = np.asarray(seam_y_at(s, xs)) + cfg.compositing.seam_inset_px
    rows = np.rint(yb).astype(int)
    vals = m[rows, xs]
    f = cfg.compositing.seam_feather_px
    expected = 1 - np.clip((rows - (yb - f / 2)) / f, 0, 1) ** 2 * (3 - 2 * np.clip((rows - (yb - f / 2)) / f, 0, 1))
    assert np.allclose(vals, expected, atol=1e-6)
