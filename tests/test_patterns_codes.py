"""Codes and geometry markers read back after a synthetic perspective projection + blur + noise."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.patterns import (add_code, charuco_pattern, empty_calibration_sequence, flat, read_code, read_code_ids,
                             recalibration_sequence)
from studio.patterns.codes import draw_marker
from studio.patterns.layout import code_slots, dictionary

CAMERA_SIZE = (1080, 1920)   # width, height (portrait)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def sequence(cfg):
    return empty_calibration_sequence(cfg)


def tv_to_camera_homography(cfg) -> np.ndarray:
    """TV seen at an angle in a portrait image (active-area corners, OpenCV convention)."""
    W, H = cfg.hardware.tv.resolution_px
    tv = np.float32([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5], [-0.5, H - 0.5]])
    cam = np.float32([[40, 690], [1035, 735], [1010, 1300], [70, 1260]])
    return cv2.getPerspectiveTransform(tv, cam)


def film(tv_image: np.ndarray, H_tc: np.ndarray, seed: int = 0, blur_sigma: float = 1.0,
         noise_sigma: float = 3.0) -> np.ndarray:
    """Perspective projection (with anti-aliasing) + optical blur + noise, on a grey room background."""
    f = 2   # pre-downsampling: reduced pixel j has its centre at f*j + (f-1)/2 on the TV
    small = cv2.resize(tv_image, (tv_image.shape[1] // f, tv_image.shape[0] // f), interpolation=cv2.INTER_AREA)
    S = np.array([[f, 0, (f - 1) / 2], [0, f, (f - 1) / 2], [0, 0, 1]], dtype=np.float64)
    img = cv2.warpPerspective(small, H_tc @ S, CAMERA_SIZE, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 85, 80))
    img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    noise = np.random.default_rng(seed).normal(0, noise_sigma, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def test_codes_read_on_the_whole_sequence(cfg, sequence):
    H_tc = tv_to_camera_homography(cfg)
    for k, p in enumerate(sequence):
        assert read_code(film(p.image, H_tc, seed=k), cfg) == p.id, p.name


def test_codes_read_on_recalibration(cfg):
    H_tc = tv_to_camera_homography(cfg)
    for k, p in enumerate(recalibration_sequence(cfg)):
        assert read_code(film(p.image, H_tc, seed=100 + k), cfg) == p.id, p.name


def test_float_image_and_no_false_positive(cfg):
    H_tc = tv_to_camera_homography(cfg)
    assert read_code(film(charuco_pattern(cfg).image, H_tc), cfg) is None
    assert read_code(np.full((1920, 1080, 3), 128, np.uint8), cfg) is None
    img = film(flat(cfg, 0.5, 42).image, H_tc)
    assert read_code(img.astype(np.float32) / 255, cfg) == 42
    assert read_code(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cfg) == 42


def test_disagreeing_codes_give_none(cfg, sequence):
    img = sequence[3].image.copy()
    draw_marker(img, cfg.patterns.codes.dictionary, 77, code_slots(cfg)[1].corners_px)   # right code replaced
    filmed = film(img, tv_to_camera_homography(cfg))
    assert sorted(read_code_ids(filmed, cfg)) == [3, 77]
    assert read_code(filmed, cfg) is None


def test_one_visible_code_is_enough(cfg, sequence):
    img = sequence[2].image.copy()
    W = img.shape[1]
    img[:, W // 2:] = 128   # right code hidden
    assert read_code(film(img, tv_to_camera_homography(cfg)), cfg) == sequence[2].id


def test_geometry_markers_and_pixel_convention(cfg, sequence):
    """Detected corners land on the projection of the meta["markers"] corners (OpenCV convention)."""
    geo = next(p for p in sequence if p.kind == "geometry")
    H_tc = tv_to_camera_homography(cfg)
    filmed = film(geo.image, H_tc, blur_sigma=0.8, noise_sigma=2.0)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(dictionary(cfg.patterns.geometry_markers.dictionary), params)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(filmed, cv2.COLOR_RGB2GRAY))
    assert ids is not None
    found = {int(i): c.reshape(4, 2) for i, c in zip(ids.reshape(-1), corners)}
    expected = {m.id: m for m in geo.meta["markers"]}
    assert set(found) == set(expected)
    errors = []
    for i, c in found.items():
        proj = cv2.perspectiveTransform(np.asarray(expected[i].corners_px, np.float64).reshape(-1, 1, 2), H_tc)
        errors.append(np.linalg.norm(proj.reshape(4, 2) - c, axis=1))
    errors = np.concatenate(errors)
    assert errors.mean() < 0.35 and errors.max() < 1.0, (errors.mean(), errors.max())


def test_add_code_rejects_invalid_input(cfg):
    W, H = cfg.hardware.tv.resolution_px
    img = np.zeros((H, W, 3), np.uint8)
    with pytest.raises(ValueError):
        add_code(img, -1, cfg)
    with pytest.raises(ValueError):
        add_code(img, 250, cfg)
    with pytest.raises(ValueError):
        add_code(np.zeros((100, 100, 3), np.uint8), 1, cfg)
