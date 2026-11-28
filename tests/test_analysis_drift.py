"""Tests for studio.analysis.drift: a 3 px shift is detected (and measured), 0.5 px is not; light change."""
import cv2
import numpy as np
import pytest

from studio.analysis.drift import DriftMonitor
from studio.config import load_config

W, H = 1080, 1920
CARD = (100, 1500, 90, 90)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def _scene(card_grey=0.45):
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.uniform(0, 1, (H, W)).astype(np.float32), (0, 0), 3)
    tex = (tex - tex.mean()) / tex.std() * 0.08 + 0.5
    img = np.repeat(tex[..., None], 3, axis=2)
    cv2.rectangle(img, (200, 300), (600, 700), (0.8, 0.7, 0.6), -1)
    cv2.circle(img, (800, 1200), 120, (0.3, 0.4, 0.6), -1)
    x, y, w, h = CARD
    img[y - 20:y + h + 20, x - 20:x + w + 20] = card_grey
    return np.clip(img, 0, 1).astype(np.float32)


def _fixed_mask():
    """Non-rectangular mask: the whole image except the presenter's silhouette (ellipse) and the top band."""
    m = np.ones((H, W), np.uint8)
    m[:250] = 0
    cv2.ellipse(m, (540, 1150), (260, 520), 0, 0, 360, 0, -1)
    return m.astype(bool)


def _shifted(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


@pytest.fixture(scope="module")
def monitor(cfg):
    return DriftMonitor((_scene() * 255).astype(np.uint8), _fixed_mask(), CARD, cfg)


def test_still(monitor):
    s = monitor.check((_scene() * 255).astype(np.uint8))
    assert not s.camera_moved and not s.light_changed
    assert s.shift_px < 0.1
    assert s.gray_card_delta_e < 0.5


def test_3px_shift_detected(monitor):
    s = monitor.check(_shifted(_scene(), 2.4, -1.8))
    assert s.camera_moved
    assert abs(s.shift_px - 3.0) < 0.3


def test_shift_sign(monitor):
    dx, dy, _ = monitor.shift(_shifted(_scene(), 2.0, -1.0))
    assert abs(dx - 2.0) < 0.3 and abs(dy + 1.0) < 0.3


def test_half_pixel_shift_ignored(monitor):
    s = monitor.check(_shifted(_scene(), 0.3, 0.4))
    assert not s.camera_moved
    assert abs(s.shift_px - 0.5) < 0.2


def test_moving_presenter_ignored(monitor):
    img = _scene()
    cv2.ellipse(img, (560, 1150), (200, 450), 0, 0, 360, (0.9, 0.2, 0.2), -1)   # in the excluded area
    s = monitor.check(img)
    assert not s.camera_moved and s.shift_px < 0.3


def test_light_changed(monitor):
    s = monitor.check(_scene(card_grey=0.52))
    assert s.light_changed
    assert s.gray_card_delta_e > 2.0
    assert not s.camera_moved


def test_no_gray_card(cfg):
    m = DriftMonitor(_scene(), _fixed_mask(), None, cfg)
    s = m.check(_scene(card_grey=0.6))
    assert s.gray_card_delta_e is None and not s.light_changed
