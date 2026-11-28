"""Tests for studio.color.noise: sigma and correlation recovered within 10 %, matching and deterministic grain."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from studio.color.noise import generate_grain, lag1_correlation, measure_noise
from studio.config import load_config
from studio.contracts import NoiseModel

W, H = 640, 480
CORR_SIGMA = 0.8


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def true_sigma(level):
    return 0.003 + 0.008 * level


def _base():
    level = np.linspace(0.15, 0.85, W)[None, :] * np.ones((H, 1))
    return np.repeat(level[..., None], 3, axis=2)


def _frames(n, seed, uint8=True):
    rng = np.random.default_rng(seed)
    base = _base()
    out = []
    for _ in range(n):
        noise = np.stack([gaussian_filter(rng.standard_normal((H, W)), CORR_SIGMA) for _ in range(3)], -1)
        noise /= noise.std()
        img = np.clip(base + noise * true_sigma(base), 0, 1)
        out.append((img * 255 + 0.5).astype(np.uint8) if uint8 else img.astype(np.float32))
    return out


@pytest.fixture(scope="module")
def model(cfg):
    m = np.ones((H, W), bool)
    m[:, :8] = False
    return measure_noise(_frames(10, 0), m, cfg)


def test_sigma_recovered(model):
    assert model.levels.ndim == 1 and model.sigma_rgb.shape == (len(model.levels), 3)
    expected = true_sigma(model.levels)[:, None]
    error = np.abs(model.sigma_rgb / expected - 1)
    assert error.max() < 0.10, error.max()


def test_correlation_recovered(model):
    assert abs(model.correlation_px / CORR_SIGMA - 1) < 0.10, model.correlation_px


def test_white_noise(cfg):
    rng = np.random.default_rng(3)
    frames = [np.clip(0.5 + rng.normal(0, 0.01, (200, 300, 3)), 0, 1).astype(np.float32) for _ in range(6)]
    m = measure_noise(frames, np.ones((200, 300), bool), cfg)
    assert m.correlation_px == 0.0
    assert np.allclose(m.sigma_rgb, 0.01, rtol=0.05)


def test_several_sequences(cfg):
    rng = np.random.default_rng(4)
    seq_a = [np.clip(0.2 + rng.normal(0, 0.004, (100, 100, 3)), 0, 1).astype(np.float32) for _ in range(5)]
    seq_b = [np.clip(0.64 + rng.normal(0, 0.012, (100, 100, 3)), 0, 1).astype(np.float32) for _ in range(5)]
    m = measure_noise([seq_a, seq_b], np.ones((100, 100), bool), cfg)
    assert len(m.levels) == 2
    assert np.allclose(m.sigma_rgb[0], 0.004, rtol=0.1) and np.allclose(m.sigma_rgb[1], 0.012, rtol=0.1)


def test_grain_matches_model(model):
    base = _base().astype(np.float32)
    g = generate_grain((H, W), model, base, seed=11)
    assert g.shape == (H, W, 3) and g.dtype == np.float32
    for a, b in [(40, 120), (280, 360), (520, 600)]:
        level = base[0, a:b, 0].mean()
        measured = g[20:-20, a:b].std()
        assert abs(measured / true_sigma(level) - 1) < 0.10, (level, measured)
    rho = np.mean(g[:, 1:] * g[:, :-1]) / np.mean(g ** 2)
    assert abs(rho - lag1_correlation(model.correlation_px)) < 0.03


def test_grain_deterministic(model):
    a = generate_grain((50, 60), model, None, seed=5)
    b = generate_grain((50, 60), model, None, seed=5)
    c = generate_grain((50, 60), model, None, seed=6)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_grain_measure_round_trip(cfg):
    """Grain generated then measured again gives back its model (measurement / generation consistency)."""
    model = NoiseModel(levels=np.array([0.2, 0.8]), sigma_rgb=np.array([[0.004, 0.005, 0.006],
                                                                       [0.010, 0.011, 0.012]]),
                       correlation_px=1.2)
    base = _base().astype(np.float32)
    frames = [base + generate_grain((H, W), model, base, seed=k) for k in range(8)]
    m = measure_noise(frames, np.ones((H, W), bool), cfg)
    assert abs(m.correlation_px / 1.2 - 1) < 0.05
    expected = np.stack([np.interp(m.levels, [0.2, 0.8], model.sigma_rgb[:, c]) for c in range(3)], 1)
    assert np.abs(m.sigma_rgb / expected - 1).max() < 0.10
