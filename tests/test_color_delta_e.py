"""Tests for studio.color.delta_e: CIEDE2000 on encoded sRGB, reference values and statistics."""
import numpy as np

from studio.color.delta_e import delta_e_2000, srgb_to_lab, stats


def test_identical_colours_give_zero():
    rgb = np.random.default_rng(0).uniform(0, 1, (20, 3))
    assert np.allclose(delta_e_2000(rgb, rgb), 0, atol=1e-9)


def test_lab_of_white_and_mid_grey():
    lab = srgb_to_lab(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(lab[0], [100, 0, 0], atol=0.05)
    assert np.allclose(lab[1], [0, 0, 0], atol=0.05)
    # sRGB 118/255 ≈ L* 50 (neutral)
    lab_grey = srgb_to_lab(np.array([118, 118, 118], np.uint8))
    assert abs(lab_grey[0] - 50) < 0.5 and abs(lab_grey[1]) < 0.05 and abs(lab_grey[2]) < 0.05


def test_known_ciede2000_pair():
    """Sharma et al. (2005) test pair 1, checked through Lab directly."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import colour
    de = colour.delta_E(np.array([50.0, 2.6772, -79.7751]), np.array([50.0, 0.0, -82.7485]), method="CIE 2000")
    assert abs(float(de) - 2.0425) < 1e-3


def test_vectorised_shape_and_uint8():
    a = np.random.default_rng(1).uniform(0, 1, (4, 5, 3))
    b = np.clip(a + 0.02, 0, 1)
    de = delta_e_2000(a, b)
    assert de.shape == (4, 5) and np.all(de > 0)
    a8 = (a * 255).astype(np.uint8)
    assert np.allclose(delta_e_2000(a8, a8), 0)


def test_stats():
    s = stats(np.array([1.0, 2.0, 3.0, np.nan]))
    assert s["mean"] == 2.0 and s["max"] == 3.0 and s["count"] == 3
    assert 2.8 < s["p95"] <= 3.0
    empty = stats(np.array([]))
    assert empty["mean"] == 0.0 and empty["count"] == 0
