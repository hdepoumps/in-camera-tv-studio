"""Storage round trip (timestamped folder + latest.json, arrays, lens calibration)."""
from __future__ import annotations

import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import Calibration, CameraModel, Criterion, NoiseModel
from studio.orchestrator.storage import Storage, noise_from_dict, noise_to_dict, write_cube_local


@pytest.fixture
def cfg(tmp_path):
    return load_config(use_local=False, overrides={"root": str(tmp_path),
                                                   "session": {"calibrations_folder": "calib"}})


def _camera() -> CameraModel:
    return CameraModel(width=60, height=100, K=[[100, 0, 29.5], [0, 100, 49.5], [0, 0, 1]], source="estimate")


def test_round_trip(cfg, tmp_path):
    st = Storage(cfg)
    lut = np.random.default_rng(0).random((5, 5, 5, 3)).astype(np.float32)
    gain = np.ones((100, 60), np.float32)
    mask = np.zeros((100, 60), np.float32)
    mask[:20] = 1
    calib = Calibration(date="2026-01-01T00:00:00", camera=_camera(), delta_e={"mean": 1.2},
                        criteria=[Criterion(name="geometry", ok=True, value=0.3, threshold=2.0)], ready=True)
    folder = st.save(calib, {"lut": lut, "gain": gain, "mask": mask})
    assert folder.parent == tmp_path / "calib"
    assert (folder / "calibration.json").exists()
    assert (tmp_path / "calib" / "latest.json").exists()
    latest = st.load_latest()
    assert latest is not None and latest.ready and latest.delta_e["mean"] == 1.2
    for key in ("lut_npy", "lut_cube", "gain_npy", "mask_npy", "mask_png"):
        assert key in latest.files and not latest.files[key].startswith("/")
        assert st.file_path(latest, key).exists()
    arrays = st.load_arrays(latest)
    np.testing.assert_allclose(arrays["lut"], lut)
    np.testing.assert_allclose(arrays["mask"], mask)
    # the timestamped copy resolves the same relative paths
    again = st.load(folder)
    assert again.files == latest.files


def test_two_saves_same_second(cfg):
    st = Storage(cfg)
    calib = Calibration(date="d", camera=_camera())
    a, b = st.save(calib), st.save(calib)
    assert a != b and a.exists() and b.exists()


def test_camera_real_and_simulation_separate(cfg):
    st = Storage(cfg)
    assert st.load_camera("real") is None
    st.save_camera(_camera().model_copy(update={"source": "charuco", "rms_px": 0.4}), "simulation")
    assert st.load_camera("real") is None
    cam = st.load_camera("simulation")
    assert cam.source == "charuco" and cam.rms_px == 0.4


def test_noise_dict_round_trip():
    m = NoiseModel(levels=np.linspace(0, 1, 4), sigma_rgb=np.full((4, 3), 0.01), correlation_px=0.7)
    back = noise_from_dict(noise_to_dict(m))
    np.testing.assert_allclose(back.sigma_rgb, m.sigma_rgb)
    assert back.correlation_px == 0.7
    assert noise_from_dict({}) is None


def test_cube_order(tmp_path):
    n = 2
    lut = np.zeros((n, n, n, 3))
    for r in range(n):
        for g in range(n):
            for b in range(n):
                lut[r, g, b] = (r, g, b)
    p = tmp_path / "x.cube"
    write_cube_local(p, lut)
    rows = [line for line in p.read_text().splitlines() if line and line[0].isdigit()]
    assert rows[0] == "0.000000 0.000000 0.000000"
    assert rows[1] == "1.000000 0.000000 0.000000"   # R varies fastest
