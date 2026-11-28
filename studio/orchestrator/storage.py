"""Calibration storage (ARCHITECTURE.md §8).

Layout under `session.calibrations_folder`:
    <YYYYMMDD-HHMMSS>/calibration.json     timestamped calibration
    <YYYYMMDD-HHMMSS>/lut.npy, lut.cube…   large arrays (.npy, .cube, .png)
    latest.json                            copy of the latest calibration
    camera.json                            lens (ChArUco) calibration (camera_simulation.json in simulation)

Paths in `Calibration.files` are relative to the calibrations folder (the parent of every JSON above except the
timestamped one, whose files are its siblings), so they resolve the same way from `latest.json` and from the
timestamped copy. Always resolve them through `Storage.file_path()`.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from studio.config import project_path
from studio.contracts import Calibration, CameraModel, Config, NoiseModel
from studio.image_io import read_image, to_uint8, write_image

LATEST_NAME = "latest.json"
CALIBRATION_NAME = "calibration.json"
IMAGE_KEYS = ("mask", "plate", "reference", "tv_mask")   # arrays also written as .png previews


def write_cube_local(path: Path, lut: np.ndarray, title: str = "Virtual studio") -> None:
    """Write a (N, N, N, 3) LUT indexed [r, g, b] as a .cube file (R varies fastest)."""
    n = lut.shape[0]
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {n}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    for b in range(n):
        for g in range(n):
            for r in range(n):
                v = lut[r, g, b]
                lines.append(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_cube(path: Path, lut: np.ndarray) -> None:
    try:
        from studio.color.lut import write_cube  # lazy: module of another agent
    except ImportError:
        write_cube_local(path, lut)
        return
    write_cube(path, lut)


def noise_to_dict(model: NoiseModel) -> dict[str, Any]:
    return {"levels": np.asarray(model.levels, dtype=float).tolist(),
            "sigma_rgb": np.asarray(model.sigma_rgb, dtype=float).tolist(),
            "correlation_px": float(model.correlation_px)}


def noise_from_dict(d: Optional[dict[str, Any]]) -> Optional[NoiseModel]:
    if not d or "levels" not in d:
        return None
    return NoiseModel(levels=np.asarray(d["levels"], dtype=np.float64),
                      sigma_rgb=np.asarray(d["sigma_rgb"], dtype=np.float64),
                      correlation_px=float(d.get("correlation_px", 0.0)))


class Storage:
    """Saves and loads calibrations and the lens calibration."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.folder = project_path(cfg, cfg.session.calibrations_folder)

    # -- full calibration ---------------------------------------------------
    def _free_stamp(self) -> str:
        base = datetime.now().strftime("%Y%m%d-%H%M%S")
        name, i = base, 1
        while (self.folder / name).exists():
            name = f"{base}-{i}"   # two saves within the same second
            i += 1
        return name

    def save(self, calibration: Calibration, arrays: Optional[dict[str, Any]] = None) -> Path:
        """Write the calibration and its arrays into a new timestamped folder; update latest.json.

        Returns the timestamped folder. Known keys of `arrays`: "lut" (.npy + .cube), "mask", "plate", "reference",
        "tv_mask" (.npy + .png); any other key gives `<key>.npy` (files["<key>_npy"]).
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp = self._free_stamp()
        sub = self.folder / stamp
        sub.mkdir(parents=True)
        files = dict(calibration.files)
        for key, value in (arrays or {}).items():
            if value is None:
                continue
            arr = np.asarray(value)
            np.save(sub / f"{key}.npy", arr)
            files[f"{key}_npy"] = f"{stamp}/{key}.npy"
            if key == "lut":
                _write_cube(sub / "lut.cube", arr.astype(np.float64))
                files["lut_cube"] = f"{stamp}/lut.cube"
            elif key in IMAGE_KEYS:
                img = arr if arr.dtype == np.uint8 else to_uint8(np.clip(arr.astype(np.float32), 0.0, 1.0))
                write_image(sub / f"{key}.png", img)
                files[f"{key}_png"] = f"{stamp}/{key}.png"
        calib = calibration.model_copy(update={"files": files})
        text = calib.model_dump_json(indent=2)
        (sub / CALIBRATION_NAME).write_text(text, encoding="utf-8")
        (self.folder / LATEST_NAME).write_text(text, encoding="utf-8")
        return sub

    def load(self, path: str | Path) -> Calibration:
        """Load a calibration from a JSON file or a timestamped folder."""
        p = Path(path)
        if p.is_dir():
            p = p / CALIBRATION_NAME
        return Calibration.model_validate_json(p.read_text(encoding="utf-8"))

    def load_latest(self) -> Optional[Calibration]:
        p = self.folder / LATEST_NAME
        return self.load(p) if p.exists() else None

    def file_path(self, calibration: Calibration, key: str) -> Optional[Path]:
        rel = calibration.files.get(key)
        return (self.folder / rel) if rel else None

    def load_arrays(self, calibration: Calibration) -> dict[str, np.ndarray]:
        """Read back every `<key>_npy` of the calibration: {"lut": ..., "gain": ..., "mask": ...}."""
        out: dict[str, np.ndarray] = {}
        for key, rel in calibration.files.items():
            if key.endswith("_npy"):
                p = self.folder / rel
                if p.exists():
                    out[key[: -len("_npy")]] = np.load(p)
        if "mask" not in out and "mask_png" in calibration.files:
            p = self.folder / calibration.files["mask_png"]
            if p.exists():
                out["mask"] = read_image(p)[..., 0].astype(np.float32) / 255.0
        return out

    def delete(self, folder: str | Path) -> None:
        """Delete one timestamped calibration folder (latest.json is left untouched)."""
        shutil.rmtree(Path(folder), ignore_errors=True)

    # -- lens (ChArUco) -----------------------------------------------------
    def _camera_path(self, mode: str) -> Path:
        return self.folder / ("camera_simulation.json" if mode == "simulation" else "camera.json")

    def save_camera(self, camera: CameraModel, mode: str = "real") -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        p = self._camera_path(mode)
        p.write_text(camera.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load_camera(self, mode: str = "real") -> Optional[CameraModel]:
        p = self._camera_path(mode)
        if not p.exists():
            return None
        return CameraModel.model_validate(json.loads(p.read_text(encoding="utf-8")))
