"""Reading the brackets exported by the Insta360 X5 (EXIF ExposureTime, grouping by burst)."""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import pytest
from PIL import ExifTags, Image, TiffImagePlugin

from studio.config import load_config
from studio.image_io import linear_to_srgb, to_uint8
from studio.lighting.hdr import merge_brackets
from studio.lighting.insta360 import Insta360Probe, list_bursts, read_bracket_folder, read_exif


def _fraction(t):
    return (1, int(round(1 / t))) if t < 1 else (int(round(t)), 1)


def exif_jpeg(path, image, exposure_s, taken=None, subsec=None):
    ex = Image.Exif()
    ifd = ex.get_ifd(ExifTags.IFD.Exif)
    if exposure_s is not None:
        ifd[ExifTags.Base.ExposureTime] = TiffImagePlugin.IFDRational(*_fraction(exposure_s))
    if taken:
        ifd[ExifTags.Base.DateTimeOriginal] = taken
    if subsec:
        ifd[ExifTags.Base.SubsecTimeOriginal] = subsec
    Image.fromarray(image).save(path, exif=ex, quality=95)


def test_read_exif(tmp_path):
    p = tmp_path / "a.jpg"
    exif_jpeg(p, np.zeros((8, 16, 3), np.uint8), 1 / 250, "2026:11:27 10:00:01", "50")
    t, d = read_exif(p)
    assert t == pytest.approx(0.004)
    assert d is not None and (d % 1) == pytest.approx(0.5, abs=1e-3)
    assert read_exif(tmp_path / "missing.jpg") == (None, None)


def test_grouping_by_burst(tmp_path):
    img = np.full((8, 16, 3), 128, np.uint8)
    for i, t in enumerate([1 / 500, 1 / 125, 1 / 30]):
        exif_jpeg(tmp_path / f"r1_{i}.jpg", img, t, f"2026:11:27 10:00:0{i}")
    for i, t in enumerate([1 / 1000, 1 / 250, 1 / 60, 1 / 15, 1 / 4]):
        exif_jpeg(tmp_path / f"r2_{i}.jpg", img, t, f"2026:11:27 10:05:0{i}")
    exif_jpeg(tmp_path / "single.jpg", img, 1 / 60, "2026:11:27 11:00:00")    # incomplete burst
    exif_jpeg(tmp_path / "no_exif.jpg", img, None)
    (tmp_path / "notes.txt").write_text("x")
    with pytest.warns(RuntimeWarning, match="no_exif"):
        bursts = list_bursts(tmp_path)
    assert [len(b[0]) for b in bursts] == [3, 5]
    with pytest.warns(RuntimeWarning):
        paths, times = read_bracket_folder(tmp_path)
    assert [p.name for p in paths] == [f"r2_{i}.jpg" for i in range(5)]
    assert times == pytest.approx([1 / 1000, 1 / 250, 1 / 60, 1 / 15, 1 / 4])


def test_file_time_when_no_exif_date(tmp_path):
    img = np.full((8, 16, 3), 128, np.uint8)
    now = time.time()
    for i, t in enumerate([1 / 500, 1 / 125, 1 / 30]):
        p = tmp_path / f"b{i}.jpg"
        exif_jpeg(p, img, t)
        os.utime(p, (now + i, now + i))
    assert len(list_bursts(tmp_path)[0][0]) == 3


def test_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_bracket_folder(tmp_path)


def test_probe_modes():
    with pytest.raises(NotImplementedError, match="insta360_capture --bracket"):
        Insta360Probe("sdk").capture()
    with pytest.raises(ValueError):
        Insta360Probe("wifi")
    with pytest.raises(ValueError):
        Insta360Probe("folder").capture()


def test_folder_to_hdr_end_to_end(tmp_path):
    """Exported JPEG brackets -> EXIF reading -> merge: the radiance ratio is recovered."""
    H, W = 96, 128
    rng = np.random.default_rng(3)
    L = np.exp(rng.uniform(np.log(0.05), np.log(10), (H // 8, W // 8, 1))).astype(np.float32)
    L = np.repeat(cv2.resize(L, (W, H), interpolation=cv2.INTER_LINEAR)[..., None], 3, axis=2)
    L[10:40, 10:40] = 4.0
    L[50:80, 70:110] = 0.4
    times = [1 / 500, 1 / 125, 1 / 30, 1 / 8, 1 / 2]
    for i, t in enumerate(times):
        exif_jpeg(tmp_path / f"x{i}.jpg", to_uint8(linear_to_srgb(np.clip(L * t * 4, 0, 1))), t,
                  f"2026:11:27 12:00:0{i}")
    probe = Insta360Probe("folder", load_config(use_local=False), tmp_path)
    paths, tt = probe.capture()
    assert tt == pytest.approx(times)
    hdr = merge_brackets(paths, tt)
    lum = hdr @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    assert lum[10:40, 10:40].mean() / lum[50:80, 70:110].mean() == pytest.approx(10, rel=0.10)
