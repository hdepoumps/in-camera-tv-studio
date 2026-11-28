"""Insta360 X5 light probe: retrieving the exposure brackets (AEB).

Two modes:
- "folder": the presenter (or the Insta360 app) exports the EQUIRECTANGULAR brackets (stitched JPEGs, or DNGs) into a
  folder; the exposure time is read from EXIF (ExposureTime, Pillow) and photos are grouped into bursts by capture
  time (DateTimeOriginal + SubsecTimeOriginal, else the file modification time).
- "sdk": direct control through the Insta360 CameraSDK (C++). Not available: see `SDK_MESSAGE`.

This module does not import cv2 or colour: the laptop relay uses it to watch the export folder.
"""
from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

from studio.lighting import lighting_settings

TAG_EXIF_IFD = 0x8769
TAG_EXPOSURE_TIME = 33434
TAG_DATETIME_ORIGINAL = 36867
TAG_SUBSEC_ORIGINAL = 37521
TAG_DATETIME = 306

SDK_MESSAGE = (
    "The Insta360 X5 'sdk' mode is not available: the Insta360 CameraSDK (C++) requires access to the Insta360 "
    "developer program. Expected bridge: an executable `insta360_capture` (C++, linked against the CameraSDK) "
    "called as `insta360_capture --bracket N --out FOLDER`, which triggers an AEB burst of N exposures, exports the "
    "stitched equirectangular images (JPEG or DNG, with EXIF ExposureTime filled in) into FOLDER, then exits "
    "(exit code 0 on success). Until then, use the 'folder' mode: export the brackets from the Insta360 app into a "
    "watched folder."
)

Burst = tuple[list[Path], list[float]]


def _rational(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        if isinstance(v, tuple) and len(v) == 2:
            return float(v[0]) / float(v[1]) if float(v[1]) else None
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _timestamp(text: Any, subsec: Any) -> Optional[float]:
    if not text:
        return None
    try:
        dt = datetime.strptime(str(text).strip("\x00 ").strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    t = dt.timestamp()
    if subsec:
        digits = "".join(c for c in str(subsec) if c.isdigit())
        if digits:
            t += float("0." + digits)
    return t


def read_exif(path: str | Path) -> tuple[Optional[float], Optional[float]]:
    """(exposure time in s, capture time in s since the epoch) of a photo; None when missing or unreadable."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            exif = im.getexif()
    except Exception:
        return None, None
    sub = exif.get_ifd(TAG_EXIF_IFD) if exif else {}
    exposure = _rational(sub.get(TAG_EXPOSURE_TIME, exif.get(TAG_EXPOSURE_TIME)))
    taken = _timestamp(sub.get(TAG_DATETIME_ORIGINAL) or exif.get(TAG_DATETIME), sub.get(TAG_SUBSEC_ORIGINAL))
    return exposure, taken


def bracket_files(folder: str | Path, cfg: Any = None) -> list[Path]:
    """Files of the folder whose extension is a bracket extension (sorted by name)."""
    extensions = {e.lower() for e in lighting_settings(cfg).bracket_extensions}
    return sorted(f for f in Path(folder).iterdir() if f.is_file() and f.suffix.lower() in extensions)


def group_bursts(files: list[Path] | list[str], cfg: Any = None) -> list[Burst]:
    """Group photos into bursts (capture times at most `burst_gap_s` apart); keep those with at least
    `min_brackets` distinct exposures, oldest first. Photos without a readable ExposureTime are skipped (warning)."""
    p = lighting_settings(cfg)
    photos = []
    for f in map(Path, files):
        exposure, taken = read_exif(f)
        if exposure is None or exposure <= 0:
            warnings.warn(f"Photo skipped (no readable ExposureTime): {f.name}", RuntimeWarning, stacklevel=2)
            continue
        photos.append((taken if taken is not None else f.stat().st_mtime, f.name, f, exposure))
    photos.sort(key=lambda x: (x[0], x[1]))
    groups: list[list[tuple]] = []
    for ph in photos:
        if groups and ph[0] - groups[-1][-1][0] <= p.burst_gap_s:
            groups[-1].append(ph)
        else:
            groups.append([ph])
    bursts: list[Burst] = []
    for g in groups:
        if len({round(x[3], 9) for x in g}) >= p.min_brackets:
            bursts.append(([x[2] for x in g], [float(x[3]) for x in g]))
    return bursts


def list_bursts(folder: str | Path, cfg: Any = None) -> list[Burst]:
    """Every usable burst of the folder, oldest first: [(paths, times_s)]."""
    return group_bursts(bracket_files(folder, cfg), cfg)


def read_bracket_folder(folder: str | Path, cfg: Any = None) -> Burst:
    """Paths and exposure times (s) of the LATEST usable burst of the folder."""
    bursts = list_bursts(folder, cfg)
    if not bursts:
        p = lighting_settings(cfg)
        raise FileNotFoundError(f"No burst with at least {p.min_brackets} distinct exposures in {folder}")
    return bursts[-1]


class Insta360Probe:
    """Access to the X5 probe. `capture()` returns (paths, times_s) of one bracket burst."""

    def __init__(self, mode: Literal["folder", "sdk"] = "folder", cfg: Any = None,
                 folder: Optional[str | Path] = None):
        if mode not in ("folder", "sdk"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.cfg = cfg
        self.folder = Path(folder) if folder else None

    def read_bracket_folder(self, folder: Optional[str | Path] = None) -> Burst:
        d = Path(folder) if folder else self.folder
        if d is None:
            raise ValueError("No bracket folder given")
        return read_bracket_folder(d, self.cfg)

    def capture(self, n_brackets: Optional[int] = None, folder: Optional[str | Path] = None) -> Burst:
        """Folder mode: the latest burst of the folder (`n_brackets` is ignored). SDK mode: NotImplementedError."""
        if self.mode == "sdk":
            raise NotImplementedError(SDK_MESSAGE)
        return self.read_bracket_folder(folder)
