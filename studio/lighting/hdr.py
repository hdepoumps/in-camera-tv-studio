"""Merge exposure brackets (AEB) into a linear HDRI and write it as Radiance .hdr (or .exr).

- Input: RGB uint8 images (JPEGs exported by the Insta360) or paths; exposure times in seconds.
- Alignment: `cv2.AlignMTB`. On the installed OpenCV (5.1), `AlignMTB.process(src, dst)` does not fill `dst` from
  Python, so `calculateShift` + `shiftMat` are used on our own grey images (reference = median exposure, like
  `process`).
- Response and merge: `cv2.createCalibrateDebevec` + `cv2.createMergeDebevec`. OpenCV processes the three channels
  independently: RGB in gives RGB out (no BGR conversion is needed here; the only conversions live in
  `studio.image_io`).
- 16-bit or float inputs (DNG developed to linear TIFF, etc.) are assumed LINEAR: direct weighted merge
  (Debevec only accepts 8-bit images).
- Output: float32 (H, W, 3) linear RGB, relative scale (radiance up to a constant factor).
"""
from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from studio.image_io import read_image, write_image


def _load(images_or_paths: Sequence[np.ndarray | str | Path]) -> list[np.ndarray]:
    out = []
    for x in images_or_paths:
        img = read_image(x) if isinstance(x, (str, Path)) else np.asarray(x)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected an RGB image, got shape {img.shape}")
        out.append(np.ascontiguousarray(img))
    if len(out) < 2:
        raise ValueError("An HDR merge needs at least two exposures")
    shapes = {i.shape for i in out}
    if len(shapes) != 1:
        raise ValueError(f"Brackets do not all have the same size: {shapes}")
    dtypes = {i.dtype for i in out}
    if len(dtypes) != 1:
        raise ValueError(f"Brackets do not all have the same type: {dtypes}")
    return out


def auto_max_bits(shape: tuple[int, ...], min_level_px: int = 16, cap: int = 6) -> int:
    """Pyramid depth for AlignMTB: the coarsest level keeps at least `min_level_px` pixels on its short side."""
    side = min(shape[0], shape[1])
    return int(max(1, min(cap, math.floor(math.log2(max(side, 2) / min_level_px)))))


def _gray8(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        x = img.astype(np.float32)
        x = x / max(float(x.max()), 1e-12)
        img = np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def align(images: list[np.ndarray], max_bits: Optional[int] = None
          ) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Align images sorted by exposure on the median exposure (AlignMTB).

    Each image is compared with its already aligned neighbour (closer in brightness than the pivot) and the shifts
    accumulate. An image whose median falls in MTB's exclusion range (almost black or almost saturated) carries no
    alignment information: it takes its neighbour's shift.
    Returns (aligned images, applied (dx, dy) shifts).
    """
    mb = max_bits if max_bits is not None else auto_max_bits(images[0].shape)
    mtb = cv2.createAlignMTB(mb)
    exclusion = int(mtb.getExcludeRange())
    grays = [_gray8(i) for i in images]
    usable = [exclusion < float(np.median(g)) < 255 - exclusion for g in grays]
    pivot = len(images) // 2
    shifts: list[tuple[int, int]] = [(0, 0)] * len(images)
    for direction in (-1, 1):
        ref = pivot
        i = pivot + direction
        while 0 <= i < len(images):
            d_ref = shifts[ref]
            if usable[i] and usable[ref]:
                g_ref = grays[ref] if d_ref == (0, 0) else mtb.shiftMat(grays[ref], d_ref)
                d = tuple(int(v) for v in mtb.calculateShift(g_ref, grays[i]))
                ref = i
            else:
                d = d_ref
            shifts[i] = d
            i += direction
    out = [img if d == (0, 0) else mtb.shiftMat(img, d) for img, d in zip(images, shifts)]
    return out, shifts


def _linear_merge(images: list[np.ndarray], times: np.ndarray) -> np.ndarray:
    """Merge of linear images: hat-weighted mean of I / t, saturated and black pixels excluded."""
    top = 65535.0 if images[0].dtype == np.uint16 else max(float(max(i.max() for i in images)), 1e-12)
    num = np.zeros(images[0].shape, np.float64)
    den = np.zeros(images[0].shape, np.float64)
    for img, t in zip(images, times):
        x = img.astype(np.float64) / top
        w = np.clip(1.0 - np.abs(2.0 * x - 1.0), 0.0, None)   # hat: 0 at both ends
        num += w * x / t
        den += w
    no_weight = den <= 0
    if np.any(no_weight):   # saturated or black everywhere: use the shortest exposure
        short = images[int(np.argmin(times))].astype(np.float64) / top / times.min()
        num[no_weight] = short[no_weight]
        den[no_weight] = 1.0
    return (num / den).astype(np.float32)


def merge_brackets(images_or_paths: Sequence[np.ndarray | str | Path], exposure_times_s: Sequence[float],
                   align_images: bool = True, max_bits: Optional[int] = None) -> np.ndarray:
    """Merge exposures into a float32 (H, W, 3) linear RGB HDRI (relative radiance)."""
    images = _load(images_or_paths)
    times = np.asarray(exposure_times_s, dtype=np.float32).reshape(-1)
    if times.size != len(images):
        raise ValueError(f"{len(images)} images but {times.size} exposure times")
    if np.any(times <= 0) or not np.all(np.isfinite(times)):
        raise ValueError(f"Invalid exposure times: {times.tolist()}")
    order = np.argsort(times, kind="stable")   # shortest to longest
    images = [images[i] for i in order]
    times = np.ascontiguousarray(times[order])
    if align_images:
        images, _ = align(images, max_bits)

    if images[0].dtype != np.uint8:
        hdr = _linear_merge(images, times)
    else:
        response = cv2.createCalibrateDebevec().process(images, times)
        hdr = cv2.createMergeDebevec().process(images, times, response)
    hdr = np.asarray(hdr, dtype=np.float32)
    finite = hdr[np.isfinite(hdr)]
    top = float(finite.max()) if finite.size else 0.0
    return np.nan_to_num(hdr, nan=0.0, posinf=top, neginf=0.0)


def exr_available() -> bool:
    """OpenCV's EXR writer is active only if OPENCV_IO_ENABLE_OPENEXR was set BEFORE cv2 was imported."""
    flag = os.environ.get("OPENCV_IO_ENABLE_OPENEXR", "").strip().lower() in ("1", "true", "on", "yes")
    return flag and bool(cv2.haveImageWriter(".exr"))


def write_hdr(path: str | Path, hdr: np.ndarray) -> Path:
    """Write a linear RGB HDRI as Radiance .hdr (or .exr when OpenEXR is active). Returns the path actually written.

    If `.exr` is requested without OpenEXR, the sibling `.hdr` is written and a RuntimeWarning reports it.
    Any other suffix is replaced by `.hdr`.
    """
    path = Path(path)
    img = np.ascontiguousarray(np.clip(np.nan_to_num(np.asarray(hdr, dtype=np.float32)), 0.0, None))
    suffix = path.suffix.lower()
    if suffix == ".exr":
        if exr_available():
            try:
                write_image(path, img)
                return path
            except (IOError, cv2.error) as exc:
                warnings.warn(f"Cannot write EXR ({exc}): falling back to .hdr", RuntimeWarning, stacklevel=2)
        else:
            warnings.warn("OpenEXR is not enabled (OPENCV_IO_ENABLE_OPENEXR): the HDRI is written as .hdr",
                          RuntimeWarning, stacklevel=2)
        path = path.with_suffix(".hdr")
    elif suffix != ".hdr":
        path = path.with_suffix(".hdr")
    write_image(path, img)
    return path
