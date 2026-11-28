"""Identification codes drawn on every pattern (ARCHITECTURE.md §4).

Each pattern carries its id as an ArUco marker (`patterns.codes.dictionary`) in both slots of
`layout.code_slots`, each surrounded by a white quiet zone (`layout.reserved_rects`).
Pixel convention (OpenCV): a marker with corners (x0 - 0.5, y0 - 0.5) is drawn in the slice
image[y0:y0+side, x0:x0+side].
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence

import cv2
import numpy as np

from studio.contracts import Config
from studio.image_io import to_uint8
from studio.patterns import layout


def dictionary_size(name: str) -> int:
    """Number of markers in the ArUco dictionary `name`."""
    return int(layout.dictionary(name).bytesList.shape[0])


@lru_cache(maxsize=512)
def _marker_image(dictionary_name: str, marker_id: int, side: int) -> np.ndarray:
    """Grey-level ArUco marker (side x side pixels, one-module black border). Read-only, cached."""
    img = cv2.aruco.generateImageMarker(layout.dictionary(dictionary_name), int(marker_id), int(side), borderBits=1)
    img.setflags(write=False)
    return img


def marker_slice(corners_px: Sequence[Sequence[float]]) -> tuple[int, int, int]:
    """(x0, y0, side) of the numpy slice covered by a square marker with the given outer corners."""
    p = np.asarray(corners_px, dtype=np.float64).reshape(-1, 2)
    x0 = int(round(p[:, 0].min() + 0.5))
    y0 = int(round(p[:, 1].min() + 0.5))
    side = int(round(p[:, 0].max() - p[:, 0].min()))
    return x0, y0, side


def draw_marker(image: np.ndarray, dictionary_name: str, marker_id: int,
                corners_px: Sequence[Sequence[float]]) -> None:
    """Draw marker `marker_id` in place, into the slice described by its outer corners."""
    x0, y0, side = marker_slice(corners_px)
    m = _marker_image(dictionary_name, int(marker_id), side)
    image[y0:y0 + side, x0:x0 + side] = m[..., None] if image.ndim == 3 else m


def add_code(image: np.ndarray, id: int, cfg: Config) -> np.ndarray:
    """Paint every reserved rectangle white, then draw code `id` in both code slots.

    Modifies `image` (RGB uint8, TV resolution) in place and returns it.
    """
    name = cfg.patterns.codes.dictionary
    n = dictionary_size(name)
    if not 0 <= int(id) < n:
        raise ValueError(f"Code id {id} outside dictionary {name} (0..{n - 1})")
    W, H = cfg.hardware.tv.resolution_px
    if image.shape[:2] != (H, W):
        raise ValueError(f"Image of shape {image.shape[:2]} is not at the TV resolution {(H, W)}")
    for (x0, y0, x1, y1) in layout.reserved_rects(cfg):
        image[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 255
    for slot in layout.code_slots(cfg):
        draw_marker(image, name, int(id), slot.corners_px)
    return image


@lru_cache(maxsize=8)
def _detector(dictionary_name: str) -> cv2.aruco.ArucoDetector:
    return cv2.aruco.ArucoDetector(layout.dictionary(dictionary_name), cv2.aruco.DetectorParameters())


def _gray_uint8(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = to_uint8(img)
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def read_code_ids(camera_image: np.ndarray, cfg: Config) -> list[int]:
    """Every code id detected in an RGB (or grey) camera image, one entry per detected marker."""
    _, ids, _ = _detector(cfg.patterns.codes.dictionary).detectMarkers(_gray_uint8(camera_image))
    return [] if ids is None else [int(i) for i in np.asarray(ids).reshape(-1)]


def read_code(camera_image: np.ndarray, cfg: Config) -> Optional[int]:
    """Id of the visible pattern; None when no code is read or when the codes read disagree.

    One readable code is enough (the other one may be hidden or blurred).
    """
    ids = set(read_code_ids(camera_image, cfg))
    return ids.pop() if len(ids) == 1 else None
