"""Helpers shared by the analyses (image conversion, masks, masked blur, ROI)."""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np


def as_float(img: Any) -> np.ndarray:
    """float32 image in [0, 1] (a Frame, which has `.image`, is accepted)."""
    im = np.asarray(getattr(img, "image", img))
    if im.dtype == np.uint8:
        return im.astype(np.float32) / 255.0
    if im.dtype == np.uint16:
        return im.astype(np.float32) / 65535.0
    return im.astype(np.float32)


def mean_image(images: Any) -> np.ndarray:
    """One image or Frame, or the mean of a list of them."""
    if isinstance(images, (list, tuple)):
        acc = None
        for im in images:
            f = as_float(im).astype(np.float64)
            acc = f if acc is None else acc + f
        if acc is None:
            raise ValueError("empty image list")
        return (acc / len(images)).astype(np.float32)
    return as_float(images)


def level(img: np.ndarray) -> np.ndarray:
    """Per-pixel level (H, W): mean of the channels (encoded or linear depending on the input)."""
    return img.mean(axis=2).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)


def bool_mask(mask: Optional[Any], shape: tuple[int, int]) -> np.ndarray:
    """(H, W) bool mask; None = the whole image; float masks are thresholded at 0.5."""
    if mask is None:
        return np.ones(shape, dtype=bool)
    m = np.asarray(mask)
    m = (m > 0.5) if m.dtype != bool else m
    if m.shape != shape:
        raise ValueError(f"mask of shape {m.shape}, expected {shape}")
    return m


def masked_blur(img: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised Gaussian blur (normalised convolution): only pixels inside the mask contribute."""
    if sigma <= 0:
        return img.astype(np.float32)
    mf = m.astype(np.float32)
    num = cv2.GaussianBlur(img.astype(np.float32) * mf, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    den = cv2.GaussianBlur(mf, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)


def erode(m: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(m.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def roi_mask(roi: Any, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) mask from a ROI: None (whole image), an (H, W) mask, or a rectangle (x, y, width, height)."""
    H, W = shape
    if roi is None:
        return np.ones(shape, dtype=bool)
    a = np.asarray(roi)
    if a.ndim == 2 and a.shape == (H, W):
        return bool_mask(a, shape)
    x, y, w, h = (int(round(float(v))) for v in a.reshape(-1)[:4])
    m = np.zeros(shape, dtype=bool)
    m[max(y, 0):min(y + h, H), max(x, 0):min(x + w, W)] = True
    return m
