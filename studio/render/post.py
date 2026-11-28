"""Layered depth-of-field blur (post-processing of renders).

Method (in linear light):
1. per-pixel blur diameter b = blur_px_for_depth(depth); σ = b / DIAMETER_TO_SIGMA with DIAMETER_TO_SIGMA = 4
   (the Gaussian with the same second moment as a uniform disc of diameter b: σ = r/2 = b/4). Callers that know
   the sigma they want (the calibrated `studio.geometry.optics.BlurModel`) pass σ × DIAMETER_TO_SIGMA;
2. split into `render.blur_layers` depth layers, boundaries placed so that each layer covers an equal share of the
   total variation of b (more layers where the blur changes quickly);
3. back to front, for layer k (mask m_k, blur G_k with the layer's mean σ), on premultiplied colour + alpha:
     colour C_k = (G(c·m_k) + e·out) / (G(m_k) + e), e = ε·(1 − G(m_k))
                  (normalised convolution: the layer is extended under nearer objects without borrowing their
                   colour; where it has no information at all, the already composed output is kept)
     alpha  A_k = G(m_k ∪ nearer layers)        (the layer also covers the area hidden in front of it)
     out = out·(1 − A_k) + C_k·A_k
   A sharp object in front of a blurred background therefore does not bleed into it (no light or dark halo), and a
   blurred object in front of a sharp background spreads over it with its own alpha.
Large σ are computed at reduced resolution (integer factor, padded to land exactly on the grid) then upscaled.
"""
from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np

from studio.contracts import Config
from studio.image_io import linear_to_srgb, srgb_to_linear

DIAMETER_TO_SIGMA = 4.0     # σ = diameter / 4 (second moment of a uniform disc)
SIGMA_MIN = 0.25            # below this: no blur (Gaussian is almost a Dirac)
SIGMA_PER_REDUCTION = 4.0   # above this, blur computed at a resolution reduced by floor(σ / 4)
FILL_EPSILON = 1e-3         # weight of the already composed output where the layer has no information


def _diameters(fn: Callable, depth: np.ndarray) -> np.ndarray:
    try:
        b = np.asarray(fn(depth), dtype=np.float32)
        if b.shape != depth.shape:
            b = np.broadcast_to(b, depth.shape).astype(np.float32)
    except (TypeError, ValueError):
        b = np.vectorize(lambda z: float(fn(float(z))), otypes=[np.float32])(depth)
    return np.nan_to_num(np.maximum(b, 0.0), nan=0.0, posinf=0.0)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur (replicated borders); reduced resolution for large σ."""
    if sigma < SIGMA_MIN:
        return img.copy()
    r = int(sigma // SIGMA_PER_REDUCTION)
    if r <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    H, W = img.shape[:2]
    Hp, Wp = math.ceil(H / r) * r, math.ceil(W / r) * r
    padded = cv2.copyMakeBorder(img, 0, Hp - H, 0, Wp - W, cv2.BORDER_REPLICATE)
    small = cv2.resize(padded, (Wp // r, Hp // r), interpolation=cv2.INTER_AREA)
    # Averaging over r×r pixels already adds a variance of (r² − 1)/12 full-resolution pixels.
    sig_r = math.sqrt(max(sigma ** 2 - (r * r - 1) / 12.0, (0.5 * r) ** 2)) / r
    small = cv2.GaussianBlur(small, (0, 0), sig_r, borderType=cv2.BORDER_REPLICATE)
    big = cv2.resize(small, (Wp, Hp), interpolation=cv2.INTER_LINEAR)
    if big.ndim == 2 and img.ndim == 3:
        big = big[..., None]
    return big[:H, :W]


def _boundaries(depth: np.ndarray, b: np.ndarray, n_layers: int) -> np.ndarray:
    """Sorted depth boundaries splitting the total variation of b into equal shares."""
    step = max(1, int(math.sqrt(depth.size / 250_000)))
    z_s = depth[::step, ::step].ravel()
    b_s = b[::step, ::step].ravel()
    z, first = np.unique(z_s, return_index=True)    # sorted; b is a function of z
    if z.size < 2 or n_layers < 2:
        return np.empty(0, dtype=np.float32)
    bz = b_s[first].astype(np.float64)
    cum = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(bz)))])
    if cum[-1] <= SIGMA_MIN * DIAMETER_TO_SIGMA * 0.5:
        return np.empty(0, dtype=np.float32)
    targets = np.linspace(0, cum[-1], n_layers + 1)[1:-1]
    idx = np.clip(np.searchsorted(cum, targets), 1, z.size - 1)
    # Boundary halfway between two successive depths: never cuts a constant-depth plane.
    return np.unique(((z[idx - 1] + z[idx]) / 2).astype(np.float32))


def apply_depth_blur(rgb: np.ndarray, depth: np.ndarray,
                     blur_px_for_depth: Callable[[np.ndarray], np.ndarray], cfg: Config) -> np.ndarray:
    """Depth blur. Input and output: RGB float32 (H, W, 3) encoded sRGB; the blur is computed in linear light.

    `blur_px_for_depth(depth)` returns the blur DIAMETER in pixels of this image (it should accept an array;
    otherwise it is called value by value).
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    depth = np.asarray(depth, dtype=np.float32)
    b = _diameters(blur_px_for_depth, depth)
    if float(b.max(initial=0.0)) / DIAMETER_TO_SIGMA < SIGMA_MIN:
        return rgb.copy()
    lin = srgb_to_linear(rgb)
    edges = _boundaries(depth, b, int(cfg.render.blur_layers))
    layer = np.searchsorted(edges, depth, side="right").astype(np.int32)   # 0 = nearest
    n = int(edges.size) + 1
    counts = np.bincount(layer.ravel(), minlength=n)
    sums_b = np.bincount(layer.ravel(), weights=b.ravel(), minlength=n)

    out = None
    front = np.ones(depth.shape, dtype=np.float32)     # m_k ∪ nearer layers
    for k in range(n - 1, -1, -1):                      # back to front
        if counts[k] == 0:
            continue
        m = (layer == k).astype(np.float32)
        sigma = float(sums_b[k] / counts[k]) / DIAMETER_TO_SIGMA
        stack = np.concatenate([lin * m[..., None], m[..., None], front[..., None]], axis=2)
        g = gaussian_blur(stack, sigma)
        Gc, Gm, A = g[..., :3], g[..., 3:4], np.clip(g[..., 4:5], 0, 1)
        if out is None:
            mean = (lin * m[..., None]).reshape(-1, 3).sum(0) / max(1.0, float(m.sum()))
            out = np.broadcast_to(mean.astype(np.float32), lin.shape).copy()
        e = FILL_EPSILON * (1.0 - np.clip(Gm, 0, 1))   # zero where the layer is complete: no bias
        Ck = (Gc + e * out) / (Gm + e + 1e-12)
        out = out * (1 - A) + Ck * A
        front = front - m
    return linear_to_srgb(out)
