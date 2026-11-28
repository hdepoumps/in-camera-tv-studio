"""Analysis of an equirectangular HDRI taken by the 360 probe (Insta360 X5) at the presenter's head position.

FIXED CONVENTION (TV frame: X to the right as seen from the camera, Y up, Z from the screen towards the camera)
- Equirectangular image of width W and height H. An image point is located by (u, v) measured FROM THE LEFT / TOP
  IMAGE EDGE (continuous coordinates); with the project's OpenCV pixel convention the centre of the pixel with
  index (i, j) is at u = i + 0.5, v = j + 0.5.
- Longitude  phi   = (u / W - 0.5) * 2*pi   in [-pi, pi]   (then phi -> -phi if `mirror`, then phi += azimuth offset)
- Elevation  theta = (0.5 - v / H) * pi     in [-pi/2, pi/2]
- Direction (TV frame, unit vector FROM the probe TO the seen point): d = (sin phi cos theta, sin theta,
  cos phi cos theta). The image centre (front lens of the X5) looks at the camera (+Z); the TV (behind the probe,
  -Z) is on the left/right wrap seam of the image (phi = +-180 deg).
- Handedness (`lighting.mirror`, default True): a standard panorama "seen from inside" (an Insta360 export, and
  Blender's equirectangular mapping) has the longitude growing towards the viewer's right; with the centre facing
  the camera (+Z, up +Y) that right is -X, so u increasing turns towards -X (`mirror` True). `mirror` False is the
  other handedness (u towards +X). Every TV light transport checks it (`tv_light.check_handedness`): the zones of
  the left of the TV (u small, X < 0) must light the head from -X.
- Solid angle of a pixel: dOmega = (2*pi / W) * (pi / H) * cos theta.
- `azimuth_deg` = atan2(d_x, d_z) (0 = towards the camera, positive towards +X); `elevation_deg` = asin(d_y).

Measurements
- Rec.709 luminance Y of the linear RGB. Sources = 8-connected components (joined across the phi = +-180 deg seam)
  of the pixels above the `source_percentile` percentile AND above `source_median_factor` x the median.
- Energy of a region = sum(Y * dOmega). Dominant direction = energy-weighted mean vector of the source directions
  (without sources: of the whole sphere). Directional fraction = (source energy / total energy)
  x (length of the source resultant / sum of their energies): 0 = diffuse, 1 = a single point source.
- CCT and Duv (colour-science, Ohno 2013): linear Rec.709 RGB -> XYZ -> xy -> CIE 1960 uv -> (CCT, Duv), on the
  solid-angle-weighted mean of the whole sphere (room light) and of each source.
- Ambient = solid-angle-weighted mean linear RGB outside the sources (diffuse part).
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Optional

import cv2
import numpy as np

from studio.contracts import Config, LightingAnalysis
from studio.image_io import srgb_to_linear, to_float
from studio.lighting import lighting_settings

Y_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)   # Rec.709 luminance (sRGB primaries)
CCT_RANGE_K = (1000.0, 100000.0)                                   # domain of the Ohno 2013 method


def equirect_directions(height: int, width: int, mirror: bool = True,
                        azimuth_offset_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel directions (H, W, 3) in the TV frame and solid angles (H, W) (convention at the top of the file)."""
    u = np.arange(width, dtype=np.float64) + 0.5
    v = np.arange(height, dtype=np.float64) + 0.5
    phi = (u / width - 0.5) * 2.0 * math.pi
    if mirror:
        phi = -phi
    phi = phi + math.radians(azimuth_offset_deg)
    theta = (0.5 - v / height) * math.pi
    ct = np.cos(theta)[:, None]
    d = np.stack([np.sin(phi)[None, :] * ct, np.repeat(np.sin(theta)[:, None], width, axis=1),
                  np.cos(phi)[None, :] * ct], axis=-1)
    d_omega = (2.0 * math.pi / width) * (math.pi / height) * np.repeat(ct, width, axis=1)
    return d, d_omega


def cct_duv(rgb_lin: np.ndarray | list[float]) -> tuple[float, float]:
    """(CCT in K, Duv) of a linear Rec.709 RGB colour (colour-science, Ohno 2013). Black -> neutral D65 white."""
    import colour   # local import: the relay does not need colour-science

    rgb = np.clip(np.nan_to_num(np.asarray(rgb_lin, dtype=np.float64).reshape(3)), 0.0, None)
    if rgb.sum() <= 0:
        rgb = np.ones(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xyz = colour.RGB_to_XYZ(rgb, "sRGB", apply_cctf_decoding=False)
        uv = colour.xy_to_UCS_uv(colour.XYZ_to_xy(xyz))
        try:
            cct, duv = colour.uv_to_CCT(uv, method="Ohno 2013")
        except Exception:   # colour outside the domain of the method
            cct, duv = float("nan"), float("nan")
    cct = float(np.clip(np.nan_to_num(cct, nan=CCT_RANGE_K[0]), *CCT_RANGE_K))
    return cct, float(np.nan_to_num(duv))


def _wrapped_components(mask: np.ndarray) -> tuple[int, np.ndarray]:
    """8-connected components joined across the left/right seam (phi = +-180 deg). Returns (n, labels 0 = bg)."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0, labels
    parent = list(range(n))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    left, right = labels[:, 0], labels[:, -1]
    H = labels.shape[0]
    for j in range(H):
        if left[j] == 0:
            continue
        for dj in (-1, 0, 1):   # 8-connectivity across the seam
            k = j + dj
            if 0 <= k < H and right[k] != 0:
                ra, rb = root(int(left[j])), root(int(right[k]))
                if ra != rb:
                    parent[rb] = ra
    roots = sorted({root(i) for i in range(1, n)})
    index = {r: k + 1 for k, r in enumerate(roots)}
    relabel = np.zeros(n, dtype=np.int32)
    for i in range(1, n):
        relabel[i] = index[root(i)]
    return len(roots), relabel[labels]


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else None


def _angles(d: np.ndarray) -> tuple[float, float]:
    return (math.degrees(math.atan2(float(d[0]), float(d[2]))),
            math.degrees(math.asin(float(np.clip(d[1], -1.0, 1.0)))))


def _prepare(hdr: np.ndarray, max_width: int) -> np.ndarray:
    img = np.asarray(hdr)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"Expected an (H, W, 3) HDRI, got shape {img.shape}")
    img = img[..., :3]
    if img.dtype in (np.uint8, np.uint16):   # encoded image (preview): decode to linear
        img = srgb_to_linear(to_float(img))
    img = np.clip(np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    H, W = img.shape[:2]
    if max_width and W > max_width:
        h = max(2, int(round(H * max_width / W)))
        img = cv2.resize(img, (max_width, h), interpolation=cv2.INTER_AREA)
    return img


def analyze_hdri(hdr: np.ndarray, cfg: Optional[Config] = None, *, mirror: Optional[bool] = None,
                 azimuth_offset_deg: Optional[float] = None) -> LightingAnalysis:
    """Analyse a linear RGB equirectangular HDRI (H, W, 3): CCT, Duv, dominant direction, ambient, sources.

    `mirror` / `azimuth_offset_deg` override the `lighting` settings to adapt to the Insta360 export orientation.
    """
    p = lighting_settings(cfg)
    mirror = p.mirror if mirror is None else bool(mirror)
    offset = p.azimuth_offset_deg if azimuth_offset_deg is None else float(azimuth_offset_deg)
    img = _prepare(hdr, p.analysis_width_px)
    H, W = img.shape[:2]
    d, d_omega = equirect_directions(H, W, mirror, offset)
    rgb = img.astype(np.float64)
    Y = rgb @ Y_WEIGHTS
    E = Y * d_omega
    E_total = float(E.sum())
    rgb_total = (rgb * d_omega[..., None]).sum(axis=(0, 1))
    cct, duv = cct_duv(rgb_total)

    # --- sources ---
    sources: list[dict[str, Any]] = []
    source_mask = np.zeros((H, W), dtype=bool)
    if E_total > 0:
        threshold = max(float(np.percentile(Y, p.source_percentile)), p.source_median_factor * float(np.median(Y)))
        candidates = (Y > threshold) & (Y > 0)
        n, labels = _wrapped_components(candidates)
        if n:
            idx = labels.ravel()
            e_comp = np.bincount(idx, weights=E.ravel(), minlength=n + 1)
            vec = np.stack([np.bincount(idx, weights=(E * d[..., k]).ravel(), minlength=n + 1)
                            for k in range(3)], axis=1)
            rgb_comp = np.stack([np.bincount(idx, weights=(rgb[..., k] * d_omega).ravel(), minlength=n + 1)
                                 for k in range(3)], axis=1)
            omega = np.bincount(idx, weights=d_omega.ravel(), minlength=n + 1)
            order = [int(i) for i in np.argsort(-e_comp[1:], kind="stable") + 1
                     if e_comp[i] / E_total >= p.min_source_energy_fraction]
            for i in order[: p.max_sources]:
                di = _unit(vec[i])
                if di is None:
                    continue
                az, el = _angles(di)
                c_i, duv_i = cct_duv(rgb_comp[i])
                sources.append({
                    "direction_tv": [float(x) for x in di],
                    "azimuth_deg": float(az),
                    "elevation_deg": float(el),
                    "relative_intensity": float(e_comp[i] / E_total),   # share of the total sphere energy
                    "energy": float(e_comp[i]),
                    "solid_angle_sr": float(omega[i]),
                    "rgb_lin": [float(x) for x in rgb_comp[i] / max(omega[i], 1e-12)],
                    "cct_k": c_i,
                    "duv": duv_i,
                })
                source_mask |= labels == i

    # --- dominant direction and directional fraction ---
    direction = None
    fraction = 0.0
    if sources:
        e = np.array([s["energy"] for s in sources])
        dirs = np.array([s["direction_tv"] for s in sources])
        resultant = (e[:, None] * dirs).sum(axis=0)
        direction = _unit(resultant)
        fraction = float(np.clip((e.sum() / E_total) * (np.linalg.norm(resultant) / e.sum()), 0.0, 1.0))
    if direction is None and E_total > 0:
        direction = _unit((E[..., None] * d).sum(axis=(0, 1)))
    if direction is None:
        direction = np.array([0.0, 1.0, 0.0])   # no information: straight up
    az, el = _angles(direction)

    # --- ambient (diffuse part) ---
    w_diffuse = np.where(source_mask, 0.0, d_omega)
    w_sum = float(w_diffuse.sum())
    ambient = (rgb * w_diffuse[..., None]).sum(axis=(0, 1)) / w_sum if w_sum > 0 else np.zeros(3)

    return LightingAnalysis(
        cct_k=cct, duv=duv,
        dominant_direction_tv=[float(x) for x in direction],
        azimuth_deg=float(az), elevation_deg=float(el),
        directional_fraction=fraction,
        ambient_rgb_lin=[float(x) for x in ambient],
        sources=sources,
    )
