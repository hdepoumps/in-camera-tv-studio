"""3D LUT "backdrop -> TV -> camera": lattice-regression fit, fast trilinear application, .cube files.

LUT of the reference centre. Input: the signal sent to the TV corrected by the input-domain uniformity gain,
enc(G_in · dec(x)); output: encoded RGB as the camera records it (ARCHITECTURE.md §2, `studio.color.model`).
`normalize_by_gain` (gain on sRGB-decoded camera values) only gives the first estimate of the centre response.
Array (S, S, S, 3) indexed [r, g, b], S = cfg.color.lut_size.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from studio.contracts import Config
from studio.image_io import linear_to_srgb, srgb_to_linear

# Above this lattice size the normal equations are solved by preconditioned conjugate gradient, started from the
# (exact, direct) solution on a coarser lattice: a direct sparse factorisation fills in too much in 3D.
_DIRECT_SIZE_MAX = 17
_CG_RTOL = 1e-9
_CG_MAXITER = 20000


# ---------------------------------------------------------------------------
# Fit ("lattice regression")
# ---------------------------------------------------------------------------

def _trilinear_matrix(points: np.ndarray, S: int) -> sp.csr_matrix:
    """A (N, S³): each row holds the trilinear weights of the 8 lattice nodes around the point ([r, g, b] order)."""
    p = np.clip(np.asarray(points, dtype=np.float64), 0.0, 1.0) * (S - 1)
    i0 = np.clip(np.floor(p).astype(np.int64), 0, S - 2)
    f = p - i0
    n = p.shape[0]
    rows, cols, vals = [], [], []
    for dr in (0, 1):
        wr = f[:, 0] if dr else 1.0 - f[:, 0]
        for dg in (0, 1):
            wg = f[:, 1] if dg else 1.0 - f[:, 1]
            for db in (0, 1):
                wb = f[:, 2] if db else 1.0 - f[:, 2]
                rows.append(np.arange(n))
                cols.append(((i0[:, 0] + dr) * S + (i0[:, 1] + dg)) * S + (i0[:, 2] + db))
                vals.append(wr * wg * wb)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, S ** 3))


def _second_order_regulariser(S: int) -> sp.csr_matrix:
    """Operator R with ‖R f‖² ≈ Σ (f_rr² + f_gg² + f_bb² + 2 f_rg² + 2 f_rb² + 2 f_gb²) in finite differences.

    This is the 3D thin-plate energy (squared Hessian, i.e. a Laplacian-type smoothness prior of second order). It
    vanishes on affine functions, so where there is no data the LUT extrapolates linearly instead of flattening.
    """
    I = sp.identity(S, format="csr")
    d1 = sp.diags([-np.ones(S - 1), np.ones(S - 1)], [0, 1], shape=(S - 1, S), format="csr")
    d2 = sp.diags([np.ones(S - 2), -2 * np.ones(S - 2), np.ones(S - 2)], [0, 1, 2], shape=(S - 2, S), format="csr")

    def k3(a, b, c):
        return sp.kron(a, sp.kron(b, c, format="csr"), format="csr")

    blocks = [k3(d2, I, I), k3(I, d2, I), k3(I, I, d2)]
    r2 = np.sqrt(2.0)
    blocks += [r2 * k3(d1, d1, I), r2 * k3(d1, I, d1), r2 * k3(I, d1, d1)]
    return sp.vstack(blocks, format="csr")


def fit_lut(inputs: np.ndarray, outputs: np.ndarray, cfg: Config,
            weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Fit a 3D LUT (S, S, S, 3) float32 from pairs (encoded sRGB sent to the TV, camera-encoded measurement).

    Unknowns: the node values; each sample is the trilinear combination of its 8 nodes; second-order smoothness
    regularisation of weight λ = cfg.color.lut_smoothing. Scaling: the minimised functional is
    (1/Σw) Σ w·(A f − y)² + λ ∫ |Hess f · hd²|² dV over the unit cube, with hd = 1/(patch_grid − 1) the patch-grid
    step: λ compares the square of a second difference seen between neighbouring patches with the square of a
    residual, independently of the number of samples and of S. Non-finite samples or weights ≤ 0 are ignored.
    The result is clipped to [0, 1].
    """
    x = np.asarray(inputs, dtype=np.float64).reshape(-1, 3)
    y = np.asarray(outputs, dtype=np.float64).reshape(-1, 3)
    if x.shape != y.shape or x.shape[0] == 0:
        raise ValueError("inputs and outputs must be (N, 3) arrays of the same size, N > 0")
    S = int(cfg.color.lut_size)
    if S < 2:
        raise ValueError("color.lut_size must be at least 2")
    w = np.ones(x.shape[0]) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != x.shape[0]:
        raise ValueError("weights must have N entries")
    keep = np.isfinite(x).all(1) & np.isfinite(y).all(1) & np.isfinite(w) & (w > 0)
    x, y, w = x[keep], y[keep], w[keep]
    if x.shape[0] == 0:
        raise ValueError("no valid sample")
    hd = 1.0 / max(int(cfg.color.patch_grid) - 1, 1)
    lut = _solve(x, y, w, S, float(cfg.color.lut_smoothing) * hd ** 4)
    return np.clip(lut, 0.0, 1.0).astype(np.float32)


def _system(x: np.ndarray, y: np.ndarray, w: np.ndarray, S: int, smoothing: float):
    A = _trilinear_matrix(x, S)
    R = _second_order_regulariser(S) if S >= 3 else sp.csr_matrix((0, S ** 3))
    h = 1.0 / (S - 1)
    # Σ (Δ²f)² · h⁻⁴ · h³ ≈ ∫ |Hess f|² dV  ->  factor h⁻¹ ; times Σw to match the data-term scale.
    mu = smoothing * float(w.sum()) / h
    Aw = A.multiply(w[:, None]).tocsr()
    M = (A.T @ Aw + mu * (R.T @ R)).tocsr()
    # Tiny pull towards zero: positive definite even with very few samples.
    M = M + sp.identity(S ** 3, format="csr") * (1e-9 * mu + 1e-12)
    return M, np.asarray(Aw.T @ y)


def _solve(x: np.ndarray, y: np.ndarray, w: np.ndarray, S: int, smoothing: float) -> np.ndarray:
    """Node values (S, S, S, 3). Simple multigrid: exact solve on a coarse lattice, then conjugate gradient."""
    M, b = _system(x, y, w, S, smoothing)
    if S <= _DIRECT_SIZE_MAX:
        return spla.splu(M.tocsc(), permc_spec="COLAMD").solve(b).reshape(S, S, S, 3)
    S_coarse = (S - 1) // 2 + 1
    coarse = _solve(x, y, w, S_coarse, smoothing).astype(np.float32)
    x0 = apply_lut(identity_lut(S), coarse).reshape(-1, 3).astype(np.float64)
    d = M.diagonal()
    precond = spla.LinearOperator(M.shape, matvec=lambda v: v / d, dtype=np.float64)
    sol = np.empty_like(x0)
    for c in range(3):
        sol[:, c], _ = spla.cg(M, b[:, c], x0=x0[:, c], rtol=_CG_RTOL, maxiter=_CG_MAXITER, M=precond)
    return sol.reshape(S, S, S, 3)


def identity_lut(S: int) -> np.ndarray:
    """Identity LUT (S, S, S, 3) float32 indexed [r, g, b]."""
    g = np.linspace(0.0, 1.0, S, dtype=np.float32)
    r, gg, b = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([r, gg, b], axis=-1)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def apply_lut(image: np.ndarray, lut: np.ndarray, chunk: int = 1 << 19) -> np.ndarray:
    """Apply the LUT (vectorised trilinear interpolation) to a float image (..., 3) in [0, 1].

    uint8 / uint16 inputs are converted to float. Inputs are clipped to [0, 1]. Returns float32 of the same shape.
    """
    img = np.asarray(image)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    shape = img.shape
    if shape[-1] != 3:
        raise ValueError("the image must have 3 channels on its last axis")
    lut = np.asarray(lut, dtype=np.float32)
    S = lut.shape[0]
    if lut.shape != (S, S, S, 3) or S < 2:
        raise ValueError("the LUT must have shape (S, S, S, 3), S >= 2")
    # One flat table per output channel: 1D gathers are much faster than (N, 3) row gathers.
    tables = [np.ascontiguousarray(lut[..., c]).reshape(-1) for c in range(3)]
    src = img.reshape(-1, 3)
    out = np.empty(src.shape, dtype=np.float32)
    s_r, s_g = S * S, S
    scale = np.float32(S - 1)
    for a in range(0, src.shape[0], chunk):
        p = np.clip(src[a:a + chunk].astype(np.float32, copy=False), 0.0, 1.0) * scale
        i0 = np.minimum(p.astype(np.int32), S - 2)
        f = p - i0
        fr, fg, fb = f[:, 0], f[:, 1], f[:, 2]
        base = i0[:, 0] * s_r + i0[:, 1] * s_g + i0[:, 2]
        idx = (base, base + 1, base + s_g, base + s_g + 1,
               base + s_r, base + s_r + 1, base + s_r + s_g, base + s_r + s_g + 1)
        for c, t in enumerate(tables):
            v000, v001, v010, v011, v100, v101, v110, v111 = (t[i] for i in idx)
            c00 = v000 + (v001 - v000) * fb
            c01 = v010 + (v011 - v010) * fb
            c10 = v100 + (v101 - v100) * fb
            c11 = v110 + (v111 - v110) * fb
            c0 = c00 + (c01 - c00) * fg
            c1 = c10 + (c11 - c10) * fg
            out[a:a + chunk, c] = c0 + (c1 - c0) * fr
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# .cube files (Adobe / Resolve): R varies fastest
# ---------------------------------------------------------------------------

def write_cube(path: str | Path, lut: np.ndarray, title: str = "Virtual studio - backdrop to camera") -> None:
    """Write the LUT (S, S, S, 3) indexed [r, g, b] as a standard .cube file (R varies fastest)."""
    lut = np.asarray(lut, dtype=np.float64)
    S = lut.shape[0]
    if lut.shape != (S, S, S, 3):
        raise ValueError("expected a LUT of shape (S, S, S, 3)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = lut.transpose(2, 1, 0, 3).reshape(-1, 3)   # flattened [b, g, r]: r varies fastest
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {S}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    lines += [f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in ordered]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_cube(path: str | Path) -> np.ndarray:
    """Read a 3D .cube file; returns the LUT (S, S, S, 3) float32 indexed [r, g, b]. Domain must be [0, 1]."""
    S = None
    dmin, dmax = np.zeros(3), np.ones(3)
    values: list[list[float]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        words = line.split()
        key = words[0].upper()
        if key == "LUT_3D_SIZE":
            S = int(words[1])
        elif key == "LUT_1D_SIZE":
            raise ValueError("1D LUTs are not supported")
        elif key == "DOMAIN_MIN":
            dmin = np.array([float(v) for v in words[1:4]])
        elif key == "DOMAIN_MAX":
            dmax = np.array([float(v) for v in words[1:4]])
        elif key in ("TITLE", "LUT_3D_INPUT_RANGE"):
            continue
        else:
            try:
                values.append([float(v) for v in words[:3]])
            except ValueError:
                continue   # unknown keyword: ignored
    if S is None:
        raise ValueError("LUT_3D_SIZE missing")
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (S ** 3, 3):
        raise ValueError(f"read {v.shape[0]} values, expected {S ** 3}")
    if not (np.allclose(dmin, 0) and np.allclose(dmax, 1)):
        raise ValueError("DOMAIN_MIN/DOMAIN_MAX other than 0/1 are not supported")
    return v.reshape(S, S, S, 3).transpose(2, 1, 0, 3).astype(np.float32).copy()


# ---------------------------------------------------------------------------
# Uniformity gain applied to the measurements
# ---------------------------------------------------------------------------

def _gain_like(values: np.ndarray, gains_lin: np.ndarray) -> np.ndarray:
    g = np.asarray(gains_lin, dtype=np.float32)
    if g.ndim == values.ndim - 1:
        g = g[..., None]
    return np.where(np.isfinite(g) & (g > 0), g, np.float32(1.0)).astype(np.float32)


def normalize_by_gain(values: np.ndarray, gains_lin: np.ndarray) -> np.ndarray:
    """Divide encoded values (..., 3) by a linear gain (... or ...×3): sRGB decode, divide, re-encode.

    Brings measured patches back to their "reference centre" equivalent before fitting the LUT.
    Non-finite or non-positive gains are treated as 1.
    """
    v = np.asarray(values, dtype=np.float32)
    return linear_to_srgb(srgb_to_linear(v) / _gain_like(v, gains_lin)).astype(np.float32)


def apply_gain(values: np.ndarray, gains_lin: np.ndarray) -> np.ndarray:
    """Inverse of normalize_by_gain: multiply by the gain in linear light, re-encode as sRGB."""
    v = np.asarray(values, dtype=np.float32)
    return linear_to_srgb(srgb_to_linear(v) * _gain_like(v, gains_lin)).astype(np.float32)
