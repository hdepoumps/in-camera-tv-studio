"""Quick analysis of RAW frames (before JPEG compression) on the laptop.

Indicators (fast, not calibration measurements — those stay on the main PC, `studio.analysis`):
- `pattern_code`: id of the ArUco code of the displayed pattern (`studio.patterns.codes.read_code`, lazy import);
- `flicker`: sensor-row profile (mean linear luminance per sensor row), linear trend removed, Hann window, FFT;
  peak in [flicker_min_cycles, flicker_max_cycles] cycles per frame; relative amplitude = 2·|X_k| / Σw / mean.
  `ok` compares it with `cfg.thresholds.flicker_amplitude_max` (same quantity: relative band amplitude).
  Sensor rows are image rows (the relay analyses frames as the camera delivers them), or image columns when the
  relay setting `send_rotation_deg` is 90 / 270;
- `moire.high_freq_energy`: share of the spectral energy (DC removed, 2-D Hann window) above
  `moire_cutoff_nyquist` x Nyquist. Raw indicator WITHOUT a verdict (the score of `studio.analysis.moire` is a
  different quantity): to be followed relatively (a sudden rise on a pattern signals moire);
- `sharpness.laplacian_variance` (grey levels 0..1);
- `clipping`: share of the pixels with a channel >= `clip_high`, and with all channels <= `clip_low`.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from studio.contracts import Config
from studio.image_io import srgb_to_linear

CodeReader = Callable[[np.ndarray, Config], Optional[int]]
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def default_code_reader() -> Optional[CodeReader]:
    """`studio.patterns.codes.read_code` when importable (another agent's module, possibly missing)."""
    try:
        from studio.patterns.codes import read_code
    except Exception:
        return None
    return read_code


def _downscale(image: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return image
    H, W = image.shape[:2]
    return cv2.resize(image, (max(1, W // factor), max(1, H // factor)), interpolation=cv2.INTER_AREA)


def flicker_indicator(lum_lin: np.ndarray, min_cycles: float, max_cycles: float,
                      rows_axis: int = 0) -> tuple[float, float]:
    """(relative amplitude, frequency in cycles per frame) of the bands of a linear luminance image.

    `rows_axis` = 0: bands are horizontal (profile along image rows); 1: bands are vertical.
    """
    profile = lum_lin.astype(np.float64).mean(axis=1 - rows_axis)
    n = profile.size
    mean = float(profile.mean()) if n else 0.0
    if n < 8 or mean <= 1e-9:
        return 0.0, 0.0
    x = np.arange(n, dtype=np.float64)
    slope, intercept = np.polyfit(x, profile, 1)
    residual = profile - (slope * x + intercept)
    w = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(residual * w))
    freqs = np.fft.rfftfreq(n, d=1.0 / n)   # cycles per frame
    band = (freqs >= min_cycles) & (freqs <= min(max_cycles, n / 2))
    if not np.any(band):
        return 0.0, 0.0
    k = int(np.flatnonzero(band)[np.argmax(spectrum[band])])
    amplitude = 2.0 * spectrum[k] / w.sum() / mean
    return float(amplitude), float(freqs[k])


def moire_indicator(gray: np.ndarray, cutoff_nyquist: float) -> float:
    """Share of the spectral energy above `cutoff_nyquist` (fraction of Nyquist), DC excluded."""
    g = gray.astype(np.float32)
    H, W = g.shape
    if H < 4 or W < 4:
        return 0.0
    g = (g - g.mean()) * np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
    try:
        import scipy.fft as sfft
        P = np.abs(sfft.rfft2(g, workers=-1)) ** 2
    except Exception:
        P = np.abs(np.fft.rfft2(g)) ** 2
    fy = np.fft.fftfreq(H)[:, None] / 0.5
    fx = np.fft.rfftfreq(W)[None, :] / 0.5
    r = np.sqrt(fx ** 2 + fy ** 2)
    P[0, 0] = 0.0
    total = float(P.sum())
    return float(P[r > cutoff_nyquist].sum() / total) if total > 0 else 0.0


def analyze_frame(image: np.ndarray, cfg: Config, settings: Any = None,
                  code_reader: Optional[CodeReader] | bool = None) -> dict[str, Any]:
    """Quick indicators of a raw RGB uint8 frame. `code_reader`: None = default, False = disabled."""
    from relay.relay import relay_settings

    p = settings if settings is not None else relay_settings(cfg)
    t0 = time.perf_counter()
    img = np.ascontiguousarray(image)
    results: dict[str, Any] = {"size": [int(img.shape[1]), int(img.shape[0])]}

    # pattern code (full resolution)
    reader = default_code_reader() if code_reader is None else (code_reader or None)
    code = None
    if reader is not None:
        try:
            c = reader(img, cfg)
            code = None if c is None else int(c)
        except Exception:
            code = None
    results["pattern_code"] = code
    results["code_reader_available"] = reader is not None

    small = _downscale(img, int(p.analysis_downscale))
    lin = srgb_to_linear(small.astype(np.float32) / 255.0)
    lum = lin @ LUMA
    rows_axis = 1 if int(p.send_rotation_deg) % 180 == 90 else 0
    amp, freq = flicker_indicator(lum, p.flicker_min_cycles, p.flicker_max_cycles, rows_axis)
    results["flicker"] = {"amplitude": amp, "cycles_per_frame": freq,
                          "ok": bool(amp <= cfg.thresholds.flicker_amplitude_max)}

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    results["moire"] = {"high_freq_energy": moire_indicator(gray, p.moire_cutoff_nyquist)}
    results["sharpness"] = {"laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_32F).var())}
    high = (small >= p.clip_high).any(axis=2)
    low = (small <= p.clip_low).all(axis=2)
    results["clipping"] = {"high_fraction": float(high.mean()), "low_fraction": float(low.mean())}
    results["mean_luminance"] = float(lum.mean())
    results["duration_ms"] = float((time.perf_counter() - t0) * 1000.0)
    return results
