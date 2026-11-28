"""Detection of flicker bands (backlight PWM) on a grey flat filmed for a few seconds.

With a rolling shutter, a modulated backlight gives horizontal bands, fixed or rolling from one frame to the next.
We take the mean row profile over the masked area (TV), normalised; remove the slow trend (vignetting); and look for
the dominant sinusoidal component by FFT along the rows:
- on the temporal variation (profile of each frame / mean profile): rolling bands;
- on the mean profile: fixed bands (PWM frequency a multiple of the frame rate).
The reported amplitude (relative, half peak-to-peak) is the larger of the two; ok if < thresholds.flicker_amplitude_max.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from studio.analysis._utils import as_float, bool_mask, level
from studio.contracts import Config, FlickerResult

# Algorithm parameters (not hardware values).
TREND_DEGREE = 3        # Legendre degree of the removed slow trend
MIN_CYCLES = 3          # components below this many cycles over the measured rows are treated as trend
MIN_PIXELS_PER_ROW = 16


def _row_profile(img: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = m.sum(axis=1)
    s = np.where(m, img, 0).sum(axis=1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), n


def _longest_run(ok: np.ndarray) -> tuple[int, int]:
    best, start = (0, 0), None
    for i, v in enumerate(np.r_[ok, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def _detrend(p: np.ndarray, degree: int) -> np.ndarray:
    x = np.linspace(-1, 1, p.size)
    c = np.polynomial.legendre.legfit(x, p, degree)
    return p - np.polynomial.legendre.legval(x, c)


def _peak(p: np.ndarray, k_min: int) -> tuple[float, float]:
    """(amplitude, frequency in cycles over the run) of the dominant sinusoid, Hann window corrected."""
    n = p.size
    w = np.hanning(n)
    amp = 2.0 * np.abs(np.fft.rfft(p * w)) / w.sum()
    if amp.size <= k_min:
        return 0.0, 0.0
    k = int(np.argmax(amp[k_min:])) + k_min
    a, f = float(amp[k]), float(k)
    # parabolic interpolation of the (log) peak for amplitude and frequency
    if 1 <= k < amp.size - 1:
        l0, l1, l2 = np.log(amp[k - 1] + 1e-12), np.log(a + 1e-12), np.log(amp[k + 1] + 1e-12)
        den = l0 - 2 * l1 + l2
        if den < 0:
            d = 0.5 * (l0 - l2) / den
            f = k + d
            a = float(np.exp(l1 - 0.25 * (l0 - l2) * d))
    return a, f


def analyze(frames: Any, mask: Any, cfg: Config, *, trend_degree: int = TREND_DEGREE, min_cycles: int = MIN_CYCLES,
            min_pixels_per_row: int = MIN_PIXELS_PER_ROW) -> FlickerResult:
    """Analyse a list of frames (images or Frames) of a flat; mask (H, W) = usable TV area (None = whole image).

    `band_cycles_per_frame` is expressed over the full height of the camera image.
    """
    if not isinstance(frames, (list, tuple)):
        frames = [frames]
    if not frames:
        raise ValueError("no frame")
    images = [level(as_float(t)) for t in frames]
    H = images[0].shape[0]
    m = bool_mask(mask, images[0].shape)
    profiles, counts = zip(*[_row_profile(im, m) for im in images])
    a, b = _longest_run(counts[0] >= min_pixels_per_row)
    threshold = float(cfg.thresholds.flicker_amplitude_max)
    if b - a < 4 * min_cycles:
        return FlickerResult(amplitude=0.0, band_cycles_per_frame=0.0, ok=True)
    P = np.stack([p[a:b] for p in profiles]).astype(np.float64)      # (T, L)
    L = b - a
    mean = P.mean(axis=0)
    mean = np.where(mean > 1e-6, mean, 1e-6)

    # fixed bands: normalised mean profile, trend removed
    amp_fixed, f_fixed = _peak(_detrend(mean / mean.mean(), trend_degree), min_cycles)

    # rolling bands: variation of each frame around the mean profile
    amp_roll, f_roll = 0.0, 0.0
    if P.shape[0] >= 2:
        for p in P:
            amp, f = _peak(_detrend(p / mean - 1.0, trend_degree), min_cycles)
            if amp > amp_roll:
                amp_roll, f_roll = amp, f
    amp, f = (amp_roll, f_roll) if amp_roll >= amp_fixed else (amp_fixed, f_fixed)
    return FlickerResult(amplitude=float(amp), band_cycles_per_frame=float(f * H / L), ok=bool(amp < threshold))
