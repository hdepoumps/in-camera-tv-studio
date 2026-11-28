"""Synchronisation of an animated backdrop with the camera frames (ARCHITECTURE.md §12).

Three clocks meet here:
- the TV page clock (`performance.now()`, milliseconds; it restarts when the page reloads);
- the server clock (`time.monotonic()`, seconds): `tv.shown`, `tv.ping` / `tv.pong`, every receive time;
- the frame clock (`Frame.t`): the server clock for an OpenCV source, but the relay clock for `RelaySource`
  (laptop, new epoch when the relay restarts) and the frame count for file / simulated sources.

`ClockModel` maps the page clock to the server clock from the `tv.ping` messages (lower envelope of
receive time − page time: the network delay is never negative, so the smallest samples are the closest to the
offset; round trips, when known, are filtered by minimum round-trip time). `FrameClockMap` does the same for the
frame clock (receive time − `Frame.t`, reset on an epoch change). `LoopClock` fits the loop position
`n(t) = a + b·t` (b ≈ fps) on the `tv.loop_frame` reports and gives the loop index shown at a server time:
`index = floor(n(t)) mod frames`.

The display-to-capture latency `d` is measured during the calibration: for each pattern, the server time of its
`tv.shown` acknowledgement against the server time (through `FrameClockMap`) of the first camera frame that shows
its code. The first frame showing a new image is captured on average half a frame period after the image appears,
so `d = median(capture − shown) − 0.5 / fps`. It is a true duration (both times on the server clock), so it stays
valid across relay restarts; it includes the minimum transport delay of the frames, which `FrameClockMap` also
includes, so the two cancel.

`PlateIndexSelector(t, image)` is the compositor's index selector: predicted index = loop index shown at
`server(t) − d`, then `refine_index` matches the filmed TV area (low resolution) against the expected camera
appearance of the candidate loop frames (`animation.sync_search_frames` on each side), with hysteresis. A
persistent offset between the prediction and the match is folded back into the prediction (latency drift, relay
restart).
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

import cv2
import numpy as np

from studio.contracts import Config

# Software parameters (no key in config/studio.yaml: see the contract gaps of this wave).
CLOCK_WINDOW_S = 60.0          # ping samples kept for the page-clock model
CLOCK_BUCKETS = 8              # lower envelope: one minimum per time bucket, then a line through them
CLOCK_MIN_SPAN_S = 10.0        # below this span the drift is not estimated (offset only)
CLOCK_MAX_DRIFT = 1e-3         # |slope| cap (1000 ppm): both clocks are monotonic clocks of the same PC
FRAME_CLOCK_WINDOW = 250       # frame-clock samples kept (10 s at 25 fps)
FRAME_CLOCK_RESET_COUNT = 5    # consecutive late samples that reveal a new epoch of the frame clock
LOOP_WINDOW_S = 30.0           # loop reports kept for the fit
LOOP_OUTLIER_FRAMES = 0.75     # a report further than this from the fit is ignored
LOOP_MAX_RATE_ERROR = 0.02     # fitted frame rate within 2 % of the nominal one, else the nominal rate is used
LOOP_MIN_SPAN_S = 2.0          # below this span the nominal frame rate is used
THUMB_DIV = 8                  # thumbnails of the expected TV appearance: camera size / 8
REFINE_CLIP = 20.0             # robust matching cost: |difference| clipped to 20 levels (presenter, reflections)
REFINE_HYSTERESIS = 0.1        # another candidate must be 10 % better than the prediction to be taken
REFINE_MIN_PIXELS = 50         # fewer usable thumbnail pixels: no refinement
CORRECTION_WINDOW = 25         # refined frames looked at for a persistent offset
CORRECTION_SHARE = 0.6         # share of them that must agree on the same non-zero offset
SYNC_MIN_FRAMES = 50           # refined frames before the per-frame sync check (`sync_report`) gives a verdict


# ---------------------------------------------------------------------------
# Page clock ↔ server clock
# ---------------------------------------------------------------------------

class ClockModel:
    """Page clock (ms) → server clock (s), from `tv.ping` (one-way) or full round trips.

    One-way sample: `v = server_receive − page_send` = offset + network delay (≥ offset): the model is the lower
    envelope of v (minimum per time bucket, line through the minima when the span allows a drift estimate).
    Round trip (page send, server time, page receive): `v = server − (send + receive)/2`, the samples with the
    smallest round-trip time are kept (min-RTT filtering).
    """

    def __init__(self, window_s: float = CLOCK_WINDOW_S, buckets: int = CLOCK_BUCKETS,
                 min_span_s: float = CLOCK_MIN_SPAN_S, max_drift: float = CLOCK_MAX_DRIFT):
        self.window_s = float(window_s)
        self.buckets = max(1, int(buckets))
        self.min_span_s = float(min_span_s)
        self.max_drift = float(max_drift)
        self._samples: deque[tuple[float, float, Optional[float]]] = deque()   # (page s, v, rtt s or None)
        self._fit: Optional[tuple[float, float, float]] = None                  # (page ref s, offset, slope)

    def reset(self) -> None:
        """The TV page reloaded: its clock restarted."""
        self._samples.clear()
        self._fit = None

    @property
    def ready(self) -> bool:
        return bool(self._samples)

    @property
    def count(self) -> int:
        return len(self._samples)

    def _add(self, page_s: float, v: float, rtt: Optional[float]) -> None:
        if not (math.isfinite(page_s) and math.isfinite(v)):
            return
        if self._samples and page_s < self._samples[-1][0] - 1.0:
            self.reset()   # page clock went back: the page reloaded without a reconnection event
        self._samples.append((page_s, v, rtt))
        while self._samples and self._samples[-1][0] - self._samples[0][0] > self.window_s:
            self._samples.popleft()
        self._fit = None

    def add_ping(self, page_time_ms: float, server_time: float) -> None:
        """`tv.ping {page_time_ms}` received at `server_time` (server monotonic seconds)."""
        p = float(page_time_ms) / 1000.0
        self._add(p, float(server_time) - p, None)

    def add_round_trip(self, page_send_ms: float, server_time: float, page_receive_ms: float) -> None:
        """A complete round trip: page send time, server time in the answer, page receive time."""
        p0, p1 = float(page_send_ms) / 1000.0, float(page_receive_ms) / 1000.0
        if p1 < p0:
            return
        mid = 0.5 * (p0 + p1)
        self._add(mid, float(server_time) - mid, p1 - p0)

    def _estimate(self) -> tuple[float, float, float]:
        if self._fit is not None:
            return self._fit
        s = np.asarray([(p, v, -1.0 if r is None else r) for p, v, r in self._samples], dtype=np.float64)
        p, v, rtt = s[:, 0], s[:, 1], s[:, 2]
        has_rtt = rtt >= 0
        if has_rtt.any():   # round trips are better: keep only them
            p, v, rtt = p[has_rtt], v[has_rtt], rtt[has_rtt]
        span = float(p.max() - p.min())
        nb = self.buckets if span >= self.min_span_s else 1
        edges = np.linspace(p.min(), p.max() + 1e-9, nb + 1)
        xs, ys = [], []
        for k in range(nb):
            sel = (p >= edges[k]) & (p < edges[k + 1])
            if not sel.any():
                continue
            i = np.flatnonzero(sel)
            j = i[np.argmin(rtt[i])] if has_rtt.any() else i[np.argmin(v[i])]
            xs.append(p[j])
            ys.append(v[j])
        ref = float(p.max())
        if len(xs) >= 2:
            slope, intercept = np.polyfit(np.asarray(xs) - ref, np.asarray(ys), 1)
            slope = float(np.clip(slope, -self.max_drift, self.max_drift))
            offset = float(np.median(np.asarray(ys) - slope * (np.asarray(xs) - ref)))
        else:
            slope, offset = 0.0, float(ys[0])
        self._fit = (ref, offset, slope)
        return self._fit

    def offset_s(self, page_time_ms: Optional[float] = None) -> float:
        """server − page (seconds) at that page time (default: the latest sample)."""
        if not self._samples:
            raise RuntimeError("ClockModel: no sample yet")
        ref, offset, slope = self._estimate()
        p = ref if page_time_ms is None else float(page_time_ms) / 1000.0
        return offset + slope * (p - ref)

    def to_server(self, page_time_ms: float) -> float:
        return float(page_time_ms) / 1000.0 + self.offset_s(page_time_ms)

    def to_page_ms(self, server_time: float) -> float:
        ref, offset, slope = self._estimate()
        # s = p + offset + slope·(p − ref)  →  p = (s − offset + slope·ref) / (1 + slope)
        return 1000.0 * (float(server_time) - offset + slope * ref) / (1.0 + slope)


# ---------------------------------------------------------------------------
# Frame clock → server clock
# ---------------------------------------------------------------------------

class FrameClockMap:
    """`Frame.t` → server time: lower envelope of (receive time − Frame.t) over the last frames.

    The offset includes the minimum transport delay of the frames (camera → relay → network → server).
    A sample earlier than the envelope by more than `reset_after_s` (clock jumped forward), or
    `FRAME_CLOCK_RESET_COUNT` consecutive samples later than it by more than `reset_after_s` (relay restarted: its
    new epoch continues right after the last frame, but time went by) start a new envelope.
    """

    def __init__(self, reset_after_s: float = 2.0, window: int = FRAME_CLOCK_WINDOW):
        self.reset_after_s = float(reset_after_s)
        self._v: deque[float] = deque(maxlen=max(1, int(window)))
        self._late_values: list[float] = []
        self.resets = 0

    @property
    def ready(self) -> bool:
        return bool(self._v)

    @property
    def offset_s(self) -> Optional[float]:
        return min(self._v) if self._v else None

    def reset(self) -> None:
        self._v.clear()
        self._late_values = []

    def add(self, frame_t: float, server_time: float) -> None:
        v = float(server_time) - float(frame_t)
        if not math.isfinite(v):
            return
        if self._v:
            lo = min(self._v)
            if v < lo - self.reset_after_s:      # frame clock jumped forward
                self.reset()
                self.resets += 1
            elif v > lo + self.reset_after_s:    # late: a stall, or a new epoch of the frame clock
                self._late_values.append(v)
                if len(self._late_values) >= FRAME_CLOCK_RESET_COUNT:
                    late = list(self._late_values)
                    self.reset()
                    self.resets += 1
                    self._v.extend(late)
                return
            else:
                self._late_values.clear()
        self._v.append(v)

    def to_server(self, frame_t: float) -> Optional[float]:
        off = self.offset_s
        return None if off is None else float(frame_t) + off


# ---------------------------------------------------------------------------
# Loop position
# ---------------------------------------------------------------------------

@dataclass
class _Report:
    page_ms: float
    index: int
    recv: float           # server receive time
    n: float              # unwrapped frame count


class LoopClock:
    """Loop index shown on the TV at a server time, from the `tv.loop_frame` reports.

    `page_time_ms` of a report is the page time at which frame `index` is presented (expectedDisplayTime of
    requestVideoFrameCallback). Reports of another loop id, or dated before the last `start()` (a page that was
    reloaded, the previous loop), are ignored.
    """

    def __init__(self, clock: Optional[ClockModel] = None, window_s: float = LOOP_WINDOW_S):
        self.clock = clock
        self.window_s = float(window_s)
        self.loop_id: Optional[int] = None
        self.frames = 1
        self.fps = 25.0
        self.start_time: Optional[float] = None
        self._reports: deque[_Report] = deque()
        self._fit: Optional[tuple[float, float]] = None
        self.ignored = 0

    def start(self, loop_id: int, frames: int, fps: float, server_time: Optional[float] = None) -> None:
        """`tv.play_loop` sent (or sent again after a TV page reload): forget the previous reports."""
        self.loop_id = int(loop_id)
        self.frames = max(1, int(frames))
        self.fps = float(fps)
        self.start_time = time.monotonic() if server_time is None else float(server_time)
        self._reports.clear()
        self._fit = None

    def stop(self) -> None:
        self.loop_id = None
        self._reports.clear()
        self._fit = None

    @property
    def ready(self) -> bool:
        return self.loop_id is not None and bool(self._reports)

    @property
    def count(self) -> int:
        return len(self._reports)

    def _time(self, r: _Report) -> float:
        if self.clock is not None and self.clock.ready:
            return self.clock.to_server(r.page_ms)
        return r.recv

    def add_report(self, loop_id: int, index: int, page_time_ms: float, media_time: Optional[float] = None,
                   server_time: Optional[float] = None) -> bool:
        """A `tv.loop_frame` report (received at `server_time`, default now). Returns False when ignored."""
        recv = time.monotonic() if server_time is None else float(server_time)
        if self.loop_id is None or int(loop_id) != self.loop_id:
            self.ignored += 1
            return False
        idx = int(index) % self.frames
        r = _Report(page_ms=float(page_time_ms), index=idx, recv=recv, n=float(idx))
        t = self._time(r)
        if self.start_time is not None and t < self.start_time - 1.0 / self.fps:
            self.ignored += 1
            return False
        if self._reports:
            last = self._reports[-1]
            predicted = last.n + (t - self._time(last)) * self.fps
        else:
            predicted = max(0.0, (t - (self.start_time if self.start_time is not None else t)) * self.fps)
        k = round((predicted - idx) / self.frames)
        r.n = float(idx + max(0, k) * self.frames)
        self._reports.append(r)
        while self._reports and t - self._time(self._reports[0]) > self.window_s:
            self._reports.popleft()
        self._fit = None
        return True

    def _estimate(self) -> tuple[float, float]:
        """(a, b) of n = a + b·t."""
        if self._fit is not None:
            return self._fit
        t = np.asarray([self._time(r) for r in self._reports], dtype=np.float64)
        n = np.asarray([r.n for r in self._reports], dtype=np.float64)
        keep = np.ones(t.size, dtype=bool)
        b = self.fps
        a = float(np.median(n - b * t))
        for _ in range(3):
            if keep.sum() >= 3 and (t[keep].max() - t[keep].min()) >= LOOP_MIN_SPAN_S:
                bb, aa = np.polyfit(t[keep] - t[keep].mean(), n[keep], 1)
                if abs(bb / self.fps - 1.0) <= LOOP_MAX_RATE_ERROR:
                    b, a = float(bb), float(aa - bb * t[keep].mean())
                else:
                    b, a = self.fps, float(np.median(n[keep] - self.fps * t[keep]))
            else:
                b, a = self.fps, float(np.median(n[keep] - self.fps * t[keep]))
            res = np.abs(n - (a + b * t))
            new_keep = res <= LOOP_OUTLIER_FRAMES
            if new_keep.sum() < max(1, keep.sum() // 2) or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        self._fit = (a, b)
        return self._fit

    def position(self, server_time: float) -> Optional[float]:
        """Unwrapped loop position (frames, continuous) at that server time; None before any report."""
        if not self.ready:
            return None
        a, b = self._estimate()
        return a + b * float(server_time)

    def index_at(self, server_time: float) -> Optional[int]:
        n = self.position(server_time)
        if n is None:
            return None
        return int(math.floor(n + 1e-6)) % self.frames


# ---------------------------------------------------------------------------
# Display-to-capture latency
# ---------------------------------------------------------------------------

@dataclass
class LatencyEstimate:
    latency_s: float      # display → frame (server clock through FrameClockMap), half a frame period removed
    spread_s: float       # median absolute deviation of the samples
    count: int

    def to_array(self) -> np.ndarray:
        """Stored as the calibration array `display_latency` ([latency_s, spread_s, count])."""
        return np.asarray([self.latency_s, self.spread_s, float(self.count)], dtype=np.float64)

    @classmethod
    def from_array(cls, a: Optional[np.ndarray]) -> Optional["LatencyEstimate"]:
        if a is None:
            return None
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        if a.size < 3 or not np.isfinite(a[0]):
            return None
        return cls(float(a[0]), float(a[1]), int(a[2]))


def display_to_capture_latency(samples: Iterable[tuple[float, float]], fps: float) -> Optional[LatencyEstimate]:
    """Samples (shown server time, server time of the first frame showing the code) → latency estimate."""
    d = np.asarray([c - s for s, c in samples if s is not None and c is not None and math.isfinite(c - s)],
                   dtype=np.float64)
    if d.size == 0:
        return None
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    return LatencyEstimate(latency_s=med - 0.5 / float(fps), spread_s=mad, count=int(d.size))


# ---------------------------------------------------------------------------
# Plate index selection
# ---------------------------------------------------------------------------

def select_plate_index(capture_time: float, loop_clock: Optional[LoopClock], latency_s: float, frames: int,
                       fps: float, *, frame_clock: Optional[FrameClockMap] = None,
                       free_run_t0: Optional[float] = None) -> Optional[int]:
    """Loop index shown on the TV when the frame captured at `capture_time` (frame clock) was exposed:
    the index at `server(capture_time) − latency_s`. Without loop reports: free run from `free_run_t0` (frame
    clock), else None."""
    frames = max(1, int(frames))
    if frames == 1:
        return 0
    if loop_clock is not None and loop_clock.ready:
        server = capture_time if frame_clock is None else frame_clock.to_server(capture_time)
        if server is not None:
            idx = loop_clock.index_at(server - float(latency_s))
            if idx is not None:
                return idx
    if free_run_t0 is not None:
        return int(math.floor((float(capture_time) - float(free_run_t0)) * float(fps) + 1e-6)) % frames
    return None


def thumbnail(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Camera image → low-resolution thumbnail (width, height) by area averaging, float32 0..255."""
    return cv2.resize(np.asarray(image), (int(size[0]), int(size[1])), interpolation=cv2.INTER_AREA).astype(np.float32)


def matching_costs(small: np.ndarray, thumbs: np.ndarray, candidates: Sequence[int], mask: np.ndarray,
                   reference: Optional[int] = None) -> np.ndarray:
    """Robust cost of each candidate: mean of min(|filmed − expected − bias|, REFINE_CLIP) on `mask`. The bias
    (exposure / colour offset, per channel) is the median difference against the `reference` candidate (default:
    the middle one), the same for every candidate; the median and the clip make the cost robust to an occluder."""
    f = small[mask]
    ref = candidates[len(candidates) // 2] if reference is None else reference
    bias = np.median(f - np.asarray(thumbs[ref], dtype=np.float32)[mask], axis=0).astype(np.float32)
    f = f - bias
    costs = np.empty(len(candidates), dtype=np.float64)
    for k, c in enumerate(candidates):
        d = f - np.asarray(thumbs[c], dtype=np.float32)[mask]
        costs[k] = float(np.minimum(np.abs(d), REFINE_CLIP).mean())
    return costs


def refine_index(camera_frame: np.ndarray, candidates: Sequence[int], thumbs: np.ndarray, mask: np.ndarray, *,
                 predicted: Optional[int] = None, hysteresis: float = REFINE_HYSTERESIS) -> tuple[int, np.ndarray]:
    """Best candidate loop index for a camera frame: the filmed TV area (low resolution) against the expected
    camera appearance of each candidate (`thumbs[i]`, (h, w, 3), on `mask`). The prediction (default: the middle
    candidate) is kept unless another candidate is better by `hysteresis` (relative). Returns (index, costs)."""
    cands = [int(c) for c in candidates]
    if predicted is None:
        predicted = cands[len(cands) // 2]
    th, tw = thumbs.shape[1:3]
    mask = np.asarray(mask, dtype=bool)
    if int(mask.sum()) < REFINE_MIN_PIXELS or len(cands) < 2:
        return int(predicted), np.zeros(len(cands))
    small = thumbnail(camera_frame, (tw, th))
    costs = matching_costs(small, thumbs, cands, mask, predicted if predicted in cands else None)
    best = int(np.argmin(costs))
    if predicted in cands:
        cp = costs[cands.index(predicted)]
        if not costs[best] < cp * (1.0 - hysteresis) - 1e-9:
            return int(predicted), costs
    return cands[best], costs


class PlateIndexSelector:
    """Index selector of the compositor: `selector(t, image) -> loop index` (see the module docstring).

    `loop_clock` (fed by the TV link) may be None: the index then runs freely from the first frame and the
    refinement locks it to the filmed TV. `thumbs` (N, h, w, 3) uint8 and `thumb_mask` (h, w) bool come from
    `PreparedBackdrop`; `exclusion` (camera size, bool) hides the presenter from the matching.
    """

    def __init__(self, frames: int, fps: float, cfg: Config, *, loop_clock: Optional[LoopClock] = None,
                 frame_clock: Optional[FrameClockMap] = None, latency_s: float = 0.0,
                 thumbs: Optional[np.ndarray] = None, thumb_mask: Optional[np.ndarray] = None,
                 exclusion: Optional[np.ndarray] = None, search: Optional[int] = None,
                 now: Callable[[], float] = time.monotonic):
        self.frames = max(1, int(frames))
        self.fps = float(fps)
        self.cfg = cfg
        self.loop_clock = loop_clock
        self.frame_clock = frame_clock if frame_clock is not None else FrameClockMap(cfg.capture.max_latency_s)
        self.latency_s = float(latency_s)
        self.thumbs = thumbs
        self.search = int(cfg.animation.sync_search_frames if search is None else search)
        self.now = now
        self._mask = None if thumb_mask is None else np.asarray(thumb_mask, dtype=bool)
        self._base_mask = self._mask
        if exclusion is not None:
            self.set_exclusion(exclusion)
        self._t0: Optional[float] = None
        self.correction = 0
        self._offsets: deque[int] = deque(maxlen=CORRECTION_WINDOW)
        self.last_index: Optional[int] = None
        self.last_costs: Optional[np.ndarray] = None
        self.refined = 0
        self.offset_counts: dict[int, int] = {}   # refined - predicted index, every refined frame (sync check)
        self.still = False   # the filmed TV shows frame 0 only (display without loop playback): always index 0

    def sync_report(self, max_share: Optional[float] = None) -> dict[str, Any]:
        """Per-frame sync check: histogram of (refined − predicted) loop index over every refined frame. A share
        of non-zero offsets above `max_share` (default `animation.sync_max_offset_share`) means the prediction is
        biased by a fraction of a frame (e.g. a display latency measured on another time reference): the
        correction never folds it in (no single offset reaches CORRECTION_SHARE) and the extension stutters
        against the TV. `ok` is None before SYNC_MIN_FRAMES refined frames."""
        total = sum(self.offset_counts.values())
        off = total - self.offset_counts.get(0, 0)
        share = off / total if total else 0.0
        limit = float(self.cfg.animation.sync_max_offset_share if max_share is None else max_share)
        return {"refined": total, "offset_share": round(share, 4), "max_share": limit,
                "histogram": {str(k): v for k, v in sorted(self.offset_counts.items())},
                "ok": None if total < SYNC_MIN_FRAMES else bool(share <= limit)}

    def reset(self) -> None:
        """The loop was started again on the TV (reloaded page, backdrop shown again): forget the free-run origin
        and the correction."""
        self._t0 = None
        self.correction = 0
        self._offsets.clear()
        self.last_index = None
        self.offset_counts.clear()

    def set_exclusion(self, exclusion: Optional[np.ndarray]) -> None:
        """Hide a camera-size boolean area (presenter) from the matching."""
        base = self._base_mask
        if self.thumbs is None or base is None:
            return
        if exclusion is None:
            self._mask = base
            return
        th, tw = self.thumbs.shape[1:3]
        small = cv2.resize(np.asarray(exclusion, dtype=np.uint8) * 255, (tw, th), interpolation=cv2.INTER_AREA)
        self._mask = base & (small == 0)

    def select_plate_index(self, capture_time: float) -> int:
        """Predicted loop index for a frame captured at `capture_time` (frame clock), correction included."""
        if self.frames == 1:
            return 0
        if self._t0 is None:
            self._t0 = float(capture_time)
        idx = select_plate_index(capture_time, self.loop_clock, self.latency_s, self.frames, self.fps,
                                 frame_clock=self.frame_clock, free_run_t0=self._t0)
        return (int(idx or 0) + self.correction) % self.frames

    def refine_index(self, camera_frame: np.ndarray, candidates: Sequence[int],
                     predicted: Optional[int] = None) -> int:
        if self.thumbs is None or self._mask is None:
            return int(candidates[len(candidates) // 2] if predicted is None else predicted)
        idx, costs = refine_index(camera_frame, candidates, self.thumbs, self._mask, predicted=predicted)
        self.last_costs = costs
        return idx

    def candidates(self, predicted: int) -> list[int]:
        s = min(self.search, (self.frames - 1) // 2)
        return [(predicted + k) % self.frames for k in range(-s, s + 1)]

    def __call__(self, t: Optional[float], image: Optional[np.ndarray] = None) -> int:
        if self.frames == 1 or self.still:
            return 0
        if t is None:   # no frame time: next index
            idx = 0 if self.last_index is None else (self.last_index + 1) % self.frames
            self.last_index = idx
            return idx
        self.frame_clock.add(t, self.now())
        predicted = self.select_plate_index(t)
        idx = predicted
        if image is not None and self.thumbs is not None and self.search > 0:
            idx = self.refine_index(image, self.candidates(predicted), predicted)
            self.refined += 1
            off = (idx - predicted + self.frames // 2) % self.frames - self.frames // 2
            self._offsets.append(int(off))
            self.offset_counts[int(off)] = self.offset_counts.get(int(off), 0) + 1
            if len(self._offsets) == self._offsets.maxlen:
                vals, counts = np.unique(np.asarray(self._offsets), return_counts=True)
                k = int(np.argmax(counts))
                if vals[k] != 0 and counts[k] >= CORRECTION_SHARE * len(self._offsets):
                    self.correction = (self.correction + int(vals[k])) % self.frames
                    self._offsets.clear()
        self.last_index = idx
        return idx
