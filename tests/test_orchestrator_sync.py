"""Loop synchronisation (studio.orchestrator.sync): clock models with jitter and offsets, loop position, latency,
index selection and refinement against the filmed TV."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.orchestrator import sync
from studio.orchestrator.sync import (ClockModel, FrameClockMap, LatencyEstimate, LoopClock, PlateIndexSelector,
                                      display_to_capture_latency, refine_index, select_plate_index)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def one_way_delays(rng, n, spikes=0.1):
    """Network delays: 0.2 ms minimum, exponential jitter (mean 3 ms), 10 % spikes up to 200 ms."""
    d = 0.0002 + rng.exponential(0.003, n)
    spike = rng.random(n) < spikes
    d[spike] += rng.uniform(0.02, 0.2, spike.sum())
    return d


def test_clock_model_one_way_with_jitter_and_drift():
    rng = np.random.default_rng(0)
    offset, drift = 1234.567, 50e-6          # server = page + offset + drift·page
    clock = ClockModel()
    page = np.cumsum(rng.uniform(0.4, 0.6, 120))                       # a ping every ~0.5 s for 60 s
    server_send = page + offset + drift * page
    recv = server_send + one_way_delays(rng, page.size)
    for p, r in zip(page, recv):
        clock.add_ping(p * 1000.0, r)
    assert clock.ready
    for p in (page[-1], page[-1] - 20.0, page[-1] + 1.0):
        err = clock.to_server(p * 1000.0) - (p + offset + drift * p)
        assert abs(err) < 0.001, err                                   # < 1 ms despite 200 ms spikes
    s = page[-1] + offset + drift * page[-1]
    assert abs(clock.to_page_ms(s) / 1000.0 - page[-1]) < 0.001


def test_clock_model_round_trips_min_rtt():
    rng = np.random.default_rng(1)
    offset = -42.0
    clock = ClockModel()
    for k in range(80):
        p0 = 10.0 + 0.5 * k
        up, down = one_way_delays(rng, 2, spikes=0.2)
        s = p0 + up + offset                     # server time written in the answer
        p1 = p0 + up + down
        clock.add_round_trip(p0 * 1000, s, p1 * 1000)
    err = clock.to_server(30_000.0) - (30.0 + offset)
    assert abs(err) < 0.002, err


def test_clock_model_reset_when_the_page_reloads():
    clock = ClockModel()
    for k in range(10):
        clock.add_ping(100_000 + 500 * k, 500.0 + 100 + 0.5 * k)
    assert abs(clock.offset_s() - 500.0) < 1e-6
    clock.add_ping(50.0, 900.0)                  # page clock restarted
    assert clock.count == 1 and abs(clock.offset_s() - (900.0 - 0.05)) < 1e-9


def test_frame_clock_map_offset_and_epoch_change():
    rng = np.random.default_rng(2)
    fmap = FrameClockMap(reset_after_s=2.0)
    rel = -800.0                                     # relay clock = server − 800 s (another computer)
    t_server = 100.0 + np.arange(200) / 25.0
    for c in t_server:
        fmap.add(c + rel, c + 0.030 + rng.exponential(0.004))
    assert abs(fmap.to_server(t_server[50] + rel) - (t_server[50] + 0.030)) < 0.002
    # the relay restarts: 30 s later its new epoch continues right after the last frame time
    last_t = t_server[-1] + rel
    for k in range(10):
        c = t_server[-1] + 30.0 + k / 25.0
        fmap.add(last_t + (k + 1) / 25.0, c + 0.030)
    assert fmap.resets == 1
    assert abs(fmap.to_server(last_t + 10 / 25.0) - (t_server[-1] + 30.0 + 9 / 25.0 + 0.030)) < 0.002


class FakeTV:
    """A TV page playing a loop: frame k of the loop is presented at server time start + n/rate."""

    def __init__(self, frames=250, fps=25.0, rate=25.01, start=1000.0, page_offset=-777.0):
        self.frames, self.fps, self.rate, self.start, self.page_offset = frames, fps, rate, start, page_offset

    def index_at(self, server_time):
        n = math.floor((server_time - self.start) * self.rate)
        return n % self.frames

    def page_ms(self, server_time):
        return (server_time + self.page_offset) * 1000.0


def feed(loop, clock, tv, rng, t_from, t_to):
    """Pings every 0.5 s and loop_frame reports every ~0.5 s (frame presentation times)."""
    t = t_from
    while t < t_to:
        clock.add_ping(tv.page_ms(t), t + one_way_delays(rng, 1)[0])
        n = math.ceil((t - tv.start) * tv.rate)
        present = tv.start + n / tv.rate
        loop.add_report(7, n % tv.frames, tv.page_ms(present), server_time=present + 0.002)
        t += rng.uniform(0.45, 0.55)


def test_loop_clock_follows_the_tv_across_wraps():
    rng = np.random.default_rng(3)
    tv = FakeTV()
    clock = ClockModel()
    loop = LoopClock(clock)
    loop.start(7, tv.frames, tv.fps, server_time=tv.start - 0.3)
    assert loop.index_at(tv.start + 1.0) is None          # no report yet
    feed(loop, clock, tv, rng, tv.start + 0.1, tv.start + 25.0)   # 2.5 loops of 10 s
    assert loop.ready
    ts = tv.start + 25.0 + rng.uniform(0.0, 1.0, 500)
    good = 0
    for t in ts:
        phase = ((t - tv.start) * tv.rate) % 1.0
        if 0.05 < phase < 0.95:                           # away from a frame change (2 ms)
            assert loop.index_at(t) == tv.index_at(t)
            good += 1
    assert good > 400
    # reports of another loop or dated before the start are ignored
    assert not loop.add_report(8, 3, tv.page_ms(tv.start + 26.0))
    assert not loop.add_report(7, 3, tv.page_ms(tv.start - 5.0))
    # play_loop again (TV page reloaded): the previous reports are forgotten
    loop.start(7, tv.frames, tv.fps, server_time=tv.start + 30.0)
    assert not loop.ready


def test_display_to_capture_latency():
    est = display_to_capture_latency([(10.0, 10.11), (20.0, 20.12), (30.0, 30.10), (40.0, 40.5)], 25.0)
    assert est.count == 4 and est.latency_s == pytest.approx(0.115 - 0.02)
    back = LatencyEstimate.from_array(est.to_array())
    assert back == est
    assert display_to_capture_latency([], 25.0) is None
    assert LatencyEstimate.from_array(None) is None


def simulate_rig(rng, d_true=0.08, transport=0.030, relay_offset=-500.0, c0=2000.013, fps=25.0):
    """Camera frames captured at server times c_j (relay clock = server + relay_offset), received after
    `transport` + jitter; a frame shows what the TV displayed at c_j − d_true."""
    def frame(j):
        c = c0 + j / fps
        return c, c + relay_offset, c + transport + rng.exponential(0.003)
    return frame


def test_select_plate_index_with_latency_and_frame_clock_offset(cfg):
    rng = np.random.default_rng(4)
    tv = FakeTV(start=1990.0, rate=25.0)
    d_true, transport = 0.080, 0.030
    frame = simulate_rig(rng, d_true, transport)
    fmap = FrameClockMap(cfg.capture.max_latency_s)
    # calibration: patterns shown at server times s, the first frame whose exposure shows them gives a sample
    samples = []
    j = 0
    for s in 2000.5 + rng.uniform(0, 0.04, 12) + np.arange(12) * 0.4:
        while True:
            c, t_frame, recv = frame(j)
            fmap.add(t_frame, recv)
            j += 1
            if c - d_true >= s:
                samples.append((s, fmap.to_server(t_frame)))
                break
    est = display_to_capture_latency(samples, 25.0)
    assert abs(est.latency_s - (d_true + transport)) < 0.012
    # shooting: index of each camera frame against the truth
    clock = ClockModel()
    loop = LoopClock(clock)
    loop.start(7, tv.frames, tv.fps, server_time=tv.start)
    feed(loop, clock, tv, rng, tv.start + 0.1, 2005.0)
    exact = close = 0
    for k in range(300):
        c, t_frame, recv = frame(j + k)
        fmap.add(t_frame, recv)
        idx = select_plate_index(t_frame, loop, est.latency_s, tv.frames, tv.fps, frame_clock=fmap)
        truth = tv.index_at(c - d_true)
        diff = (idx - truth + tv.frames // 2) % tv.frames - tv.frames // 2
        exact += diff == 0
        close += abs(diff) <= 1
    assert close == 300 and exact >= 0.75 * 300, exact


def moving_frames(n, h=240, w=135, seed=5, step=2):
    """Expected camera appearance of a seamless loop of n frames (thumbnail size): a texture periodic in x
    (period n·step px) translating by `step` px per frame."""
    rng = np.random.default_rng(seed)
    period = n * step
    raw = np.tile(rng.random((h, period)).astype(np.float32), (1, 3))
    tile = cv2.GaussianBlur(raw, (0, 0), 2.5)[:, period:2 * period]      # blurred periodically
    tile = (tile - tile.min()) / (tile.max() - tile.min())
    reps = int(np.ceil(w / period)) + 1
    out = []
    for k in range(n):
        img = np.tile(np.roll(tile, -step * k, axis=1), (1, reps))[:, :w]
        out.append(np.repeat((40 + 180 * img)[..., None], 3, axis=2).astype(np.uint8))
    return np.stack(out)


def filmed(thumb, rng, scale=8, occlude=True):
    """A camera frame filming the TV: the expected look upsampled, a colour/exposure offset, noise, a presenter."""
    h, w = thumb.shape[:2]
    big = cv2.resize(thumb, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    big = big * 0.97 + 6 + rng.normal(0, 4, big.shape)
    if occlude:
        big[h * scale // 3:, w * scale // 3: 2 * w * scale // 3] = 30.0      # presenter in front of the TV
    return np.clip(big, 0, 255).astype(np.uint8)


def test_refine_index_recovers_two_frame_errors():
    rng = np.random.default_rng(6)
    n = 30
    thumbs = moving_frames(n)
    mask = np.ones(thumbs.shape[1:3], bool)
    mask[:20] = False                                  # top rows: extension, not the TV
    for true in (5, 17, 28):
        cam = filmed(thumbs[true], rng)
        for err in (-2, -1, 1, 2):
            predicted = (true + err) % n
            cands = [(predicted + k) % n for k in range(-3, 4)]
            idx, costs = refine_index(cam, cands, thumbs, mask, predicted=predicted)
            assert idx == true, (true, err, idx, costs)
        idx, _ = refine_index(cam, [(true + k) % n for k in range(-3, 4)], thumbs, mask, predicted=true)
        assert idx == true


def test_refine_keeps_the_prediction_on_a_static_tv_area():
    rng = np.random.default_rng(7)
    thumbs = np.repeat(moving_frames(1), 10, axis=0)       # the TV area does not move: every candidate is equal
    mask = np.ones(thumbs.shape[1:3], bool)
    cam = filmed(thumbs[0], rng)
    idx, _ = refine_index(cam, [2, 3, 4, 5, 6], thumbs, mask, predicted=4)
    assert idx == 4
    idx, _ = refine_index(cam, [2, 3, 4], thumbs, np.zeros_like(mask), predicted=3)   # nothing to match
    assert idx == 3


def test_selector_corrects_a_persistent_latency_error(cfg):
    """The stored latency is 2 frames off (relay restarted, new rig): the refinement finds the right frames at once
    and the prediction is corrected after CORRECTION_WINDOW frames."""
    rng = np.random.default_rng(8)
    n = 40
    thumbs = moving_frames(n)
    mask = np.ones(thumbs.shape[1:3], bool)
    mask[:20] = False
    now = [0.0]
    sel = PlateIndexSelector(n, 25.0, cfg, thumbs=thumbs, thumb_mask=mask, now=lambda: now[0])
    # no loop reports: free run from the first frame; the truth runs 2 frames ahead of it
    picked = []
    for k in range(sync.CORRECTION_WINDOW + 20):
        t = 50.0 + k / 25.0
        now[0] = t + 0.03
        truth = (k + 2) % n
        picked.append((sel(t, filmed(thumbs[truth], rng)), truth))
    assert all(i == tr for i, tr in picked), picked[:5]
    assert sel.correction == 2
    assert sel.select_plate_index(50.0 + (sync.CORRECTION_WINDOW + 20) / 25.0) == (sync.CORRECTION_WINDOW + 22) % n


def test_selector_static_loop_and_no_time(cfg):
    sel = PlateIndexSelector(1, 25.0, cfg)
    assert sel(12.0, np.zeros((8, 8, 3), np.uint8)) == 0
    sel = PlateIndexSelector(5, 25.0, cfg)
    assert [sel(None) for _ in range(6)] == [0, 1, 2, 3, 4, 0]


def test_selector_with_exclusion_mask(cfg):
    rng = np.random.default_rng(9)
    n = 20
    thumbs = moving_frames(n)
    mask = np.ones(thumbs.shape[1:3], bool)
    sel = PlateIndexSelector(n, 25.0, cfg, thumbs=thumbs, thumb_mask=mask)
    excl = np.zeros((thumbs.shape[1] * 8, thumbs.shape[2] * 8), bool)
    excl[: excl.shape[0] // 2] = True
    sel.set_exclusion(excl)
    assert not sel._mask[: thumbs.shape[1] // 2 - 1].any() and sel._mask[-1].all()
    sel.set_exclusion(None)
    assert sel._mask.all()


def test_sync_report_detects_a_half_frame_bias(cfg):
    """The latency used for the prediction is half a frame too long (patterns acknowledged with a frame-start time,
    the loop with its presentation time): about half the frames show the previous loop frame. The correction
    never folds it in (no offset reaches CORRECTION_SHARE), the per-frame sync check reports it."""
    rng = np.random.default_rng(9)
    n = 40
    thumbs = moving_frames(n)
    mask = np.ones(thumbs.shape[1:3], bool)
    mask[:20] = False
    now = [0.0]
    sel = PlateIndexSelector(n, 25.0, cfg, thumbs=thumbs, thumb_mask=mask, now=lambda: now[0])
    good = PlateIndexSelector(n, 25.0, cfg, thumbs=thumbs, thumb_mask=mask, now=lambda: now[0])
    for k in range(sync.SYNC_MIN_FRAMES + 30):
        t = 50.0 + k / 25.0
        now[0] = t + 0.03
        truth = (k + (1 if k % 2 else 0)) % n      # every other frame one loop frame ahead of the prediction
        sel(t, filmed(thumbs[truth], rng))
        good(t, filmed(thumbs[k % n], rng))
    bad, fine = sel.sync_report(), good.sync_report()
    assert sel.correction == 0
    assert bad["ok"] is False and 0.3 < bad["offset_share"] < 0.7 and bad["histogram"].get("1", 0) > 0
    assert fine["ok"] is True and fine["offset_share"] == 0.0
