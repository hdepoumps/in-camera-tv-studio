"""Virtual studio: animated loops on the TV, TV-page clock, tv.loop_frame / tv.ping / tv.pong (ARCHITECTURE.md §12)."""
from __future__ import annotations

import asyncio
import math
import time

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.simulation import SimulatedDisplay, VirtualStudio

LEVELS = (40, 80, 120, 160, 200)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(scope="module")
def frames(cfg):
    W, H = cfg.hardware.tv.resolution_px
    return [np.full((H, W, 3), level, np.uint8) for level in LEVELS]


def _panel_mask(studio, erosion=25):
    m = (studio.panel_coverage > 0.999) & (studio.occluder_alpha() < 1e-3)
    k = np.ones((2 * erosion + 1, 2 * erosion + 1), np.uint8)
    return cv2.erode(m.astype(np.uint8), k).astype(bool)


def _expected_index(k, latency, cam_fps, start, loop_fps, n, rate=1.0):
    """Loop frame seen by camera frame k (None before the loop): floor((t_k − latency − start)·rate·fps) mod N."""
    t_seen = (k - latency) / cam_fps
    if t_seen < start - 1e-9:
        return None
    return int(math.floor((t_seen - start) * rate * loop_fps + 1e-6)) % n


def _studio(cfg, seed=5, latency=2, offset=1234.5678, rate=1.0):
    s = VirtualStudio(cfg, seed=seed)
    s.latency_frames = latency
    s.truth.page_clock_offset_s = offset
    s.truth.page_clock_rate = rate
    return s


@pytest.mark.parametrize("loop_fps,start", [(25.0, 0.1234), (12.5, 0.2871)])
def test_loop_index_at_known_times(cfg, frames, loop_fps, start):
    """Mid-frame phase, two loop rates: truth accessors and the recorded pixels follow the formula."""
    s = _studio(cfg)
    cam_fps = float(cfg.hardware.camera.fps)
    s.show(np.full_like(frames[0], 128), 3)
    s.play_loop(frames, loop_fps, start, pattern_id=-1)
    mask = _panel_mask(s)
    means: dict[int, list[float]] = {}
    for k in range(30):
        expected = _expected_index(k, 2, cam_fps, start, loop_fps, len(frames))
        assert s.loop_index_for_frame(k) == expected
        assert s.visible_pattern_id == (None if k < 2 else 3 if expected is None else -1)
        f = s.capture(noise=False)
        assert f.index == k
        assert s.last_loop_index == expected
        if expected is not None:
            means.setdefault(expected, []).append(float(f.image[mask].mean()))
    assert sorted(means) == list(range(len(frames)))
    for values in means.values():                       # same loop frame -> same picture
        assert max(values) - min(values) < 0.5
    levels = [np.mean(means[i]) for i in range(len(frames))]
    assert all(b > a + 10 for a, b in zip(levels, levels[1:]))   # frame i shows LEVELS[i]


def test_loop_aligned_boundaries_and_clock_offset(cfg, frames):
    """Loop and camera at the same rate, loop started exactly on a frame time: no float flip at the boundaries; the
    page-clock offset does not change what is displayed."""
    for offset in (0.0, 98765.4321):
        s = _studio(cfg, offset=offset, latency=3)
        for _ in range(4):
            s.capture(noise=False)
        s.play_loop(frames, cfg.hardware.camera.fps, prepare=False)        # starts at studio_time = 4 / 25
        seen = [s.loop_index_for_frame(k) for k in range(4, 20)]
        assert seen == [None, None, None] + [i % 5 for i in range(13)]
        assert [s.displayed_loop_index(k / cfg.hardware.camera.fps) for k in range(4, 12)] == list(range(5)) + [0, 1, 2]


def test_loop_clock_rate(cfg, frames):
    """A page clock running fast advances the loop with it (index from elapsed PAGE time)."""
    rate = 1.002
    s = _studio(cfg, rate=rate, latency=0)
    s.play_loop(frames, 25.0, 0.0, prepare=False)
    for k in (0, 49, 250, 251, 500, 1000):
        assert s.loop_index_for_frame(k) == _expected_index(k, 0, 25.0, 0.0, 25.0, 5, rate)
    # After 10 s the page has presented 10 × 25 × 1.002 = 250.5 frames.
    assert s.displayed_loop_index(10.0) == 250 % 5


def test_loop_frame_messages_consistent(cfg, frames):
    s = _studio(cfg, offset=4321.0987)
    s.truth.tv_message_delay_s = 0.006
    start = 0.37
    s.play_loop(frames, 25.0, start, pattern_id=-1, prepare=False)
    assert s.tv_loop_frame(start - 0.1) is None
    msgs = s.tv_loop_frame_messages(start, start + 5.0, 0.5)
    assert len(msgs) == 10
    prev = None
    for arrival, msg in msgs:
        assert set(msg) == {"type", "id", "index", "media_time", "page_time_ms"}   # protocol.ts MessageFromTV
        assert msg["type"] == "tv.loop_frame" and msg["id"] == -1
        assert msg["index"] == round(msg["media_time"] * 25.0) % 5
        t_present = s.studio_time_from_page_ms(msg["page_time_ms"])
        assert arrival == pytest.approx(t_present + 0.006, abs=1e-9)
        # page_time_ms is the presentation time of that frame: it is displayed from then on, not just before.
        assert s.displayed_loop_index(t_present + 1e-4) == msg["index"]
        if t_present - 1e-4 > start:
            assert s.displayed_loop_index(t_present - 1e-4) == (msg["index"] - 1) % 5
        if prev is not None:
            frames_between = (msg["page_time_ms"] - prev["page_time_ms"]) / 1000.0 * 25.0
            assert frames_between == pytest.approx(round(frames_between), abs=1e-6)
            assert (prev["index"] + round(frames_between)) % 5 == msg["index"]
        prev = msg


def test_ping_pong_messages(cfg):
    s = _studio(cfg, offset=777.25)
    s.truth.tv_message_delay_s = 0.005
    for _ in range(3):
        s.capture(noise=False)
    ping, pong = s.ping_exchange()
    assert set(ping) == {"type", "page_time_ms"} and ping["type"] == "tv.ping"
    assert set(pong) == {"type", "page_time_ms", "server_time"} and pong["type"] == "tv.pong"
    assert ping["page_time_ms"] == pytest.approx(1000 * (777.25 + 3 / 25), abs=1e-6)
    assert pong["page_time_ms"] == ping["page_time_ms"]
    assert pong["server_time"] == pytest.approx(3 / 25 + 0.005, abs=1e-9)
    assert s.tv_pong(ping, server_time=12.5)["server_time"] == 12.5


def test_end_to_end_sync_from_messages(cfg, frames):
    """What the orchestrator does (§12): clock model from ping/pong + loop model from tv.loop_frame, then the loop
    index of each camera frame at capture_time − latency. It must match the simulator's ground truth."""
    offset, delay, latency, fps = 5555.4321, 0.004, 2, 25.0
    s = _studio(cfg, offset=offset, latency=latency)
    s.truth.tv_message_delay_s = delay
    cam_fps = float(cfg.hardware.camera.fps)
    for _ in range(5):
        s.capture(noise=False)
    s.play_loop(frames, fps, s.studio_time + 0.0137, prepare=False)
    # Clock model: server_time − page_time = −offset + one-way delay (assumed known/symmetric here).
    exchanges = [s.ping_exchange(t) for t in (0.5, 1.0, 1.5)]
    est = np.mean([p["server_time"] - q["page_time_ms"] / 1000.0 for q, p in exchanges]) - delay
    assert est == pytest.approx(-offset, abs=1e-6)
    _, msg = s.tv_loop_frame_messages(1.0, 1.6, 0.5)[0]
    for k in range(40, 60):
        t_cap = k / cam_fps
        page_seen = (t_cap - latency / cam_fps) - est                   # page time seen by that camera frame
        n = math.floor((page_seen - msg["page_time_ms"] / 1000.0) * fps + 1e-6)
        assert (msg["index"] + n) % len(frames) == s.loop_index_for_frame(k)


def test_show_after_loop_and_provider(cfg, frames):
    s = _studio(cfg, latency=1)
    mask = _panel_mask(s)
    calls = []

    def provider(i):
        calls.append(i)
        return frames[i]

    with pytest.raises(ValueError):
        s.play_loop(provider, 25.0)                                   # a provider needs n_frames
    s.play_loop(provider, 25.0, pattern_id=7, n_frames=5)
    assert calls                                                      # prepared ahead
    for _ in range(3):
        s.capture(noise=False)
    assert s.visible_pattern_id == 7 and s.last_loop_index is not None
    s.show(np.full_like(frames[0], 230), 9)
    a = s.capture(noise=False)
    assert s.last_loop_index is not None                              # latency: still the loop
    b = s.capture(noise=False)
    assert s.last_loop_index is None and s.visible_pattern_id == 9
    assert b.image[mask].mean() > a.image[mask].mean() + 20
    assert s.tv_loop_frame() is None and s.displayed_loop_index() is None


def test_loop_cache_bounded_and_refresh(cfg, frames):
    s = _studio(cfg, latency=0)
    s.loop_cache_frames = 2
    s.play_loop(frames, 25.0)
    mask = _panel_mask(s)
    first = [float(s.capture(noise=False).image[mask].mean()) for _ in range(5)]
    loop = s._current
    assert len(loop.cache) <= 2
    s.refresh()                                                       # truth edited: frames are rebuilt
    again = [float(s.capture(noise=False).image[mask].mean()) for _ in range(5)]
    assert np.allclose(first, again, atol=0.3)


def test_capture_time_with_loop(cfg, frames):
    s = _studio(cfg, latency=2)
    s.play_loop(frames, 25.0)
    s.capture()
    durations = []
    for _ in range(10):
        t0 = time.perf_counter()
        s.capture()
        durations.append(time.perf_counter() - t0)
    assert float(np.median(durations)) <= 0.150


def test_display_adapter_play_loop(cfg, frames):
    s = _studio(cfg, latency=0)
    display = SimulatedDisplay(s)
    asyncio.run(display.play_loop(frames, 25.0, pattern_id=-1))
    s.capture(noise=False)
    assert s.last_loop_index == 0 and s.visible_pattern_id == -1
    np.testing.assert_array_equal(s.displayed_tv_image(), frames[1])   # the TV is one frame ahead now


def test_loop_with_a_past_start_time_follows_the_last_show(cfg, frames):
    """A start time in the past sets the phase only: the loop replaces what is shown now, it is not hidden by it."""
    s = _studio(cfg, latency=2)
    for _ in range(10):
        s.capture(noise=False)
    s.show(np.full_like(frames[0], 230), 4)
    s.play_loop(frames, 25.0, 0.2, pattern_id=-1)
    assert s.displayed_loop_index() == math.floor((10 / 25 - 0.2) * 25 + 1e-6) % 5
    for k in range(10, 30):
        expected = s.loop_index_for_frame(k)
        s.capture(noise=False)
        assert s.last_loop_index == expected
        if k >= 12:                                                   # after the camera latency
            assert expected == _expected_index(k, 2, 25.0, 0.2, 25.0, 5)
    assert s.visible_pattern_id == -1
