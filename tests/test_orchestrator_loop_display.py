"""Display side of the animated backdrops: the simulation display that plays loops (`SimulatedLoopDisplay`), the
presentation-time acknowledgement of the TV page (`tv.shown {id, page_time_ms}`) and the server clock injected into
`CalibrationSequence`."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import numpy as np
import pytest

from studio.config import load_config
from studio.orchestrator.tv import BACKDROP_ID, DualDisplay, SimulatedLoopDisplay, TVDisplay, TVLink
from studio.simulation import VirtualStudio

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("loop-display")
    return load_config(use_local=False, overrides={"animation": {"backdrops_folder": str(tmp / "backdrops")}})


def _loop_video(cfg, frames: int) -> tuple[str, list[np.ndarray]]:
    """A small TV loop written where the orchestrator serves prepared backdrops; returns (url, frames)."""
    from studio.config import project_path
    from studio.render.loops import encode_tv_loop
    W, H = cfg.hardware.tv.resolution_px
    imgs = []
    for k in range(frames):
        img = np.full((H, W, 3), 140, np.uint8)
        x0 = 400 + 200 * k
        img[600:1400, x0:x0 + 300] = (230, 180, 120)
        imgs.append(img)
    folder = project_path(cfg, cfg.animation.backdrops_folder) / "scene-x" / "20260101-000000"
    folder.mkdir(parents=True, exist_ok=True)
    encode_tv_loop(iter(imgs), folder / "tv_loop.mp4", 25.0, cfg)
    return "/api/backdrops/scene-x/20260101-000000/tv_loop.mp4?v=1", imgs


@needs_ffmpeg
def test_simulated_loop_display_plays_the_decoded_video_and_feeds_the_loop_clock(cfg):
    studio = VirtualStudio(cfg, seed=0)
    studio.noise_enabled = False
    url, imgs = _loop_video(cfg, 4)
    display = SimulatedLoopDisplay(studio, cfg)
    dual = DualDisplay(display, None, cfg)
    assert dual.server_time() == studio.studio_time and dual.loop_clock is display.loop_clock
    loop_id = asyncio.run(dual.play_loop(url, 4, 25.0, first_image=imgs[0]))
    assert loop_id < -1000 and loop_id != BACKDROP_ID
    assert display.decoded_frames == 4
    seen = []
    for _ in range(40):
        studio.capture()
        seen.append(studio.last_loop_index)
    assert set(i for i in seen if i is not None) == {0, 1, 2, 3}
    # the loop clock (pumped from the simulated page messages) predicts the frame on the TV
    t = studio.studio_time - 0.5 / 25
    assert display.loop_clock.ready
    assert display.loop_clock.index_at(t) == studio.displayed_loop_index(t)
    # show() stops the loop and its clock
    asyncio.run(dual.show(imgs[0], 5))
    assert display.loop_id is None and not display.loop_clock.ready


@needs_ffmpeg
def test_simulated_loop_display_shows_a_still_for_one_frame_or_long_loops(cfg):
    studio = VirtualStudio(cfg, seed=0)
    url, imgs = _loop_video(cfg, 2)
    display = SimulatedLoopDisplay(studio, cfg, max_frames=1)
    assert asyncio.run(display.play_loop(url, 2, 25.0, first_image=imgs[0])) == BACKDROP_ID
    assert display.loop_id is None
    missing = asyncio.run(display.play_loop("/api/backdrops/none/none/tv_loop.mp4", 1, 25.0, first_image=imgs[1]))
    assert missing == BACKDROP_ID


def test_tv_shown_uses_the_presentation_time_of_the_page():
    cfg = load_config(use_local=False)
    link = TVLink(cfg)
    now = [100.0]
    link.now = lambda: now[0]
    # page clock = server clock + 5000 s; the ping arrives 2 ms after it was sent
    link.pong({"type": "tv.ping", "page_time_ms": (100.0 - 0.002 + 5000.0) * 1000.0})
    now[0] = 101.0
    link.handle_message({"type": "tv.shown", "id": 7, "page_time_ms": (100.95 + 5000.0) * 1000.0})
    assert link.shown_times[7] == pytest.approx(100.95 + 0.002, abs=1e-6)
    link.handle_message({"type": "tv.shown", "id": 8})          # older page: the receive time
    assert link.shown_times[8] == 101.0
    assert TVDisplay(link, cfg).shown_time(7) == link.shown_times[7]


def test_sequence_uses_the_display_server_clock(cfg):
    from studio.orchestrator.sequence import CalibrationSequence
    from studio.orchestrator.storage import Storage

    class Clocked:
        def server_time(self):
            return 42.0

        async def show(self, image, pattern_id):
            pass

    seq = CalibrationSequence(cfg, None, Clocked(), None, Storage(cfg))
    assert seq.clock() == 42.0
    seq2 = CalibrationSequence(cfg, None, Clocked(), None, Storage(cfg), clock=lambda: 7.0)
    assert seq2.clock() == 7.0
