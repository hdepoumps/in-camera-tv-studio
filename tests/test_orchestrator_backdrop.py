"""Backdrop preparation in the orchestrator (ARCHITECTURE.md §11-12): Blender scenes through a fake BlenderEngine
(planar reference window renders), loop playback on the TV link (play_loop, loop_frame, ping / pong, reconnection),
the mp4 route with HTTP ranges, the display-to-capture latency, and the green light blocked without a backdrop."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
import types
from pathlib import Path

import numpy as np
import pytest

from studio.contracts import Calibration, Criterion, Frame, Pattern
from studio.orchestrator import sequence as seq_mod
from studio.orchestrator.distribution import Distributor
from studio.orchestrator.sequence import CalibrationSequence
from studio.orchestrator.session import Session
from studio.orchestrator.storage import Storage
from studio.orchestrator.tv import TVLink

import test_render_loops as rl
from test_orchestrator_sequence import FakeDisplay, FakeEngine, FakeSource, FakeStudio, cfg, make_fakes, rig  # noqa: F401

needs_ffmpeg = rl.needs_ffmpeg
BLENDER_SCENE = "loop-test"
STATIC_SCENE = "static-test"


# ---------------------------------------------------------------------------
# Rig with the real loop modules (Blender replaced by planar window renders)
# ---------------------------------------------------------------------------

class FakeBlender:
    """Stands in for studio.render.blender.BlenderEngine: same call, planar reference renders."""

    def __init__(self, cfg, scenes: Path, out: Path, available: bool = True):
        self.cfg, self.scenes, self.out, self._available = cfg, scenes, out, available
        self.calls = []
        self.on_progress = None

    def available(self):
        return self._available

    def render_window_sequence(self, scene_id, camera, pose, frames=None, preset="draft", relight=None,
                               out_folder=None, *, margin_px=None, scale=None, timeout_s=None):
        self.calls.append({"scene": scene_id, "preset": preset, "margin_px": margin_px, "relight": relight})
        section = json.loads((self.scenes / scene_id / "scene.json").read_text(encoding="utf-8"))["blender"]
        n = int(section["loop_frames"])
        seq = rl.make_sequence(self.cfg, self.out / f"render{len(self.calls)}", frames=n, scene_id=scene_id,
                               scenes=self.scenes, pose=pose)
        for k in range(n):
            if self.on_progress is not None:
                self.on_progress(k + 1, n)
        return seq.model_copy(update={"fps": float(section["fps"]), "preset": preset, "relight": relight})


class LoopDisplay:
    """A display with the TV page's extra capabilities (play_loop, idle)."""

    def __init__(self, source_state):
        self.state = source_state
        self.actions = []
        self.loop_clock = None

    async def show(self, image, pattern_id):
        self.actions.append(("show", pattern_id))
        self.state["tv"] = np.asarray(image)

    async def play_loop(self, url, frames, fps, first_image=None):
        self.actions.append(("play_loop", url, frames, fps))
        self.state["tv"] = np.asarray(first_image)
        return -1001

    async def idle(self):
        self.actions.append(("idle",))


class GreySource:
    def __init__(self, cfg):
        self.w, self.h = cfg.hardware.camera.resolution_px
        self.i = 0

    def open(self):
        pass

    def read(self):
        self.i += 1
        return Frame(image=np.full((self.h, self.w, 3), 120, np.uint8), t=self.i / 25.0, index=self.i)

    def close(self):
        pass


def write_scenes(root: Path) -> Path:
    scenes = root / "scenes"
    for sid, blender in ((BLENDER_SCENE, {"blend": "scene.blend", "loop_frames": 4, "fps": 25,
                                          "relight": {"key_light": "KEY_LIGHT", "world": True}}),
                         (STATIC_SCENE, None)):
        shutil.copytree(rl.SCENES / rl.SCENE_ID, scenes / sid)
        scene = json.loads((scenes / sid / "scene.json").read_text(encoding="utf-8"))
        scene["id"] = sid
        if blender:
            scene["blender"] = blender
        (scenes / sid / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    return scenes


@pytest.fixture
def loop_rig(tmp_path, monkeypatch):
    scenes = write_scenes(tmp_path)
    cfg_ = rl.small_cfg(tmp_path, scenes={"folder": str(scenes)}, recording={"folder": str(tmp_path / "videos")})
    art = rl.artifacts(cfg_)
    calib = Calibration(version=seq_mod.CALIBRATION_VERSION, date="2026-01-01T00:00:00", mode="simulation",
                        camera=art.camera, pose=art.pose, seam=art.seam,
                        criteria=[Criterion(name="geometry", ok=True, value=0.1, threshold=2.0)], ready=True)
    storage = Storage(cfg_)
    folder = storage.save(calib, {"mask": art.mask})
    seam_results = {"de": 0.4}

    real = seq_mod._module

    def module(name):
        if name == "studio.analysis.seam_check":
            return types.SimpleNamespace(
                check_seam=lambda frames, plate, seam, cfg, exclude=None: types.SimpleNamespace(
                    delta_e_mean=seam_results["de"], delta_e_p95=0.8, lab_bias=[0, 0, 0], sharpness_ratio=1.0,
                    pixels=100),
                seam_check_ok=lambda r, cfg: r.delta_e_mean < cfg.thresholds.delta_e_mean_max)
        return real(name)

    monkeypatch.setattr(seq_mod, "_module", module)
    session = Session(cfg_, "simulation")
    msgs = []
    session.subscribe(msgs.append)
    distributor = Distributor(GreySource(cfg_), cfg_, step_mode=True)
    distributor.start()
    state = {}
    display = LoopDisplay(state)
    blender = FakeBlender(cfg_, scenes, tmp_path / "renders")
    engine = FakeEngine()
    seq = CalibrationSequence(cfg_, distributor, display, engine, storage, session, mode="simulation",
                              blender_engine=blender, params={"post_workers": 1, "backdrop_settle_s": 0.0})
    seq.calibration_path = folder
    seq.calibration = storage.load(folder)
    seq.arrays = storage.load_arrays(seq.calibration)
    yield types.SimpleNamespace(seq=seq, session=session, msgs=msgs, display=display, blender=blender, engine=engine,
                                cfg=cfg_, stamp=folder.name, tmp=tmp_path, seam=seam_results)
    if seq.backdrop is not None:
        seq.backdrop.close()
    seq.stop_now()
    distributor.stop()


@needs_ffmpeg
def test_prepare_backdrop_blender_scene(loop_rig):
    r = loop_rig
    comp = asyncio.run(r.seq.prepare_backdrop(BLENDER_SCENE))
    assert len(r.blender.calls) == 1 and r.blender.calls[0]["preset"] == seq_mod.DEFAULT_BLENDER_PRESET
    assert r.blender.calls[0]["margin_px"] == r.seq.blur_model(r.seq.calibration).tv_margin_px()
    assert r.engine.calls == []                                   # no three.js / planar render
    folder = Path(r.cfg.animation.backdrops_folder) / BLENDER_SCENE / r.stamp
    assert (folder / "tv_loop.mp4").exists() and (folder / "plates.npy").exists()
    play = [a for a in r.display.actions if a[0] == "play_loop"]
    assert play and play[-1][1].startswith(f"/api/backdrops/{BLENDER_SCENE}/{r.stamp}/tv_loop.mp4")
    assert play[-1][2:] == (4, 25.0)
    # progress of the "backdrop" step: render % then preparation %
    details = [m["state"]["steps"] for m in r.msgs if m["type"] == "state"]
    texts = {s.get("detail", "") for steps in details for s in steps if s["key"] == "backdrop"}
    assert any(t.startswith("render 100 %") for t in texts) and any(t.startswith("preparation 100 %") for t in texts)
    # animated compositor driven by the selector
    assert comp.animated and comp.frames == 4 and comp.index_selector is r.seq.selector
    w, h = r.cfg.hardware.camera.resolution_px
    out = comp.compose(Frame(image=np.zeros((h, w, 3), np.uint8), t=1.0, index=0))
    assert out.shape == (h, w, 3) and out[0].mean() > 50            # extension above the seam
    # the backdrop is on the TV: the light is green
    st = r.session.state_json()
    assert r.session.backdrop_on_tv and st["light"] == "green", st["criteria"]
    assert next(c for c in st["criteria"] if c["name"] == "backdrop")["ok"]
    assert any(m["type"] == "measurements" and "backdrop_loop" in m["measurements"] for m in r.msgs)

    # prepared again (same calibration): the render and the post-processing are reused
    asyncio.run(r.seq.prepare_backdrop(BLENDER_SCENE))
    assert len(r.blender.calls) == 1
    assert r.seq.backdrop.reused == {"tv": True, "plates": True}
    texts = [m.get("text", "") for m in r.msgs if m["type"] == "instruction"]
    assert any("the stored render is reused" in t for t in texts)


@needs_ffmpeg
def test_seam_check_uses_the_selected_loop_frames(loop_rig):
    r = loop_rig
    r.seam["de"] = 3.0                                             # the filmed seam does not match
    asyncio.run(r.seq.prepare_backdrop(BLENDER_SCENE))
    crit = next(c for c in r.seq.calibration.criteria if c.name == "seam_match")
    assert not crit.ok and r.session.light == "red"


def test_static_scene_keeps_the_planar_path(loop_rig):
    r = loop_rig
    asyncio.run(r.seq.prepare_backdrop(STATIC_SCENE))
    assert r.blender.calls == [] and [c[1] for c in r.engine.calls] == ["tv", "camera"]
    assert r.seq.backdrop is None and not getattr(r.seq.compositor, "animated", False)
    assert r.display.actions[-1] == ("show", -1)
    assert r.session.backdrop_on_tv


def test_blender_missing_falls_back_to_the_simplified_scene(loop_rig):
    r = loop_rig
    r.blender._available = False
    asyncio.run(r.seq.prepare_backdrop(BLENDER_SCENE))
    assert r.blender.calls == [] and len(r.engine.calls) == 2
    texts = [m.get("text", "") for m in r.msgs if m["type"] == "instruction"]
    assert any(t.startswith("Blender is not available") for t in texts)


# ---------------------------------------------------------------------------
# Green light and TV display with the doubles of test_orchestrator_sequence
# ---------------------------------------------------------------------------

class IdleDisplay(FakeDisplay):
    def __init__(self, studio):
        super().__init__(studio)
        self.idles = 0

    async def idle(self):
        self.idles += 1
        self.studio.ids.append("idle")


def test_green_light_blocked_without_backdrop(rig):
    rig.seq.display = IdleDisplay(rig.studio)
    asyncio.run(rig.seq.empty_calibration())
    assert rig.studio.ids[-1] == "idle"                 # after the calibration: idle grey, not the last pattern
    assert rig.session.light == "orange" and rig.session.requested_light == "green"
    texts = [m.get("text", "") for m in rig.msgs if m["type"] == "instruction"]
    assert any(t.startswith("No backdrop on the TV: choose a scene") for t in texts)
    calib = asyncio.run(rig.seq.seating_and_recalibration())
    assert calib.ready                                  # every measurement is good...
    assert rig.session.light != "green" and rig.session.state != "ready"   # ...but no backdrop: not ready
    assert {"type": "ready_to_shoot"} not in rig.msgs
    assert rig.studio.ids[-1] == "idle"                 # never left on the black / last pattern
    crit = next(c for c in rig.session.state_json()["criteria"] if c["name"] == "backdrop")
    assert not crit["ok"] and crit["message"]
    texts = [m.get("text", "") for m in rig.msgs if m["type"] == "instruction"]
    assert any(t.startswith("Choose a scene: the backdrop must be on the TV") for t in texts)
    # the scene is chosen afterwards: backdrop on the TV -> green light and ready to shoot
    asyncio.run(rig.seq.prepare_backdrop("fanfa-test"))
    assert rig.studio.ids[-1] == -1
    assert rig.session.light == "green" and rig.session.state == "ready"
    assert {"type": "ready_to_shoot"} in rig.msgs


def test_tv_goes_idle_when_the_calibration_fails(rig):
    rig.seq.display = IdleDisplay(rig.studio)
    rig.state["pattern_timeout"] = 7                    # the black pattern is never seen
    with pytest.raises(Exception):
        asyncio.run(rig.seq.empty_calibration())
    assert rig.studio.ids[-1] == "idle"


def test_patterns_hide_the_backdrop(rig):
    async def run():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
        assert rig.session.backdrop_on_tv
        await rig.seq.acquire(Pattern(20, "flat", "flat", np.zeros((108, 192, 3), np.uint8), meta={"rgb": [0] * 3}))
        assert not rig.session.backdrop_on_tv and rig.session.light != "green"
    asyncio.run(run())


# ---------------------------------------------------------------------------
# Display-to-capture latency
# ---------------------------------------------------------------------------

def test_latency_measured_from_the_first_code_frame(rig, monkeypatch):
    """Frames carry their code in pixel (0, 0); the pattern appears 3 frames after tv.shown."""
    studio = rig.studio
    shown = {"id": None, "at": None}

    class CodeDisplay(FakeDisplay):
        async def show(self, image, pattern_id):
            await super().show(image, pattern_id)
            shown["id"], shown["at"] = pattern_id, studio.index

    def read(self):
        studio.index += 1
        img = np.zeros((100, 60, 3), np.uint8)
        visible = shown["at"] is not None and studio.index > shown["at"] + 3
        img[0, 0, 0] = shown["id"] if visible else 99
        time.sleep(0.01)
        return Frame(image=img, t=time.monotonic() - 500.0, index=studio.index)   # a camera clock 500 s behind

    monkeypatch.setattr(FakeSource, "read", read)
    mods = make_fakes(rig.state)

    def wait_for_pattern(source, pattern_id, cfg, n_frames=None, timeout=None, code_required=True):
        frames = []
        while len(frames) < 3:
            f = source.read()
            if f is not None and f.image[0, 0, 0] == pattern_id:
                frames.append(f)
        return frames

    mods["studio.capture"] = types.SimpleNamespace(wait_for_pattern=wait_for_pattern)
    mods["studio.patterns.codes"] = types.SimpleNamespace(read_code=lambda img, cfg: int(img[0, 0, 0]))
    monkeypatch.setattr(seq_mod, "_module", lambda name: mods[name])
    rig.seq.display = CodeDisplay(studio)
    rig.distributor.flush = None

    async def run():
        for pid in (3, 4, 5):
            await rig.seq.acquire(Pattern(pid, "flat", "flat", np.zeros((4, 4, 3), np.uint8)), measure_latency=True)
    asyncio.run(run())
    assert len(rig.seq._latency_samples) == 3
    arrays = {}
    rig.seq._store_latency(arrays)
    assert "display_latency" in arrays and rig.seq.latency.count == 3
    # the code shows on the 4th frame read after tv.shown (>= 3 x 10 ms), whatever the camera clock offset
    assert 0.03 - 0.02 <= rig.seq.latency.latency_s < 0.5
    assert rig.seq.display_latency() == pytest.approx(rig.seq.latency.latency_s)


# ---------------------------------------------------------------------------
# TV link: play_loop, loop_frame, ping / pong, reconnection; mp4 route
# ---------------------------------------------------------------------------

class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_json(self, msg):
        self.sent.append(msg)


def test_play_loop_ack_loop_frames_and_reload():
    from studio.config import load_config
    cfg_ = load_config(use_local=False)

    async def run():
        link = TVLink(cfg_)
        events = []
        link.on_loop = events.append
        link.ws = FakeWS()
        task = asyncio.create_task(link.play_loop("/api/backdrops/s/x/tv_loop.mp4", 250, 25.0, timeout_s=2.0))
        while not link.ws.sent:
            await asyncio.sleep(0.01)
        msg = link.ws.sent[-1]
        assert msg["type"] == "tv.play_loop" and msg["frames"] == 250 and msg["fps"] == 25.0 and msg["id"] < -1000
        loop_id = msg["id"]
        link.handle_message({"type": "tv.loop_frame", "id": loop_id, "index": 0, "media_time": 0.0,
                             "page_time_ms": 1000.0})           # the first report acknowledges the start
        assert await task == loop_id and link.loop_playing
        # ping -> pong, the clock model is fed
        pong = link.pong({"type": "tv.ping", "page_time_ms": 1500.0})
        assert pong["type"] == "tv.pong" and pong["page_time_ms"] == 1500.0 and link.clock.ready
        link.handle_message({"type": "tv.loop_frame", "id": loop_id, "index": 12, "media_time": 0.48,
                             "page_time_ms": 1480.0})
        assert link.loop_clock.ready and link.loop_clock.count == 2
        link.handle_message({"type": "tv.loop_frame", "id": loop_id - 5, "index": 3, "page_time_ms": 1500.0})
        assert link.loop_clock.count == 2                    # another loop: ignored
        # the TV page reloads: the loop is sent again with a new id, the loop clock restarts
        link.ws = FakeWS()
        link.handle_message({"type": "tv.ready", "width": 3840, "height": 2160, "dpr": 1})
        assert await link.restore_display()
        again = link.ws.sent[-1]
        assert again["type"] == "tv.play_loop" and again["id"] != loop_id and again["url"] == msg["url"]
        assert link.loop_clock.loop_id == again["id"] and not link.loop_clock.ready
        assert events == ["started", "restarted"]
        # a still image replaces the loop
        t2 = asyncio.create_task(link.show(np.zeros((4, 4, 3), np.uint8), 5, timeout_s=2.0))
        while link.ws.sent[-1]["type"] != "tv.show_image":
            await asyncio.sleep(0.01)
        link.handle_message({"type": "tv.shown", "id": 5})
        await t2
        assert not link.loop_playing and link.loop_clock.loop_id is None and events[-1] == "stopped"

    asyncio.run(run())


def test_play_loop_ack_by_tv_shown_and_timeout():
    from studio.config import load_config
    from studio.orchestrator.tv import TVError
    cfg_ = load_config(use_local=False)

    async def run():
        link = TVLink(cfg_)
        link.ws = FakeWS()
        task = asyncio.create_task(link.play_loop("/x.mp4", 1, 25.0, timeout_s=2.0))
        while not link.ws.sent:
            await asyncio.sleep(0.01)
        link.handle_message({"type": "tv.shown", "id": link.ws.sent[-1]["id"]})
        await task
        with pytest.raises(TVError):
            await link.play_loop("/x.mp4", 1, 25.0, timeout_s=0.05)

    asyncio.run(run())


def test_ws_tv_answers_ping_and_serves_the_loop_with_ranges(tmp_path):
    from fastapi.testclient import TestClient
    from studio.config import load_config
    from studio.orchestrator.app import create_app
    cfg_ = load_config(use_local=False, overrides={"animation": {"backdrops_folder": str(tmp_path / "bd")},
                                                   "session": {"calibrations_folder": str(tmp_path / "c")}})
    folder = tmp_path / "bd" / "scene-a" / "20260101-000000"
    folder.mkdir(parents=True)
    data = bytes(range(256)) * 40
    (folder / "tv_loop.mp4").write_bytes(data)
    app = create_app(cfg_, "simulation")
    with TestClient(app) as client:
        client.cookies.set("studio_token", app.state.access_token)
        with client.websocket_connect("/ws/tv") as ws:
            ws.send_json({"type": "tv.ping", "page_time_ms": 1234.5})
            pong = ws.receive_json()
            assert pong["type"] == "tv.pong" and pong["page_time_ms"] == 1234.5
            assert isinstance(pong["server_time"], float)
        url = "/api/backdrops/scene-a/20260101-000000/tv_loop.mp4"
        full = client.get(url)
        assert full.status_code == 200 and full.content == data and full.headers["content-type"] == "video/mp4"
        assert full.headers.get("accept-ranges") == "bytes"
        part = client.get(url, headers={"Range": "bytes=100-199"})
        assert part.status_code == 206 and part.content == data[100:200]
        assert part.headers["content-range"] == f"bytes 100-199/{len(data)}"
        assert client.get("/api/backdrops/scene-a/20260101-000000/plates.npy").status_code == 404
        assert client.get("/api/backdrops/scene-a/..%2F..%2Fx/tv_loop.mp4").status_code == 404
        assert client.get("/api/backdrops/scene-b/20260101-000000/tv_loop.mp4").status_code == 404


class StillDisplay:
    def __init__(self):
        self.actions = []

    async def show(self, image, pattern_id):
        self.actions.append(("show", pattern_id, np.asarray(image).shape))


@needs_ffmpeg
def test_display_without_loop_playback_shows_frame_0(loop_rig):
    r = loop_rig
    r.seq.display = StillDisplay()
    comp = asyncio.run(r.seq.prepare_backdrop(BLENDER_SCENE))
    tv = r.cfg.hardware.tv.resolution_px
    assert r.seq.display.actions[-1] == ("show", -1, (tv[1], tv[0], 3))
    assert r.seq.selector.still and comp.select_index(5.0, None) == 0


def test_lens_calibration_restores_the_tv_and_invalidates_the_backdrop(rig, monkeypatch):
    rig.seq.display = IdleDisplay(rig.studio)

    async def prepare():
        await rig.seq.empty_calibration()
        await rig.seq.prepare_backdrop("fanfa-test")
    asyncio.run(prepare())
    assert rig.session.backdrop_on_tv and rig.seq.compositor is not None
    # failed lens calibration (no board seen): the backdrop comes back on the TV
    rig.seq.params["lens_timeout_s"] = 0.2
    with pytest.raises(Exception):
        asyncio.run(rig.seq.calibrate_lens())
    assert rig.studio.ids[-2:] == [30, -1] and rig.session.backdrop_on_tv
    # successful lens calibration: the plates belong to the old camera model -> dropped, TV idle, no green light
    monkeypatch.setattr(rig.seq, "_collect_charuco_views", lambda n: [np.zeros((4, 4, 3), np.uint8)] * 8)
    asyncio.run(rig.seq.calibrate_lens())
    assert rig.studio.ids[-2:] == [30, "idle"] and not rig.session.backdrop_on_tv
    assert rig.seq.compositor is None and rig.session.light != "green"


def test_tv_page_disconnection_clears_the_backdrop_until_it_is_restored(tmp_path):
    from studio.config import load_config
    from studio.orchestrator.app import create_app
    cfg_ = load_config(use_local=False, overrides={"session": {"calibrations_folder": str(tmp_path / "c")}})
    ctx = create_app(cfg_, "real").state.context
    ctx.session.set_backdrop(True, "scene-a")
    ctx.session.set_light("green")
    ctx._tv_state("disconnected", {})
    assert not ctx.session.backdrop_on_tv and ctx.session.light == "orange"
    ctx.sequence = types.SimpleNamespace(backdrop_shown=True, scene_id="scene-a", selector=None)
    ctx._tv_restored({"type": "tv.play_loop", "id": -1002})
    assert ctx.session.backdrop_on_tv and ctx.session.light == "green"
