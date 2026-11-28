"""Take safety, access key, alert recovery, bracket routing, TV page checks and cancellation (review wave 2)."""
from __future__ import annotations

import asyncio
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from studio.config import load_config
from studio.orchestrator import app as app_mod
from studio.orchestrator.access import CLOSE_ACCESS_DENIED, TOKEN_COOKIE, with_token
from studio.orchestrator.pilot import TEXT_COMMAND_WHILE_SHOOTING, Pilot
from studio.orchestrator.session import Session
from studio.orchestrator.tv import TVLink


@pytest.fixture
def cfg(tmp_path):
    return load_config(use_local=False, overrides={
        "root": str(tmp_path), "ui": {"locale": "en"},
        "session": {"calibrations_folder": "calib", "lighting_folder": "lighting"}})


# ---------------------------------------------------------------------------
# No action changes what the TV shows during a take
# ---------------------------------------------------------------------------

class ShootingSequence:
    def __init__(self):
        self.shooting = True
        self.calls = []
        self.scene_id = None

    def current_calibration(self):
        return object()

    async def prepare_backdrop(self, scene_id):
        self.calls.append("prepare_backdrop")

    async def seating_and_recalibration(self):
        self.calls.append("seating")

    async def empty_calibration(self):
        self.calls.append("empty_calibration")

    async def calibrate_lens(self):
        self.calls.append("lens")


def _pilot(cfg, seq):
    ctx = types.SimpleNamespace(cfg=cfg, mode="simulation", session=Session(cfg, "simulation"), sequence=seq)
    ctx.get_sequence = lambda: seq
    return Pilot(ctx), ctx


@pytest.mark.parametrize("name,args", [("select_scene", {"scene_id": "s"}), ("recalibrate", {}),
                                       ("calibrate", {}), ("calibrate_lens", {}), ("capture_lighting", {}),
                                       ("lighting_test", {})])
def test_long_commands_refused_while_shooting(cfg, name, args):
    async def run():
        seq = ShootingSequence()
        pilot, ctx = _pilot(cfg, seq)
        ctx.session.set_recording(True, 1.0, "take.mp4")
        ctx.session.change_state("ready", force=True)
        ctx.session.change_state("shooting")
        ctx.session.alert("stream_lost", "x", blocking=True)   # an alert during the take...
        assert ctx.session.state == "alert"
        assert not ctx.session.transition_allowed("empty_calibration")   # ...does not open the calibration
        r = await pilot.execute(name, args)
        await pilot.wait()
        return r, seq
    r, seq = asyncio.run(run())
    assert not r["ok"] and seq.calls == [], (r, seq.calls)
    assert "Stop the take" in r["message"]


def test_sequence_refuses_backdrop_and_calibration_while_shooting(cfg):
    from studio.orchestrator.sequence import CalibrationError, CalibrationSequence, TEXT_NOT_WHILE_SHOOTING
    seq = CalibrationSequence.__new__(CalibrationSequence)
    seq.cfg = cfg
    seq._shoot_thread = types.SimpleNamespace(is_alive=lambda: True)
    for coro in (seq.prepare_backdrop("s"), seq.empty_calibration(), seq.seating_and_recalibration(),
                 seq.calibrate_lens()):
        with pytest.raises(CalibrationError) as err:
            asyncio.run(coro)
        assert err.value.text == TEXT_NOT_WHILE_SHOOTING


# ---------------------------------------------------------------------------
# Blocking alerts are tracked and cleared
# ---------------------------------------------------------------------------

def test_alert_cleared_returns_to_the_take_and_its_light(cfg):
    s = Session(cfg, "real")
    s.set_recording(True, 0.0, "take.mp4")
    s.change_state("ready", force=True)
    s.set_backdrop(True, "scene")
    s.change_state("shooting")
    s.set_light("green")
    s.alert("tv_disconnected", "TV gone", blocking=True)
    s.set_light("red")
    s.alert("relay_disconnected", "relay gone", blocking=True)
    assert s.state == "alert" and set(s.active_alerts) == {"tv_disconnected", "relay_disconnected"}
    assert not s.clear_alert("tv_disconnected", restore_light=True)   # the relay alert is still active
    assert s.state == "alert" and s.light == "red"
    assert s.clear_alert("relay_disconnected", restore_light=True)
    assert s.state == "shooting" and s.light == "green" and not s.active_alerts
    assert not s.clear_alert("never_raised")


def test_tv_page_drop_during_a_take_recovers(cfg):
    """A TV page drop then a full-screen reconnection during a take: back to shooting with the green light."""
    app = app_mod.create_app(cfg, "real")
    ctx = app.state.context
    s = ctx.session
    seq = types.SimpleNamespace(shooting=True, backdrop_shown=True, scene_id="scene", selector=None)
    ctx.sequence = seq
    s.set_recording(True, 0.0, "take.mp4")
    s.change_state("ready", force=True)
    s.set_backdrop(True, "scene")
    s.change_state("shooting")
    s.set_light("green")
    ctx.tv_link.requested_id = -1
    ctx._tv_state("disconnected", {})
    assert s.state == "alert" and s.light == "red"
    ctx._tv_ready(None)                                        # tv.ready: full screen, panel size
    ctx._tv_restored({"type": "tv.play_loop"})                 # the loop is shown again
    assert s.state == "shooting" and s.light == "green" and s.backdrop_on_tv


def test_reloaded_tv_page_not_full_screen_is_a_blocking_alert(cfg):
    """A reloaded TV page that lost its full screen gets the backdrop back but raises a blocking alert (the
    backdrop is shifted under the browser bar); full screen again clears it."""
    from studio.orchestrator.tv import TVNotReady, TEXT_TV_WRONG_SIZE
    app = app_mod.create_app(cfg, "real")
    ctx = app.state.context
    s = ctx.session
    ctx.sequence = types.SimpleNamespace(shooting=True, backdrop_shown=True, scene_id="scene", selector=None)
    s.set_recording(True, 0.0, "take.mp4")
    s.change_state("ready", force=True)
    s.set_backdrop(True, "scene")
    s.change_state("shooting")
    s.set_light("green")
    ctx.tv_link.requested_id = -1
    ctx._tv_state("disconnected", {})
    ctx._tv_ready(TVNotReady(TEXT_TV_WRONG_SIZE, w=3840, h=2000, ew=3840, eh=2160))
    ctx._tv_restored({"type": "tv.play_loop"})
    assert s.state == "alert" and "tv_not_ready" in s.active_alerts and s.light == "red"
    assert not any("reconnected" in i.text for i in s.instructions)
    ctx._tv_ready(None)                                        # F pressed: full screen again
    assert "tv_not_ready" not in s.active_alerts
    ctx._tv_restored({"type": "tv.play_loop"})
    assert s.state == "shooting" and s.light == "green"


def test_tv_link_runs_the_size_check_on_every_ready(cfg):
    link = TVLink(cfg)
    seen = []
    link.on_ready = seen.append

    class WS:
        def __init__(self, msgs):
            self.msgs = list(msgs)
            self.query_params = {}
            self.sent = []

        async def accept(self):
            pass

        async def receive_json(self):
            from starlette.websockets import WebSocketDisconnect
            if not self.msgs:
                raise WebSocketDisconnect()
            return self.msgs.pop(0)

        async def send_json(self, m):
            self.sent.append(m)

    ready_bad = {"type": "tv.ready", "width": 3840, "height": 2000, "dpr": 1, "fullscreen": False}
    ready_ok = {"type": "tv.ready", "width": 3840, "height": 2160, "dpr": 1, "fullscreen": True}
    asyncio.run(link.handle(WS([ready_bad, ready_ok])))
    assert len(seen) == 2 and seen[0] is not None and seen[1] is None


# ---------------------------------------------------------------------------
# Access key and Origin
# ---------------------------------------------------------------------------

def test_api_and_websockets_need_the_access_key(cfg):
    app = app_mod.create_app(cfg, "simulation", access_token="secret-key-0123456789")
    with TestClient(app) as c:
        assert c.get("/api/state").status_code == 401
        assert c.post("/api/command", json={"name": "stop"}).status_code == 401
        from starlette.websockets import WebSocketDisconnect
        for path in ("/ws/pilot", "/ws/tv?takeover=1", "/ws/relay", "/ws/stream"):
            with pytest.raises(WebSocketDisconnect) as err:
                with c.websocket_connect(path):
                    pass
            assert err.value.code == CLOSE_ACCESS_DENIED
        assert c.get("/pilot").status_code == 401                       # explains how to get the key
        # the console address sets the cookie and drops the key from the address bar
        r = c.get(with_token("/pilot", "secret-key-0123456789"), follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/pilot"
        assert "HttpOnly" in r.headers["set-cookie"] and "SameSite=Strict" in r.headers["set-cookie"]
        assert c.get("/api/state").status_code == 200                   # cookie kept by the client
        with c.websocket_connect("/ws/pilot") as ws:
            assert ws.receive_json()["type"] == "state"
    with TestClient(app) as c:                                          # the relay: key in the query
        assert c.get("/api/state?token=secret-key-0123456789").status_code == 200
        assert c.get("/api/state", headers={"X-Studio-Token": "secret-key-0123456789"}).status_code == 200
        assert c.get("/api/state?token=wrong").status_code == 401
        assert c.get("/api/state?token=%C3%A9").status_code == 401          # non-ASCII key: refused, no 500
        assert c.get("/pilot?token=%C3%A9").status_code == 401


def test_cross_site_requests_are_refused(cfg):
    app = app_mod.create_app(cfg, "simulation")
    with TestClient(app) as c:
        c.cookies.set(TOKEN_COOKIE, app.state.access_token)
        evil = {"Origin": "http://evil.example"}
        r = c.post("/api/command", content=json.dumps({"name": "stop"}), headers={**evil, "Content-Type": "text/plain"})
        assert r.status_code == 403
        from starlette.websockets import WebSocketDisconnect
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/ws/tv?takeover=1", headers=evil):
                pass
        # same origin, but a "simple" (text/plain) post: refused too
        r = c.post("/api/command", content=json.dumps({"name": "stop"}), headers={"Content-Type": "text/plain"})
        assert r.status_code == 415
        own = {"Origin": "http://testserver"}
        assert c.post("/api/command", json={"name": "stop"}, headers=own).status_code == 200
        assert c.get("/api/state", headers={"Origin": "http://localhost:5173"}).status_code == 200   # Vite dev


def test_bracket_upload_size_is_capped(cfg):
    small = cfg.model_copy(update={"network": cfg.network.model_copy(update={"max_upload_mb": 0.001})})
    app = app_mod.create_app(small, "simulation")
    with TestClient(app) as c:
        c.cookies.set(TOKEN_COOKIE, app.state.access_token)
        files = [("files", (f"b{i}.jpg", b"x" * 1000, "image/jpeg")) for i in range(3)]
        assert c.post("/api/lighting/brackets", files=files).status_code == 413


# ---------------------------------------------------------------------------
# Uploaded brackets feed the TV light measurement that waits for them
# ---------------------------------------------------------------------------

def _jpeg_bytes(stamp: str, exposure: tuple[int, int]) -> bytes:
    from PIL import ExifTags, TiffImagePlugin
    ex = Image.Exif()
    ifd = ex.get_ifd(ExifTags.IFD.Exif)
    ifd[ExifTags.Base.ExposureTime] = TiffImagePlugin.IFDRational(*exposure)
    ifd[ExifTags.Base.DateTimeOriginal] = stamp
    buf = io.BytesIO()
    Image.fromarray(np.full((16, 32, 3), 120, np.uint8)).save(buf, format="JPEG", exif=ex)
    return buf.getvalue()


def test_uploaded_brackets_go_to_the_waiting_transport_capture(cfg, tmp_path):
    from studio.lighting.validation import FolderHDRProvider
    app = app_mod.create_app(cfg, "real")
    ctx = app.state.context
    incoming = tmp_path / "incoming"
    provider = FolderHDRProvider(cfg, incoming)
    provider.waiting_for = "black"                       # the measurement waits for its first burst
    ctx._lighting_flow = types.SimpleNamespace(hdr_provider=provider)
    with TestClient(app) as c:
        c.cookies.set(TOKEN_COOKIE, app.state.access_token)
        files = [("files", (f"x5_{i}.jpg", _jpeg_bytes("2026:11:27 10:00:00", (1, 10 ** (i + 1))), "image/jpeg"))
                 for i in range(3)]
        r = c.post("/api/lighting/brackets", files=files)
        assert r.status_code == 200, r.text
        body = r.json()
    assert body["assigned_to"] == "black"
    written = sorted(p.name for p in incoming.iterdir())
    assert len(written) == 3 and all(n.endswith(".jpg") for n in written)
    assert len(provider.new_bursts()) == 1                # the provider sees one complete burst


# ---------------------------------------------------------------------------
# Cancel a Blender render
# ---------------------------------------------------------------------------

def test_cancel_stops_our_blender_process(cfg, tmp_path):
    """A running job is stopped within a poll step when cancelled (only our own process)."""
    import threading
    import time
    from studio.render.blender import BlenderEngine, BlenderError, TEXT_CANCELLED
    script = tmp_path / "slow.py"
    script.write_text("import time, sys\nfor i in range(60):\n    print(i, flush=True)\n    time.sleep(0.5)\n",
                      encoding="utf-8")
    engine = BlenderEngine(cfg, command=[sys.executable, str(script)])
    threading.Timer(1.0, engine.cancel).start()
    t0 = time.monotonic()
    with pytest.raises(BlenderError) as err:
        engine.run_job({"mode": "x"}, tmp_path / "job.json", tmp_path / "log.txt")
    assert err.value.text == TEXT_CANCELLED and time.monotonic() - t0 < 8.0
    with pytest.raises(BlenderError):                     # refused until reset
        engine.run_job({"mode": "x"}, tmp_path / "job.json", tmp_path / "log.txt")
    engine.reset_cancel()
    assert not engine.cancelled


def test_pilot_cancel_command(cfg):
    async def run():
        class Seq:
            shooting = False
            cancelled = done = False

            def current_calibration(self):
                return None

            async def calibrate_lens(self):
                await asyncio.sleep(30)

            def cancel(self):
                self.cancelled = True

            def cancel_done(self):
                self.done = True
        seq = Seq()
        pilot, ctx = _pilot(cfg, seq)
        await pilot.execute("calibrate_lens")
        await asyncio.sleep(0)
        r = await pilot.execute("cancel")
        return r, seq, pilot.busy
    r, seq, busy = asyncio.run(run())
    assert r["ok"] and seq.cancelled and seq.done and not busy


def test_old_renders_are_pruned(cfg, tmp_path):
    from studio.render.blender import BlenderEngine
    local = cfg.model_copy(update={"animation": cfg.animation.model_copy(
        update={"backdrops_folder": str(tmp_path / "bd"), "keep_renders": 2})})
    engine = BlenderEngine(local, command=["x"])
    root = engine.renders_root("scene")
    names = [f"2026010{i}-120000-abcdef-draft" for i in range(1, 6)]
    for n in names:
        (root / n).mkdir(parents=True)
        (root / n / "frame_00000.png").write_bytes(b"x")
    (root / "keep-me").mkdir()                               # not written by the engine: never touched
    used = tmp_path / "bd" / "scene" / "20260101-000000"
    used.mkdir(parents=True)
    (used / "plates_meta.json").write_text(json.dumps({"render": {"folder": str(root / names[0])}}),
                                           encoding="utf-8")
    deleted = {p.name for p in engine.prune_renders("scene")}
    assert deleted == {names[1], names[2]}
    assert {p.name for p in root.iterdir()} == {names[0], names[3], names[4], "keep-me"}


def test_disk_space_is_checked_before_rendering(cfg, tmp_path, monkeypatch):
    import shutil as _shutil
    from studio.render.blender import BlenderEngine, BlenderError, TEXT_DISK_FULL
    engine = BlenderEngine(cfg, command=["x"])
    monkeypatch.setattr(_shutil, "disk_usage", lambda p: types.SimpleNamespace(free=10 * 1024 ** 3))
    assert engine.check_disk_space(tmp_path / "r", 10, (3840, 3265)) > 0
    with pytest.raises(BlenderError) as err:
        engine.check_disk_space(tmp_path / "r", 250, (3840, 3265))   # ~16 GB needed
    assert err.value.text == TEXT_DISK_FULL


def test_pilot_cancel_stops_a_render_running_in_a_thread(cfg, tmp_path):
    """The real path: a Blender job runs in a worker thread (as `prepare_backdrop` does), the pilot cancels: the
    process is stopped, the flags are cleared only once the thread has really ended, the pilot is free again."""
    import time
    from studio.orchestrator.sequence import CalibrationSequence
    from studio.render.blender import BlenderEngine
    script = tmp_path / "slow.py"
    script.write_text("import time\nfor i in range(120):\n    print('frame', i, flush=True)\n    time.sleep(0.25)\n",
                      encoding="utf-8")
    engine = BlenderEngine(cfg, command=[sys.executable, str(script)])
    seq = CalibrationSequence.__new__(CalibrationSequence)
    seq.cfg, seq.blender_engine, seq._shoot_thread = cfg, engine, None
    import threading
    seq._abort, seq._cancelling, seq._threads, seq._threads_idle = threading.Event(), False, 0, threading.Condition()
    log = tmp_path / "blender.log"

    async def long_render():
        await seq._in_thread(engine.run_job, {"mode": "x"}, tmp_path / "job.json", log)
    seq.calibrate_lens = long_render
    seq.current_calibration = lambda: None

    async def run():
        pilot, ctx = _pilot(cfg, seq)
        await pilot.execute("calibrate_lens")
        await asyncio.sleep(1.5)
        assert engine.busy
        t0 = time.monotonic()
        r = await pilot.execute("cancel")
        return r, time.monotonic() - t0, pilot.busy
    r, seconds, busy = asyncio.run(run())
    assert r["ok"] and not busy and seconds < 15.0
    assert not engine.busy and not engine.cancelled and not seq._abort.is_set() and seq._threads == 0
    text = log.read_text(encoding="utf-8")
    assert "cancelled: process" in text and "frame 119" not in text
    size = log.stat().st_size
    time.sleep(0.6)
    assert log.stat().st_size == size                    # nothing written any more: the process has exited
