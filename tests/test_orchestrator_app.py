"""FastAPI app (simulation mode, TestClient) and TV link. Sibling modules are replaced by doubles."""
from __future__ import annotations

import asyncio
import io
import json
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from studio.orchestrator.access import TOKEN_COOKIE
from studio.config import load_config
from studio.contracts import CameraModel, Frame, SetupResult, TVPose
from studio.orchestrator import app as app_mod
from studio.orchestrator.tv import TVError, TVLink, TVNotConnected, decode_depth, encode_png


@pytest.fixture
def cfg(tmp_path):
    scenes = tmp_path / "scenes"
    (scenes / "fanfa-test").mkdir(parents=True)
    (scenes / "fanfa-test" / "scene.json").write_text(json.dumps(
        {"id": "fanfa-test", "name": "Test", "brand": "fanfa", "description": "A test scene",
         "translations": {"fr": {"name": "Essai"}}}), encoding="utf-8")
    (scenes / "fanfa-test" / "tex.png").write_bytes(encode_png(np.zeros((2, 2, 3), np.uint8)))
    return load_config(use_local=False, overrides={
        "root": str(tmp_path), "ui": {"locale": "en"}, "scenes": {"folder": "scenes"},
        "session": {"calibrations_folder": "calib", "lighting_folder": "lighting"}})


class FakeVirtualStudio:
    def __init__(self, cfg, truth=None, seed=0):
        self.i = 0


class FakeSimSource:
    def __init__(self, studio):
        self.studio = studio

    def open(self):
        pass

    def read(self):
        self.studio.i += 1
        return Frame(image=np.full((8, 6, 3), 100, np.uint8), t=self.studio.i / 25, index=self.studio.i)

    def close(self):
        pass


class FakeSimDisplay:
    def __init__(self, studio):
        self.shown = []

    async def show(self, image, pattern_id):
        self.shown.append(pattern_id)


@pytest.fixture
def fake_modules(monkeypatch):
    calls = {}

    def compute(assumptions, cfg, camera=None, locale="en"):
        calls["calc"] = assumptions
        calls["locale"] = locale
        return SetupResult(head_on_tv_m=1.0, screen_top_min_m=1.4, screen_top_actual_m=1.5, head_margin_on_tv_m=0.1,
                           field_at_tv_m=(1.0, 1.8), seam_px=400, seam_pct=20, tv_blur_px=3, min_gap_2px_m=0.2,
                           min_gap_3px_m=0.3, table_hides_bottom=True, table_on_tv_m=0.2,
                           side_extension_needed=False, moire_verdict="ok")

    mods = {
        "studio.geometry.calculator": types.SimpleNamespace(compute=compute),
        "studio.simulation": types.SimpleNamespace(VirtualStudio=FakeVirtualStudio, SimulatedSource=FakeSimSource,
                                                   SimulatedDisplay=FakeSimDisplay),
    }

    def fake_module(name):
        if name in mods:
            return mods[name]
        raise ImportError(name)

    monkeypatch.setattr(app_mod, "_module", fake_module)
    return calls


@pytest.fixture
def client(cfg, fake_modules):
    app = app_mod.create_app(cfg, "simulation")
    with TestClient(app) as c:
        c.cookies.set(TOKEN_COOKIE, app.state.access_token)   # the page opened once with ?token=...
        c.ctx = app.state.context
        yield c


def test_pages_without_build(client):
    r = client.get("/pilot")
    assert r.status_code == 200 and "npm run build" in r.text and "not built" in r.text
    assert client.get("/", follow_redirects=False).status_code in (302, 307)
    for page in ("tv", "calculator", "gallery"):
        assert client.get(f"/{page}").status_code == 200


def test_pages_from_dist(cfg, fake_modules, tmp_path):
    dist = tmp_path / "web" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "tv.html").write_text("<html>tv page</html>", encoding="utf-8")
    (dist / "assets" / "main.js").write_text("console.log(1)", encoding="utf-8")
    app = app_mod.create_app(cfg, "simulation")
    with TestClient(app) as c:
        c.cookies.set(TOKEN_COOKIE, app.state.access_token)
        assert "tv page" in c.get("/tv").text
        assert c.get("/assets/main.js").text == "console.log(1)"
        assert c.get("/assets/../../secret").status_code == 404


def test_state_config_scenes(client):
    st = client.get("/api/state").json()
    assert st["mode"] == "simulation" and st["locale"] == "en"
    assert next(s for s in st["steps"] if s["key"] == "warmup")["status"] == "ok"   # no warm-up in simulation
    assert client.get("/api/config").json()["scenes"]["folder"] == "scenes"
    scenes = client.get("/api/scenes").json()
    assert scenes == [{"id": "fanfa-test", "name": "Test", "brand": "fanfa", "description": "A test scene",
                       "translations": {"fr": {"name": "Essai"}}}]
    assert client.get("/api/scenes/fanfa-test").json()["id"] == "fanfa-test"
    assert client.get("/api/scenes/nope").status_code == 404
    assert client.get("/api/scenes/a.b").status_code == 400
    assert client.get("/scene-files/fanfa-test/tex.png").status_code == 200
    assert client.get("/scene-files/../calib/x").status_code == 404


def test_i18n(client):
    fr = client.get("/api/i18n/fr").json()
    assert fr["You can start recording."] == "Tu peux lancer l'enregistrement."
    assert client.get("/api/i18n/en").json() == {}
    assert client.get("/api/i18n/de").status_code == 404
    assert client.get("/api/i18n/..").status_code in (400, 404)


def test_calculator(client, fake_modules):
    r = client.post("/api/calculator", json={"presenter_to_screen_m": 0.4})
    assert r.status_code == 200 and r.json()["moire_verdict"] == "ok"
    assert fake_modules["calc"].presenter_to_screen_m == 0.4 and fake_modules["locale"] == "en"
    client.post("/api/calculator?locale=fr", json={})
    assert fake_modules["locale"] == "fr"


def test_commands(client):
    r = client.post("/api/command", json={"name": "set_locale", "args": {"locale": "fr"}}).json()
    assert r == {"ok": True, "message": "Langue changée"}
    st = client.get("/api/state").json()
    assert st["locale"] == "fr" and st["steps"][0]["title"] == "Préchauffage de la TV"
    r = client.post("/api/command", json={"name": "check", "args": {"key": "battery", "value": True}}).json()
    assert r["ok"] and client.get("/api/state").json()["checks"]["battery"] is True
    r = client.post("/api/command", json={"name": "dance"}).json()
    assert r == {"ok": False, "message": "Commande inconnue : dance"}
    r = client.post("/api/command", json={"name": "set_locale", "args": {"locale": "xx"}}).json()
    assert not r["ok"]
    assert client.post("/api/command", json={"nope": 1}).status_code == 400
    r = client.post("/api/command", json={"name": "select_scene", "args": {"scene_id": "fanfa-test"}}).json()
    assert r["ok"] and client.get("/api/state").json()["scene_id"] == "fanfa-test"


def test_pattern_png_routes(client):
    assert client.get("/api/patterns/5.png").status_code == 404
    assert client.get("/api/tv/current.png").status_code == 404
    png = encode_png(np.zeros((4, 4, 3), np.uint8))
    url = client.ctx.tv_link.publish_png(5, png)
    assert url.startswith("/api/patterns/5.png?v=")
    assert client.get("/api/patterns/5.png").content == png
    client.ctx.tv_link.publish_png(-1, png)
    assert client.get("/api/tv/current.png").headers["content-type"] == "image/png"


def test_pilot_websocket_locale_switch(client):
    with client.websocket_connect("/ws/pilot") as ws:
        first = ws.receive_json()
        assert first["type"] == "state" and first["state"]["locale"] == "en"
        assert ws.receive_json()["type"] == "light"
        ws.send_json({"type": "command", "name": "set_locale", "args": {"locale": "fr"}})
        msg = ws.receive_json()
        while msg["type"] != "state":
            msg = ws.receive_json()
        assert msg["state"]["locale"] == "fr"
        ws.send_json({"type": "command", "name": "dance"})
        msg = ws.receive_json()
        while msg["type"] != "instruction":
            msg = ws.receive_json()
        assert msg == {"type": "instruction", "text": "Commande inconnue : dance", "level": "alert"}


def test_render_post(client):
    class Fut:
        def __init__(self):
            self.result = None

        def done(self):
            return self.result is not None

        def set_result(self, r):
            self.result = r

        def set_exception(self, e):
            self.result = e

    fut = Fut()
    client.ctx.tv_link._renders["job1"] = fut
    rgb = np.zeros((3, 4, 3), np.uint8)
    rgb[0, 0] = (255, 0, 0)
    depth = np.arange(12, dtype="<f4")
    r = client.post("/api/render/job1", files={"color": ("c.png", encode_png(rgb), "image/png"),
                                               "depth": ("d.bin", depth.tobytes(), "application/octet-stream")})
    assert r.status_code == 200
    color, d = fut.result
    assert color.shape == (3, 4, 3) and color[0, 0, 0] == 1.0
    np.testing.assert_array_equal(d, depth.reshape(3, 4))
    assert client.post("/api/render/unknown", files={"color": ("c", b"x")}).status_code == 404
    client.ctx.tv_link._renders["job2"] = Fut()
    bad = client.post("/api/render/job2", files={"color": ("c.png", encode_png(rgb), "image/png"),
                                                 "depth": ("d.bin", b"123", "application/octet-stream")})
    assert bad.status_code == 400


def test_brackets_validation(client):
    r = client.post("/api/lighting/brackets", files={"f1": ("a.jpg", b"x")}, data={"times": "0.01"})
    assert r.status_code == 400


def test_preview_mjpeg(client):
    client.ctx.preview.publish(np.full((8, 6, 3), 200, np.uint8))
    r = client.get("/stream/preview.mjpg?n=1")
    assert r.status_code == 200 and r.headers["content-type"].startswith("multipart/x-mixed-replace")
    jpeg = r.content.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0]
    assert Image.open(io.BytesIO(jpeg)).size == (6, 8)


def test_preview_raw_frames_in_simulation(client):
    client.ctx.get_distributor()
    r = client.get("/stream/preview.mjpg?n=2")
    assert r.content.count(b"--frame") == 2


def test_stream_ws_rejects_non_relay_source(client):
    from starlette.websockets import WebSocketDisconnect
    with client.websocket_connect("/ws/stream") as ws:
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_bytes()
    assert e.value.code == app_mod.STREAM_REFUSED_CODE


def test_relay_ws(client):
    with client.websocket_connect("/ws/relay") as ws:
        ws.send_json({"type": "relay.hello", "camera": "cam", "resolution": [1080, 1920], "fps": 25})
        ws.send_json({"type": "relay.analysis", "index": 3, "t": 0.1, "results": {"moire": 0.1}})
    assert client.ctx.session.measurements["relay"]["fps"] == 25


def test_simulation_display_and_sequence_wiring(client):
    seq = client.ctx.get_sequence()
    assert seq.mode == "simulation" and seq.distributor.step_mode
    asyncio.run(seq.display.show(np.zeros((4, 4, 3), np.uint8), 7))
    assert client.ctx.sim_display.shown == [7]
    assert client.ctx.tv_link.png(7) is not None   # published for the TV page even when it is not connected


def test_unknown_mode(cfg):
    with pytest.raises(ValueError):
        app_mod.create_app(cfg, "demo")


# ---------------------------------------------------------------------------
# TVLink with a fake WebSocket
# ---------------------------------------------------------------------------

class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_json(self, msg):
        self.sent.append(msg)


def test_tv_show_waits_for_ack(cfg):
    async def run():
        link = TVLink(cfg)
        with pytest.raises(TVNotConnected):
            await link.show(np.zeros((4, 4, 3), np.uint8), 3)
        link.ws = FakeWS()
        task = asyncio.create_task(link.show(np.zeros((4, 4, 3), np.uint8), 3, timeout_s=2.0))
        while not link.ws.sent:
            await asyncio.sleep(0.01)
        msg = link.ws.sent[0]
        assert msg["type"] == "tv.show_image" and msg["id"] == 3 and msg["url"].startswith("/api/patterns/3.png")
        link.handle_message({"type": "tv.shown", "id": 3})
        await asyncio.wait_for(task, 1.0)
        assert link.shown_id == 3
        with pytest.raises(TVError):
            await link.show(np.zeros((4, 4, 3), np.uint8), -1, timeout_s=0.05)
        assert link.ws.sent[-1]["url"].startswith("/api/tv/current.png")

    asyncio.run(run())


def test_tv_render_relay(cfg):
    async def run():
        link = TVLink(cfg)
        link._engine_tried = True   # no BrowserEngine: internal relay
        link.ws = FakeWS()
        cam = CameraModel(width=4, height=3, K=[[10, 0, 1.5], [0, 10, 1], [0, 0, 1]])
        task = asyncio.create_task(link.request_render("s", "camera", cam, TVPose(rvec=[3.14, 0, 0],
                                                                                  tvec=[0, 0, 2]), 4, 3))
        while not link.ws.sent:
            await asyncio.sleep(0.01)
        req = link.ws.sent[0]
        assert req["type"] == "render.request" and req["width"] == 4 and req["camera"]["width"] == 4
        assert req["tv"]["active_area_m"] == list(cfg.hardware.tv.active_area_m)
        assert link.pending_jobs() == [req["job_id"]]
        link.receive_render(req["job_id"], encode_png(np.zeros((3, 4, 3), np.uint8)),
                            np.ones(12, "<f4").tobytes())
        rgb, depth = await task
        assert rgb.shape == (3, 4, 3) and depth.shape == (3, 4)
        with pytest.raises(KeyError):
            link.receive_render("zzz", b"", b"")

    asyncio.run(run())


def test_decode_depth_size_check():
    with pytest.raises(ValueError):
        decode_depth(b"1234", 2, 2)


# ---------------------------------------------------------------------------
# One TV page at a time, re-show after a reload, full-screen check
# ---------------------------------------------------------------------------

def test_second_tv_page_is_refused_unless_it_takes_over(client):
    from starlette.websockets import WebSocketDisconnect
    from studio.orchestrator.tv import CLOSE_ALREADY_CONNECTED, CLOSE_REPLACED
    states = []
    link = client.ctx.tv_link
    previous = link.on_state
    link.on_state = lambda state, info: (states.append(state), previous(state, info))
    with client.websocket_connect("/ws/tv") as first:
        first.send_json({"type": "tv.ready", "width": 3840, "height": 2160, "dpr": 1, "fullscreen": True})
        with client.websocket_connect("/ws/tv") as second:          # a duplicate tab: refused, the first one stays
            with pytest.raises(WebSocketDisconnect) as e:
                second.receive_json()
            assert e.value.code == CLOSE_ALREADY_CONNECTED
        assert link.connected and "refused" in states
        with client.websocket_connect("/ws/tv?takeover=1") as third:   # explicit takeover: the first one is closed
            with pytest.raises(WebSocketDisconnect) as e:
                first.receive_json()
            assert e.value.code == CLOSE_REPLACED
            third.send_json({"type": "tv.ready", "width": 3840, "height": 2160, "dpr": 1, "fullscreen": True})
            assert "replaced" in states
    assert client.ctx.session.measurements["tv"]["state"] == "disconnected"


def test_tv_ready_restores_the_last_display(cfg):
    async def run():
        link = TVLink(cfg)
        link.ws = FakeWS()
        task = asyncio.create_task(link.show(np.zeros((4, 4, 3), np.uint8), -1, timeout_s=2.0))
        while not link.ws.sent:
            await asyncio.sleep(0.01)
        link.handle_message({"type": "tv.shown", "id": -1})
        await task
        # the TV page reloads: a new socket, tv.ready -> the backdrop is sent again (not the idle grey screen)
        link.ws = FakeWS()
        link.handle_message({"type": "tv.ready", "width": 3840, "height": 2160, "dpr": 1})
        assert await link.restore_display()
        assert link.ws.sent[-1]["type"] == "tv.show_image" and link.ws.sent[-1]["id"] == -1

    asyncio.run(run())


def test_tv_check_ready_requires_full_screen_at_panel_resolution(cfg):
    from studio.orchestrator.tv import TVDisplay, TVNotReady
    link = TVLink(cfg)
    with pytest.raises(TVNotConnected) as e:
        link.check_ready()
    assert "/tv" in str(e.value) and "<main PC>" not in str(e.value)
    link.ws = FakeWS()
    with pytest.raises(TVNotReady):
        link.check_ready()                                     # no tv.ready yet
    link.handle_message({"type": "tv.ready", "width": 3840, "height": 2030, "dpr": 1, "fullscreen": False})
    with pytest.raises(TVNotReady) as e:
        link.check_ready()                                     # maximised window: browser toolbar on top
    assert "3840x2030" in str(e.value) and e.value.text and e.value.params["eh"] == 2160
    link.handle_message({"type": "tv.ready", "width": 3840, "height": 2160, "dpr": 1.25})
    with pytest.raises(TVNotReady) as e:
        link.check_ready()
    assert e.value.params["pct"] == 125
    link.handle_message({"type": "tv.ready", "width": 3840, "height": 2160, "dpr": 1, "fullscreen": True})
    link.check_ready()
    with pytest.raises(TVNotReady):   # the Display refuses to show a pattern on a page that is not ready
        link.info["height"] = 2000
        asyncio.run(TVDisplay(link, cfg).show(np.zeros((4, 4, 3), np.uint8), 3))


def test_real_mode_refuses_the_simulation_source(cfg):
    real_cfg = cfg.model_copy(update={"capture": cfg.capture.model_copy(update={"source": "simulation"})})
    ctx = app_mod.Context(real_cfg, "real")
    with pytest.raises(app_mod.SourceError) as e:
        ctx.get_distributor()
    assert "--simulation" in str(e.value)
    from studio.i18n import tr
    assert "simulation" in tr(e.value.text, "fr")


def test_relay_hello_checks_resolution_and_frame_rate(client):
    with client.websocket_connect("/ws/relay") as ws:
        ws.send_json({"type": "relay.hello", "camera": "cam", "resolution": [1920, 1080], "fps": 25,
                      "measured_fps": 24.0})
        ws.send_json({"type": "relay.analysis", "index": 0, "t": 0.0, "results": {}})
    codes = {a["code"] for a in client.ctx.session.alerts}
    assert {"camera_resolution", "camera_fps"} <= codes
    assert client.ctx.session.measurements["relay"]["connected"] is False   # disconnected afterwards


def test_brackets_without_times_use_the_exif(client, monkeypatch):
    """The pilot page uploads the photos only: the exposure times come from their EXIF (latest burst)."""
    seen = {}
    real = app_mod._module

    def module(name):
        if name == "studio.lighting.insta360":
            return types.SimpleNamespace(group_bursts=lambda paths, cfg: [
                ([paths[0], paths[1]], [0.001, 0.004]), ([paths[1], paths[2]], [0.004, 0.016])])
        return real(name)

    monkeypatch.setattr(app_mod, "_module", module)

    async def process(paths, times, scene_id=None):
        seen["paths"], seen["times"] = [p.name for p in paths], times
        raise RuntimeError("stop here")

    seq = client.ctx.get_sequence()
    monkeypatch.setattr(seq, "process_brackets", process)
    files = [("files", (f"b{i}.jpg", b"x", "image/jpeg")) for i in range(3)]
    r = client.post("/api/lighting/brackets", files=files)
    assert r.status_code == 500 and seen["times"] == [0.004, 0.016]
    assert seen["paths"] == ["01_b1.jpg", "02_b2.jpg"]


def test_brackets_without_readable_times_are_refused(client):
    files = [("files", (f"b{i}.jpg", b"x", "image/jpeg")) for i in range(2)]
    r = client.post("/api/lighting/brackets", files=files)
    assert r.status_code == 400 and "xposure" in r.json()["detail"]
