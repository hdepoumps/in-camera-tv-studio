"""Relay end to end: a real small local websockets server receives frames and analyses (fake source)."""
from __future__ import annotations

import json
import socket
import threading
import time

import cv2
import httpx
import numpy as np
import pytest
from PIL import ExifTags, Image, TiffImagePlugin
from websockets.sync.server import serve

from relay.__main__ import build_parser
from relay.relay import Relay, RelaySettings, X5Watcher, create_capture, LocalCapture
from relay.sender import HEADER_SIZE, parse_packet
from studio.config import load_config
from studio.contracts import Frame

H, W = 192, 108


class FakeSource:
    """Portrait frames: left half red, right half blue."""

    def __init__(self):
        self.n = 0
        self.opened = False

    def open(self):
        self.opened = True

    def read(self):
        img = np.zeros((H, W, 3), np.uint8)
        img[:, : W // 2] = (220, 20, 20)
        img[:, W // 2:] = (20, 20, 220)
        self.n += 1
        return Frame(image=img, t=time.monotonic(), index=self.n - 1)

    def close(self):
        self.opened = False


class TestServer:
    __test__ = False

    def __init__(self, port):
        self.received = {"/ws/stream": [], "/ws/relay": []}
        self.lock = threading.Lock()
        self.srv = serve(self._handler, "127.0.0.1", port, max_size=None, compression=None)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def _handler(self, conn):
        path = conn.request.path
        for m in conn:
            with self.lock:
                self.received.setdefault(path, []).append(m)

    def count(self, path):
        with self.lock:
            return len(self.received.get(path, []))

    def stop(self):
        self.srv.shutdown()
        self.thread.join(timeout=5)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(condition, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def cfg():
    return load_config(use_local=False, overrides={"capture": {"relay": {"reconnect_min_s": 0.1,
                                                                         "reconnect_max_s": 0.4}}})


def test_relay_to_server(cfg):
    port = free_port()
    relay = Relay(f"http://127.0.0.1:{port}", cfg, source=FakeSource(), fps=50, analyze_every=3,
                  code_reader=lambda im, c: 7)
    stats = {}
    thread = threading.Thread(target=lambda: stats.update(relay.run(max_duration_s=30)), daemon=True)
    thread.start()
    time.sleep(0.5)                      # the relay starts BEFORE the server: it must reconnect by itself
    server = TestServer(port)
    try:
        ok = wait_for(lambda: server.count("/ws/stream") >= 10 and server.count("/ws/relay") >= 3)
    finally:
        relay.stop()
        thread.join(timeout=10)
        server.stop()
    assert ok, {k: len(v) for k, v in server.received.items()}
    assert not thread.is_alive()

    packets = server.received["/ws/stream"]
    assert all(isinstance(m, bytes) and len(m) > HEADER_SIZE for m in packets)
    frames = [parse_packet(m) for m in packets]
    index = [f[0] for f in frames]
    ms = [f[1] for f in frames]
    assert index == sorted(index) and len(set(index)) == len(index)
    assert ms == sorted(ms) and ms[-1] > ms[0]
    img = cv2.cvtColor(cv2.imdecode(np.frombuffer(frames[0][2], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert img.shape == (H, W, 3)
    assert img[50, 10, 0] > 180 and img[50, 10, 2] < 60 and img[50, -10, 2] > 180

    messages = [json.loads(m) for m in server.received["/ws/relay"]]
    assert messages[0]["type"] == "relay.hello"
    assert set(messages[0]) == {"type", "camera", "resolution", "fps", "measured_fps"}
    assert messages[0]["resolution"] == [W, H] and messages[0]["fps"] == 50
    analyses = [m for m in messages if m["type"] == "relay.analysis"]
    assert len(analyses) >= 2
    for a in analyses:
        assert set(a) == {"type", "index", "t", "results"}
        assert a["index"] % 3 == 0
        assert a["results"]["pattern_code"] == 7
        assert {"flicker", "moire", "sharpness", "clipping"} <= set(a["results"])
    assert stats["stream_connections"] >= 1 and stats["frames"] >= 10


def test_reconnects_after_server_restart(cfg):
    port = free_port()
    server = TestServer(port)
    relay = Relay(f"http://127.0.0.1:{port}", cfg, source=FakeSource(), fps=50, analyze_every=5, code_reader=False)
    thread = threading.Thread(target=lambda: relay.run(max_duration_s=30), daemon=True)
    thread.start()
    try:
        assert wait_for(lambda: server.count("/ws/stream") >= 5)
        server.stop()
        server = TestServer(port)
        assert wait_for(lambda: server.count("/ws/stream") >= 5 and server.count("/ws/relay") >= 1)
        assert json.loads(server.received["/ws/relay"][0])["type"] == "relay.hello"   # sent again on reconnection
        assert relay.ws_stream.connections >= 2
    finally:
        relay.stop()
        thread.join(timeout=10)
        server.stop()


def _jpeg(path, t, taken):
    ex = Image.Exif()
    ifd = ex.get_ifd(ExifTags.IFD.Exif)
    ifd[ExifTags.Base.ExposureTime] = TiffImagePlugin.IFDRational(1, int(round(1 / t)))
    ifd[ExifTags.Base.DateTimeOriginal] = taken
    Image.fromarray(np.full((8, 16, 3), 100, np.uint8)).save(path, exif=ex)


def test_x5_watcher(tmp_path, cfg):
    _jpeg(tmp_path / "old.jpg", 1 / 100, "2026:11:27 09:00:00")   # already there at start: ignored
    requests = []

    def handler(req):
        requests.append(req.read())
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    watcher = X5Watcher(tmp_path, "http://pc:8765/api/lighting/brackets", cfg, RelaySettings(x5_stable_s=0.0),
                        client=client)
    watcher.seen.update(watcher.list_files())
    assert watcher.check() == 0
    for i, t in enumerate([1 / 1000, 1 / 250, 1 / 60, 1 / 15]):
        _jpeg(tmp_path / f"n{i}.jpg", t, f"2026:11:27 10:00:0{i}")
    assert watcher.check() == 1
    assert len(requests) == 1 and requests[0].count(b'name="files"') == 4 and b'name="times"' in requests[0]
    assert b"old.jpg" not in requests[0]
    assert watcher.check() == 0          # never sent twice


def test_x5_watcher_waits_for_stable_files(tmp_path, cfg):
    watcher = X5Watcher(tmp_path, "http://pc/api/lighting/brackets", cfg, RelaySettings(x5_stable_s=3600),
                        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    for i, t in enumerate([1 / 1000, 1 / 250, 1 / 60]):
        _jpeg(tmp_path / f"n{i}.jpg", t, f"2026:11:27 10:00:0{i}")
    assert watcher.check() == 0          # files too recent: wait for the export to finish


def test_capture_falls_back_to_local(cfg, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "studio.capture", None)   # module unavailable
    local = create_capture(cfg, 0, "dshow")
    assert isinstance(local, LocalCapture) and local.rotation == 0


def test_capture_uses_opencv_source_without_rotation(cfg, monkeypatch):
    import sys
    import types

    class StubOpenCVSource:   # stands for studio.capture.OpenCVSource (ARCHITECTURE.md §5)
        def __init__(self, index=0, backend="dshow", width=None, height=None, fps=None, rotation_deg=0):
            self.kw = dict(index=index, backend=backend, width=width, height=height, fps=fps,
                           rotation_deg=rotation_deg)

    monkeypatch.setitem(sys.modules, "studio.capture", types.SimpleNamespace(OpenCVSource=StubOpenCVSource))
    src = create_capture(cfg, 1, "msmf")
    assert isinstance(src, StubOpenCVSource)
    assert src.kw == {"index": 1, "backend": "msmf", "width": 1080, "height": 1920, "fps": 25.0, "rotation_deg": 0}
    assert create_capture(cfg, 1, "msmf", rotation_deg=90).kw["rotation_deg"] == 90


def test_command_line():
    a = build_parser().parse_args(["--server", "http://10.0.0.2:8765", "--camera", "1", "--fps", "30",
                                   "--analyze-every", "4", "--x5-folder", "D:/x5", "--quality", "90"])
    assert a.server == "http://10.0.0.2:8765" and a.camera == 1 and a.fps == 30 and a.analyze_every == 4
    assert a.x5_folder == "D:/x5" and a.quality == 90 and a.backend is None
