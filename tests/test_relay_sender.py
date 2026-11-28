"""Relay: binary header, JPEG (channel order), URLs, bracket POST."""
from __future__ import annotations

import json

import cv2
import httpx
import numpy as np
import pytest

from relay.sender import (HEADER_SIZE, encode_jpeg, frame_header, frame_packet, parse_packet, post_brackets,
                          server_urls)


def red_blue(h=64, w=48):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (220, 20, 20)
    img[:, w // 2:] = (20, 20, 220)
    return img


def decode(jpeg):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def test_header():
    assert HEADER_SIZE == 8
    assert frame_header(1, 2) == b"\x01\x00\x00\x00\x02\x00\x00\x00"
    assert parse_packet(frame_header(2 ** 32 + 5, 2 ** 32 + 7) + b"xyz") == (5, 7, b"xyz")


def test_jpeg_is_rgb():
    img = red_blue()
    idx, ms, jpeg = parse_packet(frame_packet(img, 3, 40, 95))
    assert (idx, ms) == (3, 40)
    d = decode(jpeg)
    assert d.shape == img.shape
    assert d[10, 5, 0] > 180 and d[10, 5, 2] < 60      # left red
    assert d[10, -5, 2] > 180 and d[10, -5, 0] < 60    # right blue
    assert len(encode_jpeg(img, 50)) < len(encode_jpeg(img, 100))


def test_urls():
    u = server_urls("http://192.168.1.20:8765")
    assert u == {"stream": "ws://192.168.1.20:8765/ws/stream", "relay": "ws://192.168.1.20:8765/ws/relay",
                 "brackets": "http://192.168.1.20:8765/api/lighting/brackets"}
    assert server_urls("https://studio.local/")["stream"] == "wss://studio.local/ws/stream"
    assert server_urls("10.0.0.2:8765")["relay"] == "ws://10.0.0.2:8765/ws/relay"


def test_post_brackets(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"b{i}.jpg"
        p.write_bytes(b"JPEG" + bytes([i]))
        paths.append(p)
    received = []

    def handler(req: httpx.Request):
        received.append(req)
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        resp = post_brackets("http://pc:8765/api/lighting/brackets", paths, [0.001, 0.01, 0.1], client=client)
    assert resp.json() == {"ok": True}
    req = received[0]
    assert req.method == "POST" and req.url.path == "/api/lighting/brackets"
    assert req.headers["content-type"].startswith("multipart/form-data")
    body = req.read()
    assert body.count(b'name="files"') == 3
    for i in range(3):
        assert f'filename="b{i}.jpg"'.encode() in body and b"JPEG" + bytes([i]) in body
    start = body.index(b'name="times"')
    assert json.dumps([0.001, 0.01, 0.1]).encode() in body[start:]
    with pytest.raises(ValueError):
        post_brackets("http://pc/x", paths, [0.1], client=client)


def test_post_error_status_raises(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(b"x")
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        post_brackets("http://pc/api/lighting/brackets", [p], [0.01], client=client)


def test_server_urls_keep_the_access_key():
    """The address the server prints carries its access key: every relay URL keeps it (and only it)."""
    u = server_urls("http://192.168.1.20:8765/?token=AbC-12_x&other=1")
    assert u["stream"] == "ws://192.168.1.20:8765/ws/stream?token=AbC-12_x"
    assert u["relay"] == "ws://192.168.1.20:8765/ws/relay?token=AbC-12_x"
    assert u["brackets"] == "http://192.168.1.20:8765/api/lighting/brackets?token=AbC-12_x"
