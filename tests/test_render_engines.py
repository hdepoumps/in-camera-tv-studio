"""Tests of the render engines (studio.render.engines)."""
from __future__ import annotations

import asyncio
import json
import threading

import cv2
import numpy as np
import pytest

from studio.config import load_config
from studio.contracts import CameraModel, RenderEngine, TVPose
from studio.render.engines import BrowserEngine, PlanarEngine, decode_render_result
from studio.render.planar import render_planar_scene

SCENE = {"version": 1, "id": "mini", "background": {"type": "gradient", "top": "#d0e0f0", "bottom": "#f0e0c0"},
         "lights": [{"type": "ambient", "color": "#ffffff", "intensity": 1.0}],
         "objects": [{"id": "p", "type": "plane", "position": [0, 0.2, -1], "size": [0.5, 0.5],
                      "material": {"color": "#a06040"}}]}


def camera_pose():
    cam = CameraModel(width=108, height=192, K=[[320, 0, 53.5], [0, 320, 95.5], [0, 0, 1]])
    pose = TVPose(rvec=[np.pi, 0, 0], tvec=[0.0, 0.15, 2.0])   # R = diag(1, −1, −1), C = (0, 0.15, 2)
    return cam, pose


def encode(rgb_u8: np.ndarray, depth: np.ndarray) -> tuple[bytes, bytes]:
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    assert ok
    return png.tobytes(), depth.astype("<f4").tobytes()


def test_planar_engine_dict_and_file(tmp_path):
    cfg = load_config(use_local=False, overrides={"scenes": {"folder": str(tmp_path)}})
    cam, pose = camera_pose()
    engine = PlanarEngine(cfg)
    assert isinstance(engine, RenderEngine)
    engine.register_scene("memory", SCENE)
    rgb, depth = asyncio.run(engine.render("memory", "camera", cam, pose))
    ref_rgb, ref_depth = render_planar_scene(SCENE, cam, pose, "camera", cfg)
    np.testing.assert_array_equal(rgb, ref_rgb)
    np.testing.assert_array_equal(depth, ref_depth)

    (tmp_path / "mini").mkdir()
    (tmp_path / "mini" / "scene.json").write_text(json.dumps(SCENE), encoding="utf-8")
    rgb2, depth2 = asyncio.run(engine.render("mini", "tv", cam, pose, width=96, height=54))
    assert rgb2.shape == (54, 96, 3) and depth2.shape == (54, 96)
    with pytest.raises(FileNotFoundError):
        asyncio.run(engine.render("missing", "camera", cam, pose))


def test_browser_engine_round_trip():
    cfg = load_config(use_local=False)
    cam, pose = camera_pose()
    sent = []
    rng = np.random.default_rng(0)
    rgb_u8 = (rng.random((54, 96, 3)) * 255).astype(np.uint8)
    depth = rng.uniform(1, 10, (54, 96)).astype(np.float32)

    async def scenario():
        engine = BrowserEngine(None, cfg, timeout_s=5)

        async def fake_send(msg):
            sent.append(msg)
            png, d = encode(rgb_u8, depth)
            # The TV page answers later (POST /api/render/{job_id}).
            asyncio.get_running_loop().call_later(0.01, engine.receive_result, msg["job_id"], png, d)

        engine.send = fake_send
        assert isinstance(engine, RenderEngine)
        return await engine.render("backdrop", "tv", cam, pose, width=96, height=54), engine

    (rgb, d), engine = asyncio.run(scenario())
    msg = sent[0]
    assert msg["type"] == "render.request" and msg["scene_id"] == "backdrop" and msg["view"] == "tv"
    assert set(msg) == {"type", "job_id", "scene_id", "view", "camera", "pose", "tv", "width", "height", "margin_px"}
    assert msg["margin_px"] == 0
    assert msg["width"] == 96 and msg["height"] == 54
    assert msg["tv"] == {"resolution_px": [3840, 2160], "active_area_m": list(cfg.hardware.tv.active_area_m)}
    assert set(msg["camera"]) == {"width", "height", "K", "dist"} and set(msg["pose"]) == {"rvec", "tvec"}
    json.dumps(msg)
    np.testing.assert_allclose(rgb, rgb_u8.astype(np.float32) / 255, atol=1e-7)
    np.testing.assert_array_equal(d, depth)
    assert engine.pending_jobs == []


def test_browser_engine_result_from_another_thread():
    """The HTTP handler may deliver the result from another thread."""
    cfg = load_config(use_local=False)
    cam, pose = camera_pose()
    png, d = encode(np.full((4, 6, 3), 200, np.uint8), np.ones((4, 6), np.float32))

    async def scenario():
        engine = BrowserEngine(None, cfg, timeout_s=5)

        async def fake_send(msg):
            threading.Timer(0.02, engine.receive_result, args=(msg["job_id"], png, d)).start()

        engine.send = fake_send
        return await engine.render("s", "camera", cam, pose, width=6, height=4)

    rgb, depth = asyncio.run(scenario())
    assert rgb.shape == (4, 6, 3) and np.allclose(rgb, 200 / 255) and np.all(depth == 1)


def test_browser_engine_default_size_and_timeout():
    cfg = load_config(use_local=False)
    cam, pose = camera_pose()
    e = BrowserEngine(lambda msg: None, cfg)
    assert e.request_message("j", "s", "camera", cam, pose)["width"] == 108
    assert e.request_message("j", "s", "tv", cam, pose)["height"] == cfg.hardware.tv.resolution_px[1]

    async def silent(msg):
        pass

    engine = BrowserEngine(silent, cfg, timeout_s=0.05)
    with pytest.raises(TimeoutError):
        asyncio.run(engine.render("backdrop", "camera", cam, pose))
    assert engine.receive_result("unknown", b"", b"") is False
    assert engine.pending_jobs == []


def test_browser_engine_errors():
    cfg = load_config(use_local=False)
    cam, pose = camera_pose()

    async def scenario(mode):
        engine = BrowserEngine(None, cfg, timeout_s=5)

        async def fake_send(msg):
            loop = asyncio.get_running_loop()
            if mode == "error":
                loop.call_later(0.01, engine.report_error, msg["job_id"], "WebGL context lost")
            else:
                png, _ = encode(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), np.float32))
                loop.call_later(0.01, engine.receive_result, msg["job_id"], png, b"\x00" * 12)
        engine.send = fake_send
        return await engine.render("backdrop", "camera", cam, pose)

    with pytest.raises(RuntimeError, match="WebGL"):
        asyncio.run(scenario("error"))
    with pytest.raises(ValueError, match="Depth"):
        asyncio.run(scenario("size"))


def test_decode_render_result_row_order():
    rgb = np.zeros((3, 2, 3), np.uint8)
    rgb[0, 0] = (255, 0, 0)
    depth = np.arange(6, dtype=np.float32).reshape(3, 2)
    png, d = encode(rgb, depth)
    r, z = decode_render_result(png, d)
    np.testing.assert_allclose(r[0, 0], [1, 0, 0])     # RGB order, top row first
    assert z[0, 1] == 1 and z[2, 0] == 4
    with pytest.raises(ValueError):
        decode_render_result(b"not a png", d)
