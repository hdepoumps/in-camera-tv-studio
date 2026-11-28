"""Tests of the MJPEG preview stream (studio.compositing.preview)."""
from __future__ import annotations

import asyncio
import threading

import cv2
import numpy as np

from studio.compositing.preview import PreviewStream
from studio.contracts import Frame


def test_publish_and_generate():
    stream = PreviewStream(max_width=540, quality=80)
    assert PreviewStream.MEDIA_TYPE == "multipart/x-mixed-replace; boundary=frame"
    img = np.zeros((1920, 1080, 3), np.uint8)
    img[..., 0] = 200

    async def read(n):
        parts = []
        gen = stream.mjpeg_generator(poll_s=0.005, max_frames=n)

        async def publish_later():
            for i in range(n):
                await asyncio.sleep(0.02)
                stream.publish(Frame(image=img, t=0.0, index=i) if i else img)
        task = asyncio.create_task(publish_later())
        async for p in gen:
            parts.append(p)
        await task
        return parts

    parts = asyncio.run(read(2))
    assert len(parts) == 2
    p = parts[0]
    assert p.startswith(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ")
    header, body = p.split(b"\r\n\r\n", 1)
    length = int(header.split(b"Content-Length: ")[1])
    jpeg = body[:length]
    assert body[length:] == b"\r\n"
    dec = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape == (960, 540, 3)
    assert abs(int(dec[480, 270, 2]) - 200) <= 3          # BGR: RGB red is channel 2


def test_concurrent_publish():
    stream = PreviewStream(max_width=100)
    img = np.full((200, 100, 3), 90, np.uint8)
    threads = [threading.Thread(target=lambda: [stream.publish(img) for _ in range(20)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    count, jpeg = stream.latest()
    assert count == 80 and jpeg is not None


def test_streaming_response_with_fastapi():
    """The generator plugs into a FastAPI StreamingResponse."""
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from fastapi.testclient import TestClient

    stream = PreviewStream(max_width=64)
    stream.publish(np.full((128, 64, 3), 50, np.uint8))
    app = FastAPI()

    @app.get("/stream/preview.mjpg")
    def preview():
        return StreamingResponse(stream.mjpeg_generator(max_frames=1), media_type=PreviewStream.MEDIA_TYPE)

    with TestClient(app) as client:
        r = client.get("/stream/preview.mjpg")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
    assert r.content.startswith(b"--frame\r\n")
