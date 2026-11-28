"""MJPEG preview stream (/stream/preview.mjpg): camera return on the laptop.

`publish(img)` JPEG-encodes the latest frame (downscaled to `max_width`), thread-safe;
`mjpeg_generator()` feeds a FastAPI StreamingResponse:
    StreamingResponse(stream.mjpeg_generator(), media_type=PreviewStream.MEDIA_TYPE)
"""
from __future__ import annotations

import asyncio
import threading
from typing import AsyncIterator, Optional

import cv2
import numpy as np

from studio.contracts import Frame


class PreviewStream:
    BOUNDARY = "frame"
    MEDIA_TYPE = f"multipart/x-mixed-replace; boundary={BOUNDARY}"

    def __init__(self, max_width: int = 540, quality: int = 80):
        self.max_width = int(max_width)
        self.quality = int(quality)
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._count = 0

    @property
    def count(self) -> int:
        """Number of frames published so far."""
        return self._count

    def publish(self, img: np.ndarray | Frame) -> None:
        """Encode the RGB uint8 frame as JPEG and make it available to clients (callable from any thread)."""
        if isinstance(img, Frame):
            img = img.image
        h, w = img.shape[:2]
        if w > self.max_width:
            nh = max(1, int(round(h * self.max_width / w)))
            img = cv2.resize(img, (self.max_width, nh), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()
            self._count += 1

    def latest(self) -> tuple[int, Optional[bytes]]:
        """(number of published frames, latest JPEG or None)."""
        with self._lock:
            return self._count, self._jpeg

    @classmethod
    def part(cls, jpeg: bytes) -> bytes:
        header = (f"--{cls.BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                  f"Content-Length: {len(jpeg)}\r\n\r\n").encode("ascii")
        return header + jpeg + b"\r\n"

    async def mjpeg_generator(self, poll_s: float = 0.02, max_frames: Optional[int] = None) -> AsyncIterator[bytes]:
        """Yield one multipart part per new frame (polling every `poll_s`)."""
        seen = -1
        sent = 0
        while max_frames is None or sent < max_frames:
            count, jpeg = self.latest()
            if jpeg is not None and count != seen:
                seen = count
                sent += 1
                yield self.part(jpeg)
            else:
                await asyncio.sleep(poll_s)
