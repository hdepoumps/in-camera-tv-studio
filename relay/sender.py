"""Sending to the main PC: JPEG frames on /ws/stream, JSON on /ws/relay, X5 brackets as POST /api/lighting/brackets.

- Binary frame: struct header "<II" (uint32 index, uint32 ms, little-endian, values taken modulo 2**32) + JPEG.
- `WSConnection`: dedicated sender thread, bounded queue (the oldest message is dropped when the network cannot
  keep up: capture never blocks), automatic reconnection with increasing backoff (doubled after each failure or
  lost connection, capped, reset only once a connection stayed up for `stable_s` while sending: a server that
  accepts then drops the connection does not cause a reconnection loop). A close code of `FATAL_CLOSE_CODES`
  (the server refuses the stream, e.g. capture.source is not "relay") is logged as an ERROR and stops the
  connection instead of reconnecting in a loop. Uses `websockets.sync.client.connect` (websockets 17) with
  `proxy=None` (local network, no system proxy) and `compression=None` (JPEG does not compress).
- Brackets: multipart/form-data with one "files" part per image (in order) and a "times" field holding the JSON
  list of exposure times in seconds.
"""
from __future__ import annotations

import collections
import json
import logging
import mimetypes
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import cv2
import numpy as np

HEADER_FORMAT = "<II"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
MASK_32 = 0xFFFFFFFF
STREAM_PATH = "/ws/stream"
RELAY_PATH = "/ws/relay"
BRACKETS_PATH = "/api/lighting/brackets"
# Close codes after which reconnecting is pointless (studio/orchestrator/app.py STREAM_REFUSED_CODE).
FATAL_CLOSE_CODES = {4003}
TOKEN_QUERY = "token"            # access key of the server (studio/orchestrator/access.py TOKEN_QUERY)
FATAL_HTTP_STATUS = {401, 403}   # handshake refused: missing / wrong access key, or another origin

log = logging.getLogger("relay.sender")


def frame_header(index: int, ms: int) -> bytes:
    return struct.pack(HEADER_FORMAT, int(index) & MASK_32, int(ms) & MASK_32)


def parse_packet(packet: bytes) -> tuple[int, int, bytes]:
    """(index, ms, jpeg) of a received binary frame."""
    index, ms = struct.unpack_from(HEADER_FORMAT, packet, 0)
    return index, ms, bytes(packet[HEADER_SIZE:])


def encode_jpeg(image_rgb: np.ndarray, quality: int) -> bytes:
    """JPEG of an RGB uint8 image (the BGR conversion for OpenCV happens here only)."""
    img = np.ascontiguousarray(image_rgb)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise IOError("JPEG encoding failed")
    return buf.tobytes()


def frame_packet(image_rgb: np.ndarray, index: int, ms: int, quality: int) -> bytes:
    return frame_header(index, ms) + encode_jpeg(image_rgb, quality)


def server_urls(server: str) -> dict[str, str]:
    """URLs derived from `http://IP:8765` (or `http://IP:8765/?token=KEY`, the address the server prints): stream
    and relay (WebSocket), brackets (HTTP). The access key of the server (studio/orchestrator/access.py) is kept in
    the query of every URL."""
    if "://" not in server:
        server = "http://" + server
    s = urlsplit(server.rstrip("/"))
    secure = s.scheme in ("https", "wss")
    ws = "wss" if secure else "ws"
    http = "https" if secure else "http"
    base = s.path.rstrip("/")
    token = dict(parse_qsl(s.query)).get(TOKEN_QUERY)
    query = urlencode({TOKEN_QUERY: token}) if token else ""
    return {
        "stream": urlunsplit((ws, s.netloc, base + STREAM_PATH, query, "")),
        "relay": urlunsplit((ws, s.netloc, base + RELAY_PATH, query, "")),
        "brackets": urlunsplit((http, s.netloc, base + BRACKETS_PATH, query, "")),
    }


class WSConnection:
    """Outgoing WebSocket connection with a sender thread, a bounded queue and reconnection with backoff.

    `on_connect` returns the messages sent first on every (re)connection (e.g. `relay.hello`).
    """

    def __init__(self, url: str, on_connect: Optional[Callable[[], Sequence[str | bytes]]] = None,
                 backoff_min_s: float = 0.5, backoff_max_s: float = 10.0, queue_max: int = 2,
                 open_timeout_s: float = 5.0, name: str = "", stable_s: float = 2.0):
        self.url = url
        self.name = name or url
        self.on_connect = on_connect
        self.backoff_min_s = backoff_min_s
        self.backoff_max_s = backoff_max_s
        self.open_timeout_s = open_timeout_s
        self.stable_s = float(stable_s)
        self._connected_at = 0.0
        self._queue: collections.deque = collections.deque(maxlen=max(1, int(queue_max)))
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ws: Any = None
        self.connected = False
        self.connections = 0
        self.sent = 0
        self.dropped = 0
        self.backoff_s = backoff_min_s
        self.refused: Optional[str] = None   # reason given by the server with a fatal close code

    def start(self) -> "WSConnection":
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name=f"ws-{self.name}", daemon=True)
            self._thread.start()
        return self

    def send(self, message: str | bytes) -> None:
        """Queue the message (never blocks). When the queue is full, the oldest message is dropped."""
        with self._cond:
            if len(self._queue) == self._queue.maxlen:
                self.dropped += 1
            self._queue.append(message)
            self._cond.notify()

    def send_json(self, obj: dict[str, Any]) -> None:
        self.send(json.dumps(obj, ensure_ascii=False))

    @property
    def pending(self) -> int:
        return len(self._queue)

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
        self._close_ws()

    # --- internals ---
    def _close_ws(self) -> None:
        ws, self._ws = self._ws, None
        self.connected = False
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _connect(self) -> bool:
        from websockets.sync.client import connect

        try:
            ws = connect(self.url, proxy=None, compression=None, open_timeout=self.open_timeout_s,
                         max_size=None, close_timeout=1)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in FATAL_HTTP_STATUS:
                self.refused = f"HTTP {status}"
                log.error("%s: the main PC refuses the access key (HTTP %s): start the relay with the address the "
                          "server prints (--server \"http://IP:8765/?token=...\"). Not reconnecting.", self.name,
                          status)
                self._stop.set()
                return False
            log.warning("%s: cannot connect (%s), retrying in %.1f s", self.name, exc, self.backoff_s)
            return False
        self._ws = ws
        self.connected = True
        self.connections += 1
        self._connected_at = time.monotonic()
        log.info("%s: connected", self.name)
        if self.on_connect is not None:
            try:
                for m in self.on_connect():
                    ws.send(m)
            except Exception as exc:
                log.warning("%s: greeting failed (%s)", self.name, exc)
                self._close_ws()
                return False
        return True

    def _drain_incoming(self) -> None:
        """Discard messages the server may send (keeps the receive queue from filling up)."""
        try:
            while True:
                self._ws.recv(timeout=0)
        except TimeoutError:
            pass

    def _wait_backoff(self) -> None:
        self._stop.wait(self.backoff_s)
        self.backoff_s = min(self.backoff_s * 2.0, self.backoff_max_s)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if self._ws is None:
                    if not self._connect():
                        self._wait_backoff()
                        continue
                with self._cond:
                    if not self._queue:
                        self._cond.wait(timeout=0.1)
                    message = self._queue.popleft() if self._queue and not self._stop.is_set() else None
                try:
                    if message is None:
                        self._drain_incoming()
                        continue
                    self._ws.send(message)
                    self.sent += 1
                    if time.monotonic() - self._connected_at >= self.stable_s:
                        self.backoff_s = self.backoff_min_s   # the link really works
                except Exception as exc:
                    code, reason = close_info(exc)
                    self._close_ws()
                    if code in FATAL_CLOSE_CODES:
                        self.refused = reason or f"close code {code}"
                        log.error("%s: the main PC refuses this connection (%s): not reconnecting", self.name,
                                  self.refused)
                        self._stop.set()
                        break
                    log.warning("%s: connection lost (%s), reconnecting in %.1f s", self.name, exc, self.backoff_s)
                    self._wait_backoff()
        finally:
            self._close_ws()


def close_info(exc: BaseException) -> tuple[Optional[int], str]:
    """(close code, reason) sent by the server, from a websockets `ConnectionClosed` (None otherwise)."""
    rcvd = getattr(exc, "rcvd", None)
    if rcvd is None:
        return None, ""
    return getattr(rcvd, "code", None), str(getattr(rcvd, "reason", "") or "")


def post_brackets(url: str, paths: Sequence[str | Path], times_s: Sequence[float], timeout_s: float = 60.0,
                  client: Any = None, extra_fields: Optional[dict[str, str]] = None):
    """POST multipart: "files" parts (one per image, in order) + "times" field (JSON list, seconds).

    Returns the httpx response; raises `httpx.HTTPError` on network failure or error status.
    """
    import httpx

    if len(paths) != len(times_s):
        raise ValueError("Expected as many exposure times as files")
    files = []
    for p in paths:
        p = Path(p)
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        files.append(("files", (p.name, p.read_bytes(), mime)))
    data = {"times": json.dumps([float(t) for t in times_s])}
    if extra_fields:
        data.update(extra_fields)
    if client is None:
        with httpx.Client(timeout=timeout_s, trust_env=False) as c:
            resp = c.post(url, files=files, data=data)
    else:
        resp = client.post(url, files=files, data=data)
    resp.raise_for_status()
    return resp
