"""Access control of the orchestrator server (ARCHITECTURE.md §7): access key and Origin check.

The server listens on the local network (the laptop relay, the TV and the phone reach it), so every API route,
WebSocket and stream needs the ACCESS KEY of the session:

- the key is random (`new_token`); `python -m studio serve` keeps it in `network.token_file` (not committed, under
  data/) so that the TV page and the relay keep working after a restart, or uses `network.access_token` when set;
- the console prints the page addresses WITH the key (`/pilot?token=...`, `/tv?token=...`). Opening one sets the
  key as a cookie (HttpOnly, SameSite=Strict, so another web site cannot send it) and redirects to the address
  without the key; the pages then reach the API with that cookie (fetch, WebSocket, <video>, <img>);
- the relay passes the key in the query of its URLs (`--server http://IP:8765/?token=...`) or in the
  `X-Studio-Token` header;
- a request whose `Origin` header is not the server's own origin (or one of `network.allowed_origins`, e.g. the
  Vite development server) is refused, with or without the key;
- `network.require_token: false` turns the key off (development on a closed machine only).

Routes without the key: the page shells answer 401 with an explanation, the built web files (code, no data) are
served as is.
"""
from __future__ import annotations

import html
import secrets
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Optional
from urllib.parse import parse_qsl, urlencode

from studio.config import project_path
from studio.contracts import Config
from studio.i18n import tr

TOKEN_COOKIE = "studio_token"
TOKEN_HEADER = b"x-studio-token"
TOKEN_QUERY = "token"
PROTECTED_PREFIXES = ("/api/", "/ws/", "/stream/", "/scene-files/")
# WebSocket close code of a refused handshake (sent before accept: the client sees an HTTP 403)
CLOSE_ACCESS_DENIED = 4401

TEXT_KEY_NEEDED_TITLE = "Access key needed"
TEXT_KEY_NEEDED = ("This studio server needs its access key. Open the address printed in the server console "
                   "(it ends with ?token=...) once on this device: the key is then remembered.")
TEXT_ORIGIN_REFUSED = "Request refused: it comes from another web site ({origin})."

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]


def new_token() -> str:
    return secrets.token_urlsafe(18)


def load_or_create_token(cfg: Config) -> str:
    """`network.access_token` when set, else the key stored in `network.token_file` (created when missing)."""
    net = cfg.network
    if net.access_token:
        return str(net.access_token)
    path = project_path(cfg, net.token_file)
    try:
        token = path.read_text(encoding="utf-8").strip()
        if len(token) >= 16:
            return token
    except OSError:
        pass
    token = new_token()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(token + "\n", encoding="utf-8")
    return token


def with_token(url: str, token: Optional[str]) -> str:
    """`url` with `?token=...` (unchanged when there is no key)."""
    if not token:
        return url
    return f"{url}{'&' if '?' in url else '?'}{urlencode({TOKEN_QUERY: token})}"


def _same(given: Optional[str], token: str) -> bool:
    """Constant-time comparison on UTF-8 bytes (`compare_digest` refuses non-ASCII str: a 500 instead of a 401)."""
    if not given:
        return False
    return secrets.compare_digest(str(given).encode("utf-8", "surrogatepass"), token.encode("utf-8"))


def _headers(scope: Scope) -> dict[bytes, bytes]:
    return {k.lower(): v for k, v in scope.get("headers") or []}


def _query(scope: Scope) -> dict[str, str]:
    return dict(parse_qsl((scope.get("query_string") or b"").decode("latin-1"), keep_blank_values=True))


def _cookie(headers: dict[bytes, bytes], name: str) -> Optional[str]:
    raw = headers.get(b"cookie")
    if not raw:
        return None
    c = SimpleCookie()
    try:
        c.load(raw.decode("latin-1"))
    except Exception:
        return None
    m = c.get(name)
    return None if m is None else m.value


class AccessGuard:
    """ASGI middleware: Origin check and access key (see the module docstring)."""

    def __init__(self, app: Any, *, token: Optional[str], cfg: Config, pages: Iterable[str],
                 locale: Callable[[], str] = lambda: "en"):
        self.app = app
        self.token = token or None
        self.cfg = cfg
        self.pages = {f"/{p}" for p in pages} | {"/"}
        self.locale = locale
        self.allowed_origins = {str(o).rstrip("/").lower() for o in (cfg.network.allowed_origins or [])}

    # -- checks ---------------------------------------------------------------
    def origin_ok(self, headers: dict[bytes, bytes], scheme: str) -> bool:
        origin = headers.get(b"origin")
        if origin is None:
            return True   # not a browser cross-site request (relay, curl, same-origin GET)
        o = origin.decode("latin-1").rstrip("/").lower()
        if o == "null":
            return False
        host = headers.get(b"host", b"").decode("latin-1").lower()
        own = {f"http://{host}", f"https://{host}", f"ws://{host}", f"wss://{host}"}
        return o in own or o in self.allowed_origins

    def key_of(self, scope: Scope, headers: dict[bytes, bytes]) -> Optional[str]:
        return (_query(scope).get(TOKEN_QUERY) or (headers.get(TOKEN_HEADER) or b"").decode("latin-1")
                or _cookie(headers, TOKEN_COOKIE))

    def key_ok(self, scope: Scope, headers: dict[bytes, bytes]) -> bool:
        if self.token is None:
            return True
        return _same(self.key_of(scope, headers), self.token)

    @staticmethod
    def protected(path: str) -> bool:
        return path.startswith(PROTECTED_PREFIXES)

    # -- responses --------------------------------------------------------------
    async def _http(self, send: Send, status: int, body: str, content_type: str = "text/plain; charset=utf-8",
                    headers: Optional[list[tuple[bytes, bytes]]] = None) -> None:
        data = body.encode("utf-8")
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", content_type.encode()), (b"content-length", str(len(data)).encode()),
                                (b"cache-control", b"no-store"), *(headers or [])]})
        await send({"type": "http.response.body", "body": data})

    def _key_page(self) -> str:
        loc = self.locale()
        t = lambda text: html.escape(tr(text, loc))   # noqa: E731
        return (f'<!doctype html><html lang="{html.escape(loc)}"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                f"<title>{t(TEXT_KEY_NEEDED_TITLE)}</title><style>body{{font-family:system-ui,sans-serif;"
                "background:#e9e4da;color:#2b2b2b;max-width:40rem;margin:3rem auto;padding:0 1rem;line-height:1.5}"
                f"</style></head><body><h1>{t(TEXT_KEY_NEEDED_TITLE)}</h1><p>{t(TEXT_KEY_NEEDED)}</p></body></html>")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = _headers(scope)
        path = str(scope.get("path") or "/")
        if not self.origin_ok(headers, str(scope.get("scheme", "http"))):
            origin = headers.get(b"origin", b"").decode("latin-1")
            if kind == "websocket":
                await send({"type": "websocket.close", "code": CLOSE_ACCESS_DENIED})
            else:
                await self._http(send, 403, tr(TEXT_ORIGIN_REFUSED, self.locale(), origin=origin))
            return
        if self.token is not None and kind == "http" and path in self.pages and scope.get("method") == "GET":
            query = _query(scope)
            given = query.pop(TOKEN_QUERY, None)
            if given is not None and _same(given, self.token):
                # remember the key in a cookie the other sites cannot send, then drop it from the address bar
                location = path + (f"?{urlencode(query)}" if query else "")
                cookie = (f"{TOKEN_COOKIE}={self.token}; Path=/; HttpOnly; SameSite=Strict; "
                          "Max-Age=31536000").encode("latin-1")
                await self._http(send, 303, "", headers=[(b"location", location.encode("latin-1")),
                                                          (b"set-cookie", cookie)])
                return
            if not self.key_ok(scope, headers):
                await self._http(send, 401, self._key_page(), "text/html; charset=utf-8")
                return
        elif self.protected(path) and not self.key_ok(scope, headers):
            if kind == "websocket":
                await send({"type": "websocket.close", "code": CLOSE_ACCESS_DENIED})
            else:
                await self._http(send, 401, tr(TEXT_KEY_NEEDED, self.locale()))
            return
        await self.app(scope, receive, send)


__all__ = ["AccessGuard", "TOKEN_COOKIE", "TOKEN_HEADER", "TOKEN_QUERY", "CLOSE_ACCESS_DENIED", "new_token",
           "load_or_create_token", "with_token"]
