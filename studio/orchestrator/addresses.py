"""Addresses of the main PC on the local network (to type on the laptop, the TV and the phone).

No packet is sent: the outgoing interface is found with a UDP socket that is only "connected" (no data), and the
host name is resolved locally.
"""
from __future__ import annotations

import socket
from typing import Optional

from studio.contracts import Config

# A private address used only to pick the outgoing interface (UDP connect sends nothing).
_PROBE_ADDRESS = ("10.255.255.255", 1)


def lan_addresses() -> list[str]:
    """IPv4 addresses of this machine on the local network (no loopback), most likely first."""
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(_PROBE_ADDRESS)
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(str(info[4][0]))
    except OSError:
        pass
    out: list[str] = []
    for a in found:
        if a and not a.startswith("127.") and a != "0.0.0.0" and a not in out:
            out.append(a)
    return out


def server_hosts(cfg: Config, host: Optional[str] = None) -> list[str]:
    """Host names to type on the other devices: the LAN addresses when the server listens on every interface."""
    host = host or cfg.network.host
    if host in ("0.0.0.0", "", "::"):
        return lan_addresses() or ["127.0.0.1"]
    return [host]


def page_urls(cfg: Config, page: str, host: Optional[str] = None, port: Optional[int] = None,
              token: Optional[str] = None) -> list[str]:
    """`http://<address>:<port>/<page>` for every address of `server_hosts` (with `?token=...` when given: the
    access key, `studio.orchestrator.access`)."""
    from .access import with_token
    port = port or cfg.network.port
    return [with_token(f"http://{h}:{port}/{page.lstrip('/')}", token) for h in server_hosts(cfg, host)]
