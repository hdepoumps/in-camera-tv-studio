"""Entry point: python -m relay --server http://IP:8765 [options]. Defaults come from config/studio.yaml."""
from __future__ import annotations

import argparse
import logging
import signal
import sys
from typing import Optional, Sequence


def _camera(value: str) -> int | str:
    return int(value) if value.lstrip("-").isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m relay",
                                description="Laptop relay: camera (UVC) -> local analysis -> main PC.")
    p.add_argument("--server", required=True, help="address of the main PC, e.g. http://192.168.1.20:8765")
    p.add_argument("--config", default=None, help="configuration file (default: config/studio.yaml)")
    p.add_argument("--camera", type=_camera, default=None,
                   help="UVC camera index (or name) (default: capture.opencv.index)")
    p.add_argument("--backend", default=None, help="dshow | msmf | any (default: capture.opencv.backend)")
    p.add_argument("--quality", type=int, default=None, help="JPEG quality (default: capture.relay.jpeg_quality)")
    p.add_argument("--fps", type=float, default=None, help="frames per second (default: hardware.camera.fps)")
    p.add_argument("--analyze-every", type=int, default=None,
                   help="analyse one frame in N (default: capture.relay.analyze_every)")
    p.add_argument("--x5-folder", default=None, help="Insta360 X5 bracket export folder to watch")
    p.add_argument("--duration", type=float, default=None, help="stop automatically after N seconds (tests)")
    p.add_argument("-v", "--verbose", action="store_true", help="detailed log")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from relay.relay import Relay
    from studio.config import load_config

    cfg = load_config(args.config)
    relay = Relay(args.server, cfg, camera=args.camera, backend=args.backend, quality=args.quality, fps=args.fps,
                  analyze_every=args.analyze_every, x5_folder=args.x5_folder)
    signal.signal(signal.SIGINT, lambda *_: relay.stop())
    stats = relay.run(max_duration_s=args.duration)
    print("Relay stopped:", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
