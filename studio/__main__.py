"""Studio command line.

    python -m studio serve [--simulation] [--port 8765] [--host 0.0.0.0]
    python -m studio calibrate --simulation [--scene ID] [--seed 0]
    python -m studio calculator [--gap 0.35] [--distance 2.0] [--camera-height 1.15] ...
    python -m studio patterns --out FOLDER
    python -m studio light-transport [--simulation] [--folder PATH]
    python -m studio lighting-test [--scenes A,B] [--simulation] [--folder PATH]

`--lang en|fr` (before the sub-command) chooses the language of printed messages (default: ui.locale).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from studio.config import load_config
from studio.contracts import Config, SetupAssumptions
from studio.i18n import tr

# short calculator options (on top of --<field> for every SetupAssumptions field)
CALCULATOR_ALIASES = {
    "presenter_to_screen_m": "--gap",
    "camera_to_presenter_m": "--distance",
    "camera_height_m": "--camera-height",
    "head_top_height_m": "--head",
    "table_height_m": "--table",
}

TEXT_SERVING = "Studio ({mode}): {pilot}  -  TV: {tv}  -  then /calculator and /gallery on the same device"
TEXT_RELAY_COMMAND = "On the laptop: python -m relay --server \"{url}\""
TEXT_REAL_CALIBRATION = ("The real calibration is started from the pilot console: python -m studio serve, then the "
                         "/tv page on the TV and /pilot on the laptop.")
TEXT_VERDICT = "Verdict, criterion by criterion:"
TEXT_THRESHOLD = "threshold {value}"
TEXT_READY = "Ready to shoot: {answer}"
TEXT_YES = "yes"
TEXT_NO = "no"
TEXT_CALIBRATION_PATH = "Calibration: {path}"
TEXT_NOT_SAVED = "(not saved: unusable geometry)"
TEXT_ASSUMPTIONS = "Assumptions: {values}"
TEXT_PATTERNS_WRITTEN = "{n} patterns written to {folder}"
TEXT_ERROR = "Error: {error}"
TEXT_LIGHT_FOLDER_NEEDED = ("Give the folder where the 360 camera brackets are exported (--folder PATH), or use "
                            "--simulation.")
TEXT_OPEN_TV_PAGE = "Open {url} on the TV (full screen); waiting for the TV page..."
TEXT_TV_PAGE_TIMEOUT = "The TV page did not connect within {s} s."
TEXT_SIM_DRY_RUN = ("Simulation: the virtual studio has no probe HDRI yet, using the built-in synthetic room "
                    "(dry run of the protocol, not a validation of the model).")
TEXT_TRANSPORT_SAVED = "TV light transport: {path}"
TEXT_ADDITIVITY = "Additivity (full white / sum of zones): {ratio}"
TEXT_MEASURING_TRANSPORT = "No TV light transport stored: measuring it first."
TEXT_REPORT_PATH = "Lighting test report: {path}"


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

def cmd_serve(args: argparse.Namespace, cfg: Config, lang: str) -> int:
    import uvicorn
    from studio.orchestrator.addresses import server_hosts
    from studio.orchestrator.app import SourceError, check_real_source, create_app
    mode = "simulation" if args.simulation else "real"
    if mode == "real":
        try:
            check_real_source(cfg)
        except SourceError as exc:
            print(tr(TEXT_ERROR, lang, error=tr(exc.text, lang, **exc.params)), file=sys.stderr)
            return 2
    from studio.orchestrator.access import load_or_create_token, with_token
    token = load_or_create_token(cfg) if cfg.network.require_token else None
    app = create_app(cfg, mode, access_token=token)
    host = args.host or cfg.network.host
    port = args.port or cfg.network.port
    for shown in server_hosts(cfg, host):
        base = f"http://{shown}:{port}"
        print(tr(TEXT_SERVING, lang, mode=mode, pilot=with_token(f"{base}/pilot", token),
                 tv=with_token(f"{base}/tv", token)))
    if mode == "real":
        print(tr(TEXT_RELAY_COMMAND, lang, url=with_token(f"http://{server_hosts(cfg, host)[0]}:{port}/", token)))
    uvicorn.run(app, host=host, port=port, log_level=args.log_level)
    return 0


# ---------------------------------------------------------------------------
# calibrate (simulation, no browser)
# ---------------------------------------------------------------------------

async def calibrate_simulation(cfg: Config, scene_id: Optional[str] = None, seed: int = 0,
                               write: Callable[[str], None] = print, lang: str = "en") -> dict[str, Any]:
    """Full calibration in the virtual studio: SimulatedDisplay + SimulatedSource + planar engine."""
    from studio import simulation
    from studio.orchestrator.app import planar_engine, simulation_stage
    from studio.orchestrator.distribution import Distributor
    from studio.orchestrator.sequence import CalibrationSequence, ConsoleNotifier
    from studio.orchestrator.storage import Storage

    studio = simulation.VirtualStudio(cfg, seed=seed)
    source = simulation.SimulatedSource(studio)
    display = simulation.SimulatedDisplay(studio)
    distributor = Distributor(source, cfg, step_mode=True)
    seq = CalibrationSequence(cfg, distributor, display, planar_engine(cfg), Storage(cfg),
                              ConsoleNotifier(write, lang), mode="simulation",
                              on_stage=lambda stage: simulation_stage(studio, stage))
    distributor.start()
    try:
        calib = await seq.empty_calibration()
        if scene_id and calib.pose is not None:
            await seq.prepare_backdrop(scene_id)
    finally:
        distributor.stop()
    return {"calibration": calib, "path": seq.calibration_path}


def print_verdict(calib: Any, path: Optional[Path], write: Callable[[str], None] = print, lang: str = "en") -> None:
    write("")
    write(tr(TEXT_VERDICT, lang))
    for c in calib.criteria:
        value = "" if c.value is None else f" {tr(c.value, lang) if isinstance(c.value, str) else c.value}"
        shown = tr(c.threshold, lang) if isinstance(c.threshold, str) else c.threshold
        threshold = "" if c.threshold is None else f" ({tr(TEXT_THRESHOLD, lang, value=shown)})"
        message = f" - {tr(c.message, lang)}" if c.message else ""
        write(f"  [{'OK' if c.ok else '--'}] {c.name}{value}{threshold}{message}")
    if calib.delta_e:
        write("  dE2000: " + ", ".join(f"{k} {v:.2f}" for k, v in calib.delta_e.items()))
    write(tr(TEXT_READY, lang, answer=tr(TEXT_YES if calib.ready else TEXT_NO, lang)))
    write(tr(TEXT_CALIBRATION_PATH, lang, path=path if path else tr(TEXT_NOT_SAVED, lang)))


def cmd_calibrate(args: argparse.Namespace, cfg: Config, lang: str) -> int:
    if not args.simulation:
        print(tr(TEXT_REAL_CALIBRATION, lang), file=sys.stderr)
        return 2
    try:
        res = asyncio.run(calibrate_simulation(cfg, args.scene, args.seed, lang=lang))
    except Exception as exc:
        print(tr(TEXT_ERROR, lang, error=str(exc) or type(exc).__name__), file=sys.stderr)
        return 1
    print_verdict(res["calibration"], res["path"], lang=lang)
    return 0 if res["calibration"].ready else 1


# ---------------------------------------------------------------------------
# calculator
# ---------------------------------------------------------------------------

def cmd_calculator(args: argparse.Namespace, cfg: Config, lang: str) -> int:
    from studio.geometry.calculator import compute
    values = cfg.setup_assumptions.model_dump()
    for name in SetupAssumptions.model_fields:
        v = getattr(args, name, None)
        if v is not None:
            values[name] = v
    assumptions = SetupAssumptions.model_validate(values)
    result = compute(assumptions, cfg, locale=lang)   # instructions translated
    if args.json:
        print(result.model_dump_json(indent=2))
        return 0
    print(tr(TEXT_ASSUMPTIONS, lang, values=", ".join(f"{k} = {v}" for k, v in assumptions.model_dump().items())))
    for k, v in result.model_dump().items():
        if k != "instructions":
            print(f"  {k}: {v}")
    for ins in result.instructions:
        print(f"  > {ins}")
    return 0


# ---------------------------------------------------------------------------
# patterns
# ---------------------------------------------------------------------------

def cmd_patterns(args: argparse.Namespace, cfg: Config, lang: str) -> int:
    from studio import patterns
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = patterns.export_patterns(cfg, out)
    n = len(written) if hasattr(written, "__len__") else len(list(out.glob("*.png")))
    print(tr(TEXT_PATTERNS_WRITTEN, lang, n=n, folder=out))
    return 0


# ---------------------------------------------------------------------------
# lighting (TV light transport, lighting test)
# ---------------------------------------------------------------------------

TV_PAGE_TIMEOUT_S = 600.0   # real mode: waiting for the TV page to connect


class _CliError(Exception):
    """A presenter message (English `text`, translated when printed)."""

    def __init__(self, text: str, **params: Any):
        self.text = text
        self.params = params
        super().__init__(text)


class _LightingRig:
    """Display + HDR provider for the lighting commands: the simulator, or the real TV page (an orchestrator
    server started in this process) and the probe export folder."""

    def __init__(self) -> None:
        self.display: Any = None
        self.provider: Any = None
        self.mode = "real"
        self._server: Any = None
        self._task: Any = None

    async def open(self, args: argparse.Namespace, cfg: Config, lang: str, notify: Any,
                   write: Callable[[str], None]) -> None:
        from studio.lighting import validation
        if args.simulation:
            self.mode = "simulation"
            sim = validation.simulator_provider(cfg)
            if sim is None:
                write(tr(TEXT_SIM_DRY_RUN, lang))
                room = validation.SyntheticLightRoom(cfg)
                self.display, self.provider = room.display, room
            else:
                self.display, self.provider = sim
            return
        if not args.folder:
            raise _CliError(TEXT_LIGHT_FOLDER_NEEDED)
        import uvicorn
        from studio.orchestrator.access import load_or_create_token
        from studio.orchestrator.addresses import page_urls
        from studio.orchestrator.app import create_app
        from studio.orchestrator.tv import TVDisplay
        token = load_or_create_token(cfg) if cfg.network.require_token else None
        app = create_app(cfg, "real", access_token=token)
        ctx = app.state.context
        self._server = uvicorn.Server(uvicorn.Config(app, host=cfg.network.host, port=cfg.network.port,
                                                     log_level="warning"))
        self._task = asyncio.create_task(self._server.serve())
        write(tr(TEXT_OPEN_TV_PAGE, lang, url=" / ".join(page_urls(cfg, "tv", token=token))))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + TV_PAGE_TIMEOUT_S
        while not (ctx.tv_link.connected and (ctx.tv_link.info or {}).get("width")):
            if self._task.done():
                self._task.result()   # the server could not start: raise its error
                raise _CliError(TEXT_TV_PAGE_TIMEOUT, s=f"{TV_PAGE_TIMEOUT_S:.0f}")
            if loop.time() > deadline:
                raise _CliError(TEXT_TV_PAGE_TIMEOUT, s=f"{TV_PAGE_TIMEOUT_S:.0f}")
            await asyncio.sleep(0.5)
        self.display = TVDisplay(ctx.tv_link, cfg)
        self.provider = validation.FolderHDRProvider(cfg, args.folder, notify)

    async def close(self) -> None:
        if self._server is None:
            return
        self._server.should_exit = True
        if self._task is not None:
            try:
                await self._task
            except BaseException:
                pass


def _simulation_transport_folder(cfg: Config) -> Path:
    """Simulated transports are kept apart: never loaded as the real room's transport."""
    from datetime import datetime
    from studio.config import project_path
    return project_path(cfg, cfg.session.lighting_folder) / "simulation" / datetime.now().strftime("%Y%m%d-%H%M%S")


async def _capture_transport(flow: Any, cfg: Config, mode: str, write: Callable[[str], None], lang: str) -> None:
    from studio.lighting import tv_light
    if mode == "simulation":
        transport, arrays = await flow.capture_room_and_transport(save=False)
        folder = _simulation_transport_folder(cfg)
        flow.transport = await asyncio.to_thread(tv_light.save_transport, transport, arrays, folder)
    else:
        transport, arrays = await flow.capture_room_and_transport()
        folders = tv_light.transport_folders(cfg)
        folder = folders[0] if folders else None
    add = arrays.get("additivity") or {}
    ratio = add.get("ratio_y")
    write(tr(TEXT_ADDITIVITY, lang, ratio="-" if ratio is None else f"{ratio:.3f}"))
    write(tr(TEXT_TRANSPORT_SAVED, lang, path=folder))


async def light_transport(args: argparse.Namespace, cfg: Config, lang: str,
                          write: Callable[[str], None] = print) -> int:
    """Measure the TV light transport (black, zones, full white); returns 0."""
    from studio.lighting.session_flow import LightingFlow
    from studio.orchestrator.sequence import ConsoleNotifier
    notify = ConsoleNotifier(write, lang)
    rig = _LightingRig()
    try:
        await rig.open(args, cfg, lang, notify, write)
        flow = LightingFlow(cfg, rig.display, rig.provider, notify, mode=rig.mode)
        await _capture_transport(flow, cfg, rig.mode, write, lang)
        return 0
    finally:
        await rig.close()


async def lighting_test(args: argparse.Namespace, cfg: Config, lang: str,
                        write: Callable[[str], None] = print) -> dict[str, Any]:
    """Lighting test on `--scenes` (default: built-in test images); returns the report.

    Real mode uses the newest stored transport (measured first when there is none); the simulation always measures
    its own."""
    from studio.lighting import validation
    from studio.lighting.session_flow import LightingFlow
    from studio.orchestrator.sequence import ConsoleNotifier
    notify = ConsoleNotifier(write, lang)
    rig = _LightingRig()
    try:
        await rig.open(args, cfg, lang, notify, write)
        flow = LightingFlow(cfg, rig.display, rig.provider, notify, mode=rig.mode)
        if rig.mode == "simulation" or not flow.load_latest():
            if rig.mode != "simulation":
                write(tr(TEXT_MEASURING_TRANSPORT, lang))
            await _capture_transport(flow, cfg, rig.mode, write, lang)
        scenes = [s.strip() for s in (args.scenes or "").split(",") if s.strip()]
        items: list[Any] = list(scenes) if scenes else validation.builtin_test_images(cfg)
        report = await flow.validate(items)
        write(tr(TEXT_REPORT_PATH, lang, path=report["paths"]["md"]))
        return report
    finally:
        await rig.close()


def _run_lighting(coro_fn: Callable[..., Any], args: argparse.Namespace, cfg: Config, lang: str) -> Any:
    try:
        return asyncio.run(coro_fn(args, cfg, lang))
    except KeyboardInterrupt:
        return None
    except Exception as exc:
        text = getattr(exc, "text", None)
        if isinstance(text, str):
            shown = tr(text, lang, **(getattr(exc, "params", None) or {}))
        else:
            shown = str(exc) or type(exc).__name__
        print(tr(TEXT_ERROR, lang, error=shown), file=sys.stderr)
        return None


def cmd_light_transport(args: argparse.Namespace, cfg: Config, lang: str) -> int:
    res = _run_lighting(light_transport, args, cfg, lang)
    return 2 if res is None else int(res)


def cmd_lighting_test(args: argparse.Namespace, cfg: Config, lang: str) -> int:
    report = _run_lighting(lighting_test, args, cfg, lang)
    if report is None:
        return 2
    return 0 if report.get("ok") else 1

# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m studio", description="Virtual studio (in-camera virtual production)")
    p.add_argument("--config", help="configuration file (default: config/studio.yaml)")
    p.add_argument("--lang", choices=["en", "fr"], help="language of printed messages (default: ui.locale)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="start the orchestrator (pages /tv, /pilot, /calculator, /gallery)")
    s.add_argument("--simulation", action="store_true", help="virtual studio instead of the camera and the TV")
    s.add_argument("--port", type=int, help="port (default: network.port)")
    s.add_argument("--host", help="host (default: network.host)")
    s.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    s.set_defaults(func=cmd_serve)

    c = sub.add_parser("calibrate", help="full calibration in the simulator, without a browser")
    c.add_argument("--simulation", action="store_true", help="required: the real calibration runs from /pilot")
    c.add_argument("--scene", help="scene id to prepare after the calibration")
    c.add_argument("--seed", type=int, default=0, help="simulator seed")
    c.set_defaults(func=cmd_calibrate)

    k = sub.add_parser("calculator", help="Setup Calculator (assumptions of config/studio.yaml, overridable)")
    for name in SetupAssumptions.model_fields:
        flags = [f"--{name.replace('_', '-')}"]
        if name in CALCULATOR_ALIASES:
            flags.insert(0, CALCULATOR_ALIASES[name])
        k.add_argument(*flags, dest=name, type=float, help=f"{name} (metres)")
    k.add_argument("--json", action="store_true", help="print the SetupResult as JSON")
    k.set_defaults(func=cmd_calculator)

    m = sub.add_parser("patterns", help="export the patterns as PNG")
    m.add_argument("--out", required=True, help="output folder")
    m.set_defaults(func=cmd_patterns)

    lt = sub.add_parser("light-transport", help="measure the TV light at the head position (black, zones, white)")
    lt.add_argument("--simulation", action="store_true", help="simulated TV and probe")
    lt.add_argument("--folder", help="folder where the 360 camera brackets are exported (real mode)")
    lt.set_defaults(func=cmd_light_transport)

    lv = sub.add_parser("lighting-test", help="compare measured and predicted lighting for some backdrops")
    lv.add_argument("--scenes", help="comma-separated scene ids (default: built-in test images)")
    lv.add_argument("--simulation", action="store_true", help="simulated TV and probe")
    lv.add_argument("--folder", help="folder where the 360 camera brackets are exported (real mode)")
    lv.set_defaults(func=cmd_lighting_test)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    lang = args.lang or cfg.ui.locale
    return int(args.func(args, cfg, lang) or 0)


if __name__ == "__main__":
    sys.exit(main())
