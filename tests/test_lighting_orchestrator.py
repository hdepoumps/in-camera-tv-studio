"""TV light transport, relighting and lighting test driven from the pilot commands (ARCHITECTURE.md §13), in
simulation: the real orchestrator context (`studio.orchestrator.app.Context`), the virtual studio's own head HDRI
(`VirtualStudio.capture_hdr_at_head`, synthesised independently of `studio.lighting`) as the 360 probe.

- `capture_lighting` measures the room and the TV light transport (black, 3 x 2 zones, full white), stores it apart
  from the real room's transports, solves the relighting of the selected Blender scene and keeps it for
  `prepare_backdrop`;
- `lighting_test` shows each backdrop, predicts the head lighting from the transport and compares it with the
  simulator's HDRI (direction, intensity, colour temperature), report written;
- with brightness limiting on the simulated panel (ABL), the additivity check flags it and the corrected prediction
  still passes.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from studio.config import load_config
from studio.orchestrator.app import Context

BLENDER_SCENE = "fanfa-arena-balcony"     # a scene with a "blender" section (relight ranges)
ABL_FACTOR = 0.35


def make_context(tmp: Path) -> Context:
    cfg = load_config(use_local=False, overrides={
        "ui": {"locale": "en"},
        "session": {"calibrations_folder": str(tmp / "calibrations"), "lighting_folder": str(tmp / "lighting")},
        "recording": {"folder": str(tmp / "recordings")},
        "animation": {"backdrops_folder": str(tmp / "backdrops")},
        "render": {"blender": {"executable": str(tmp / "no-blender.exe")}},   # Blender absent: no previews
    })
    return Context(cfg, "simulation")


def run_commands(ctx: Context, commands: list[tuple[str, dict]], before=None) -> tuple[list[dict], list[dict]]:
    async def run():
        ctx.session.attach_loop()
        msgs: list[dict] = []
        ctx.session.subscribe(msgs.append)
        answers = []
        if before is not None:
            before(ctx)
        for name, args in commands:
            answers.append(await ctx.pilot.execute(name, args))
            await ctx.pilot.wait()
        return msgs, answers
    try:
        return asyncio.run(run())
    finally:
        ctx.close()


def _measurement(msgs: list[dict], key: str):
    found = [m["measurements"][key] for m in msgs if m.get("type") == "measurements" and key in m["measurements"]]
    return found[-1] if found else None


@pytest.fixture(scope="module")
def flow_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lighting-flow")
    ctx = make_context(tmp)
    msgs, answers = run_commands(ctx, [("select_scene", {"scene_id": BLENDER_SCENE}),
                                       ("capture_lighting", {}),
                                       ("lighting_test", {"scenes": None})])
    return {"ctx": ctx, "msgs": msgs, "answers": answers, "tmp": tmp}


def test_capture_lighting_measures_the_transport_in_simulation(flow_run):
    msgs, ctx, tmp = flow_run["msgs"], flow_run["ctx"], flow_run["tmp"]
    assert all(a["ok"] for a in flow_run["answers"]), flow_run["answers"]
    tv = _measurement(msgs, "tv_light")
    assert tv is not None and tv["zones"] == [3, 2]
    assert tv["additivity_ratio"] == pytest.approx(1.0, abs=0.05) and not tv["brightness_limiting"]
    # stored apart from the real room's transports
    stored = list((tmp / "lighting" / "simulation").glob("*/transport.npz"))
    assert len(stored) == 1
    assert not [p for p in (tmp / "lighting").glob("*/transport.npz")]
    # the TV is never left on a measuring image: the simulator shows the idle state / last image again
    assert ctx.virtual_studio.visible_pattern_id is None or ctx.virtual_studio.visible_pattern_id < 1000


def test_relight_of_the_selected_scene_is_kept_for_prepare_backdrop(flow_run):
    seq = flow_run["ctx"].sequence
    assert seq.relight is not None and seq.relight_scene == BLENDER_SCENE
    assert seq.relight.source == "measured"
    scene = json.loads((Path(__file__).resolve().parent.parent / "scenes" / BLENDER_SCENE / "scene.json")
                       .read_text(encoding="utf-8"))
    rel = scene["blender"]["relight"]
    from studio.lighting.relight import angles_deg
    az, el = angles_deg(seq.relight.key_direction_tv)
    assert rel["azimuth_range_deg"][0] - 0.5 <= az <= rel["azimuth_range_deg"][1] + 0.5
    assert rel["elevation_range_deg"][0] - 0.5 <= el <= rel["elevation_range_deg"][1] + 0.5
    lo, hi = rel["color_temperature_range_k"]
    assert lo - 1 <= seq.relight.key_color_temperature_k <= hi + 1
    m = _measurement(flow_run["msgs"], "relight")
    assert m is not None and m["scene_id"] == BLENDER_SCENE
    texts = [m["text"] for m in flow_run["msgs"] if m.get("type") == "instruction"]
    assert any("Backdrop lighting follows the room" in t for t in texts), texts


def test_lighting_test_prediction_matches_the_simulator(flow_run):
    m = _measurement(flow_run["msgs"], "lighting_test")
    assert m is not None and m["total"] == 5, m   # 4 built-in images + the selected scene
    for item in m["items"]:
        assert item["ok"], item
        assert item["direction_error_deg"] < 10.0, item
        assert abs(item["intensity_ratio"] - 1.0) < 0.15, item
        assert abs(item["cct_difference_k"]) < 300.0, item
    assert Path(m["report"]).is_file()
    assert flow_run["ctx"].session.state != "lighting" or flow_run["ctx"].sequence.calibration is None


def test_brightness_limiting_is_detected_and_corrected(tmp_path):
    ctx = make_context(tmp_path)

    def abl(c: Context) -> None:
        c.get_distributor()
        c.virtual_studio.truth.abl = True
        # constant power reached at 35 % of full white: the full-white transport image (level 0.75, linear 0.52)
        # is dimmed. (With the default 0.55 the limit is above that image: nothing to detect, see the docs.)
        c.virtual_studio.truth.abl_full_white_factor = ABL_FACTOR

    msgs, answers = run_commands(ctx, [("capture_lighting", {}), ("lighting_test", {})], before=abl)
    tv = _measurement(msgs, "tv_light")
    assert tv["brightness_limiting"] and tv["additivity_ratio"] < 0.9, tv
    m = _measurement(msgs, "lighting_test")
    assert m["total"] == 4
    for item in m["items"]:
        assert abs(item["intensity_ratio"] - 1.0) < 0.25, item


def test_lighting_commands_refused_while_shooting(tmp_path):
    ctx = make_context(tmp_path)

    def shooting(c: Context) -> None:
        seq = c.get_sequence()
        seq._shoot_thread = type("T", (), {"is_alive": lambda self: True, "join": lambda self, *a: None})()

    try:
        msgs, answers = run_commands(ctx, [("capture_lighting", {"transport": True}), ("lighting_test", {})],
                                     before=shooting)
    finally:
        ctx.sequence._shoot_thread = None
    assert not answers[0]["ok"] and not answers[1]["ok"], answers
