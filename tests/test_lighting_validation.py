"""Lighting-test protocol (studio.lighting.validation), session flow and CLI, on the synthetic room of
test_lighting_tv_light.py."""
from __future__ import annotations

import argparse
import asyncio
import json
import string
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image, TiffImagePlugin

sys.path.insert(0, str(Path(__file__).parent))
import test_lighting_tv_light as synth  # noqa: E402

from studio import __main__ as cli  # noqa: E402
from studio.config import load_config  # noqa: E402
from studio.lighting import session_flow, tv_light, validation  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


def local_cfg(cfg, folder):
    return cfg.model_copy(update={"session": cfg.session.model_copy(update={"lighting_folder": str(folder)})})


def items(cfg):
    return list(synth.backdrops(cfg).items())


class Events(list):
    def __call__(self, ev):
        self.append(ev)

    def texts(self):
        return [e["instruction"].text for e in self if e.get("type") == "instruction"]


def test_protocol_passes_on_a_faithful_model(cfg, tmp_path):
    room, _, arrays = synth.shared_room(cfg)
    events = Events()
    report = asyncio.run(validation.run_lighting_test(local_cfg(cfg, tmp_path), room, room, items(cfg), arrays,
                                                      notify=events, mode="simulation"))
    assert report["ok"] and report["passed"] == report["total"] == 3
    for item in report["items"]:
        m = item["metrics"]
        assert m["direction_error_deg"] < 10 and m["tv_direction_error_deg"] < 10
        assert abs(m["intensity_ratio"] - 1) < 0.15 and abs(m["tv_intensity_ratio"] - 1) < 0.15
        assert abs(m["cct_difference_k"]) < 300
        assert all(v is None or abs(v) < 0.2 for v in m["zone_residuals"])
        assert set(m["irradiance_measured"]) == {"front", "back", "top", "left", "right"}
        assert all(item["checks"].values())
    folder = Path(report["paths"]["md"]).parent
    assert folder.parent == tmp_path / "tests"
    md = (folder / "report.md").read_text(encoding="utf-8")
    assert "| sunset |" in md and "pass" in md and "Per-zone residuals" in md
    data = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert data["total"] == 3 and data["items"][0]["metrics"]["intensity_ratio"] > 0
    assert (folder / data["items"][0]["files"]["measured"]).is_file()
    assert sum(1 for t in events.texts() if t == validation.TEXT_TEST_RESULT) == 3
    assert events[-1]["type"] == "measurements"
    assert {e.get("status") for e in events if e.get("type") == "step"} == {"running", "ok"}


def test_protocol_catches_a_moved_ring_light_and_a_brighter_panel(cfg, tmp_path):
    _, _, arrays = synth.shared_room(cfg)
    moved = synth.SyntheticRoom(cfg, ring=(45.0, 15.0, 6.0, (30.0, 29.0, 27.0)))     # ring light on the other side
    report = asyncio.run(validation.run_lighting_test(local_cfg(cfg, tmp_path), moved, moved, items(cfg)[:1],
                                                      arrays))
    item = report["items"][0]
    assert not report["ok"] and item["checks"]["direction_deg"] is False
    assert item["metrics"]["direction_error_deg"] > 15
    assert "FAIL" in Path(report["paths"]["md"]).read_text(encoding="utf-8")
    # the left third of the panel is 50 % brighter than when the transport was measured
    brighter = synth.SyntheticRoom(cfg, zone_gain=lambda u: np.where((u >= 0) & (u < 1280), 1.5, 1.0))
    report = asyncio.run(validation.run_lighting_test(local_cfg(cfg, tmp_path), brighter, brighter,
                                                      [("sky", synth.backdrops(cfg)["sky"])], arrays))
    zr = report["items"][0]["metrics"]["zone_residuals"]
    cols = cfg.lighting.tv_zones[0]
    left = [zr[k] for k in range(len(zr)) if k % cols == 0]
    others = [zr[k] for k in range(len(zr)) if k % cols != 0]
    assert all(v == pytest.approx(0.5, abs=0.1) for v in left)
    assert all(abs(v) < 0.1 for v in others)


def test_thresholds_and_evaluate(cfg):
    th = validation.thresholds(cfg)
    assert th == {"direction_deg": 15.0, "intensity_ratio": 0.25, "cct_k": 400.0}
    ok = {"direction_error_deg": 3.0, "intensity_ratio": 1.1, "cct_difference_k": -100.0}
    assert all(validation.evaluate(ok, cfg).values())
    bad = {"direction_error_deg": 20.0, "intensity_ratio": 0.7, "cct_difference_k": 500.0}
    assert not any(validation.evaluate(bad, cfg).values())
    strict = cfg.model_copy(update={"lighting": cfg.lighting.model_copy(
        update={"test_thresholds": {**th, "zone_residual": 0.1}})})
    assert validation.evaluate({**ok, "zone_residuals": [0.05, None, -0.2]}, strict)["zone_residual"] is False


def _fraction(t):
    return (1, int(round(1 / t)))


def write_burst(folder, hdr, prefix, times=(1 / 1000, 1 / 250, 1 / 60, 1 / 15), stamp="2026:11:27 10:00:00"):
    """8-bit JPEG brackets of a linear HDR (simple sRGB camera), with EXIF exposure times and capture time."""
    for i, t in enumerate(times):
        img = synth.srgb_encode_u8(np.clip(hdr * t * 20, 0, 1))   # the ring light never clips
        ex = Image.Exif()
        ifd = ex.get_ifd(ExifTags.IFD.Exif)
        ifd[ExifTags.Base.ExposureTime] = TiffImagePlugin.IFDRational(*_fraction(t))
        ifd[ExifTags.Base.DateTimeOriginal] = stamp
        ifd[ExifTags.Base.SubsecTimeOriginal] = f"{i}0"
        Image.fromarray(img).save(Path(folder) / f"{prefix}_{i}.jpg", exif=ex, quality=95)


def test_folder_provider_waits_for_new_bursts(cfg, tmp_path):
    room, caps, _ = synth.shared_room(cfg)
    write_burst(tmp_path, caps["black"], "old", stamp="2026:11:27 09:00:00")     # already there: ignored
    events = Events()
    provider = validation.FolderHDRProvider(cfg, tmp_path, events, timeout_s=20, poll_s=0.05, settle_s=0.2)
    assert provider.new_bursts() == []

    async def scenario():
        task = asyncio.create_task(provider("black"))
        await asyncio.sleep(0.3)
        assert not task.done()                                   # waits for a NEW burst
        write_burst(tmp_path, caps["black"], "a", stamp="2026:11:27 10:00:00")
        first = await task
        task = asyncio.create_task(provider("full_white"))
        await asyncio.sleep(0.3)
        assert not task.done()                                   # the burst already used is not taken again
        write_burst(tmp_path, caps["full_white"], "b", stamp="2026:11:27 10:01:00")
        return first, await task

    first, second = asyncio.run(scenario())
    assert provider.response is not None and not provider.frozen
    assert first.shape == second.shape == (synth.EQ_H, synth.EQ_W, 3)
    final = provider.finalize()                                  # one joint response for every capture
    assert provider.frozen and set(final) == {"black", "full_white"}
    w = room.d_omega
    # same radiometric scale: the re-merged pair keeps the true ratio of the light energies
    truth = synth.energy_y(caps["full_white"], w) / synth.energy_y(caps["black"], w)
    ratio = synth.energy_y(final["full_white"], w) / synth.energy_y(final["black"], w)
    assert ratio == pytest.approx(truth, rel=0.08)
    tv_truth = synth.energy_y(caps["full_white"] - caps["black"], w)
    tv_ratio = synth.energy_y(final["full_white"] - final["black"], w) / synth.energy_y(final["black"], w)
    assert tv_ratio == pytest.approx(tv_truth / synth.energy_y(caps["black"], w), rel=0.1)
    # a frozen response is reused as is (e.g. the one stored with a transport)
    seeded = validation.FolderHDRProvider(cfg, tmp_path, response=provider.response, ignore_existing=False)
    np.testing.assert_allclose(seeded.merge(*provider.bursts["black"]), final["black"], rtol=1e-5)
    assert events.texts().count(validation.TEXT_TAKE_BRACKETS) == 2
    quick = validation.FolderHDRProvider(cfg, tmp_path, timeout_s=0.2, poll_s=0.05)
    with pytest.raises(validation.LightingError) as err:
        asyncio.run(quick("again"))
    assert err.value.text == validation.TEXT_BRACKETS_TIMEOUT


def test_lighting_flow(cfg, tmp_path):
    local = local_cfg(cfg, tmp_path)
    room = synth.SyntheticRoom(cfg, full_white_gain=0.75)
    events = Events()
    flow = session_flow.LightingFlow(local, room, room, events, mode="simulation")
    with pytest.raises(validation.LightingError):
        asyncio.run(flow.validate([("sky", synth.backdrops(cfg)["sky"])]))
    transport, arrays = asyncio.run(flow.capture_room_and_transport())
    assert (tmp_path / next(p.name for p in tmp_path.iterdir() if p.is_dir()) / "transport.json").is_file()
    assert flow.additivity["brightness_limiting"]
    assert tv_light.TEXT_BRIGHTNESS_LIMITING in events.texts()
    shown = [e for e in events if e.get("type") == "instruction"
             and e["instruction"].text == session_flow.TEXT_SHOWING_LIGHT_IMAGE]
    assert len(shown) == len(tv_light.transport_capture_images(cfg))

    async def preview(params):          # async previews are awaited on the flow's loop
        await asyncio.sleep(0)
        return synth.srgb_encode_u8(np.full((216, 384, 3), 0.3 * params.key_intensity))

    params = asyncio.run(flow.compute_relight({"key_light": {"direction": [0, 1, 0], "color_temperature_k": 6000}},
                                              preview))
    assert params.source == "measured" and params.iterations >= 1
    assert synth.angle(params.key_direction_tv, synth.unit_dir(-45, 15)) < 3
    # a new flow finds the stored transport
    flow2 = session_flow.LightingFlow(local, room, room, events, mode="simulation")
    report = asyncio.run(flow2.validate([("sky", synth.backdrops(cfg)["sky"])]))
    assert report["total"] == 1 and report["ok"]
    assert flow2.transport is not None and tuple(report["transport"]["zones"]) == tuple(cfg.lighting.tv_zones)
    authored = session_flow.LightingFlow(local_cfg(cfg, tmp_path / "none"), room, room)
    assert asyncio.run(authored.compute_relight({"key_light": {"direction": [1, 0, 0]}})).source == "authored"


def test_cli_lighting_commands(cfg, tmp_path):
    local = local_cfg(cfg, tmp_path)
    parser = cli.build_parser()
    args = parser.parse_args(["lighting-test", "--simulation"])
    assert args.func is cli.cmd_lighting_test and args.scenes is None
    lines: list[str] = []
    report = asyncio.run(cli.lighting_test(args, local, "en", lines.append))
    assert report["mode"] == "simulation" and report["total"] == len(validation.builtin_test_images(cfg))
    assert report["ok"]
    assert (tmp_path / "simulation").is_dir()                   # simulated transport kept apart
    assert tv_light.load_transport(local) is None               # ... never loaded as the real room's
    assert any(line.startswith("Lighting test report:") for line in lines)
    args = parser.parse_args(["light-transport", "--simulation"])
    assert asyncio.run(cli.light_transport(args, local, "en", lines.append)) == 0
    # real mode without the export folder: refused before starting anything
    real = parser.parse_args(["lighting-test", "--scenes", "a,b"])
    assert real.scenes == "a,b" and real.folder is None
    assert cli.cmd_lighting_test(real, local, "en") == 2


def test_builtin_test_images_are_bright(cfg):
    W, H = cfg.hardware.tv.resolution_px
    for name, img in validation.builtin_test_images(cfg):
        assert img.shape == (H, W, 3) and img.dtype == np.uint8
        assert np.percentile(img.mean(axis=2), 1) > 60, name   # no large dark area (panel reflections)


def test_french_catalog_covers_the_new_texts():
    from studio.i18n import tr
    catalog = json.loads((ROOT / "locales" / "fr" / "lighting.json").read_text(encoding="utf-8"))
    modules = [tv_light, validation, session_flow, cli]
    texts = [v for m in modules for k, v in vars(m).items() if k.startswith("TEXT_") and isinstance(v, str)]
    lighting_cli = [t for t in texts if t in {cli.TEXT_LIGHT_FOLDER_NEEDED, cli.TEXT_SIM_DRY_RUN,
                                              cli.TEXT_REPORT_PATH, cli.TEXT_ADDITIVITY}]
    assert len(lighting_cli) == 4
    fields = lambda s: {f for _, f, _, _ in string.Formatter().parse(s) if f}   # noqa: E731
    for t in texts:
        if t in catalog:
            assert fields(catalog[t]) == fields(t), t
    missing = [t for m in modules[:3] for k, t in vars(m).items() if k.startswith("TEXT_") and t not in catalog]
    assert missing == []
    assert tr(validation.TEXT_PASS, "fr") == "dans les seuils"
    assert "{" not in tr(validation.TEXT_TEST_RESULT, "fr", name="a", deg="1.0", ratio="1.00", dk="20",
                         verdict={"text": validation.TEXT_PASS, "params": {}})


def test_cli_real_mode_waits_for_the_tv_page(cfg, tmp_path, monkeypatch):
    """Real mode starts an orchestrator server in this process (own port), waits for the TV page, stops cleanly."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    local = local_cfg(cfg, tmp_path).model_copy(update={"network": cfg.network.model_copy(
        update={"host": "127.0.0.1", "port": port, "token_file": str(tmp_path / "access_token.txt")})})
    monkeypatch.setattr(cli, "TV_PAGE_TIMEOUT_S", 1.5)
    args = cli.build_parser().parse_args(["light-transport", "--folder", str(tmp_path)])
    lines: list[str] = []
    with pytest.raises(cli._CliError) as err:
        asyncio.run(cli.light_transport(args, local, "en", lines.append))
    assert err.value.text == cli.TEXT_TV_PAGE_TIMEOUT
    assert any(f"127.0.0.1:{port}/tv" in line for line in lines)
    with socket.socket() as s:      # the server released its port
        s.bind(("127.0.0.1", port))


def test_folder_provider_waits_for_a_complete_burst_and_rejects_stale_ones(cfg, tmp_path):
    """A burst exported photo by photo is taken only once complete (lighting.aeb_brackets); a burst taken BEFORE
    the TV showed the image (EXIF capture time, camera clock offset from the first capture) is ignored."""
    _room, caps, _ = synth.shared_room(cfg)
    times5 = (1 / 1000, 1 / 500, 1 / 250, 1 / 60, 1 / 15)
    events = Events()
    wall = [1000.0]
    provider = validation.FolderHDRProvider(cfg, tmp_path, events, timeout_s=20, poll_s=0.05, settle_s=0.2,
                                            expected_brackets=5, wall_clock=lambda: wall[0])

    async def scenario():
        task = asyncio.create_task(provider("black"))
        await asyncio.sleep(0.2)
        assert provider.waiting_for == "black"
        write_burst(tmp_path, caps["black"], "a1", times=times5[:3], stamp="2026:11:27 10:00:00")
        await asyncio.sleep(0.6)
        assert not task.done()                                   # 3 of 5 photos: still waiting
        write_burst(tmp_path, caps["black"], "a2", times=times5[3:], stamp="2026:11:27 10:00:00")
        await task
        assert provider.waiting_for is None
        burst = provider.bursts["black"][0]
        assert len(burst) == 5
        # camera clock: EXIF 10:00:00 arrived at wall 1000 s -> offset; the TV shows the next image at 1100 s
        wall[0] = 1100.0
        task = asyncio.create_task(provider("zone_r0_c0"))
        await asyncio.sleep(0.2)
        write_burst(tmp_path, caps["black"], "late", times=times5, stamp="2026:11:27 10:00:30")   # taken at 1030
        await asyncio.sleep(0.8)
        assert not task.done()                                   # stale: refused
        write_burst(tmp_path, caps["full_white"], "b", times=times5, stamp="2026:11:27 10:01:50")  # at 1110
        await task

    asyncio.run(scenario())
    assert validation.TEXT_STALE_BURST in events.texts()
    assert events.texts().count(validation.TEXT_BURST_USED) == 2
    assert provider.bursts["zone_r0_c0"][0][0].name.startswith("b_")


def test_transport_capture_failure_is_reported_and_resumed(cfg, tmp_path):
    """A capture that fails tells the pilot why (step detail) and keeps the captures already merged: the next
    attempt resumes at the first missing image."""
    from studio.orchestrator.sequence import CalibrationSequence, TEXT_LIGHTING_FAILED
    local = local_cfg(cfg, tmp_path)
    room = synth.SyntheticRoom(cfg)
    calls = []
    fail_at = {"zone_r1_c0": 1}

    def provider(name):
        calls.append(name)
        if fail_at.get(name):
            fail_at[name] -= 1
            raise validation.LightingError(validation.TEXT_BRACKETS_TIMEOUT, folder="incoming", s="900")
        return room(name)

    events = Events()
    flow = session_flow.LightingFlow(local, room, provider, events, mode="simulation")
    seq = CalibrationSequence.__new__(CalibrationSequence)
    seq.cfg, seq.mode, seq.notify, seq.lighting_flow = local, "real", events, None
    seq._shoot_thread = None
    seq.backdrop, seq.backdrop_shown, seq.scene_id, seq.relight_scene = None, False, None, None

    async def restore():
        pass
    seq._restore_tv = restore
    seq._backdrop_hidden = lambda: None
    with pytest.raises(validation.LightingError):
        asyncio.run(seq.capture_tv_light(flow))
    failed = [e for e in events if e.get("type") == "step" and e.get("status") == "failed"]
    assert failed and failed[-1]["detail"] == TEXT_LIGHTING_FAILED and "900" in str(failed[-1]["params"]["error"])
    names = tv_light.zone_names(cfg)
    assert set(flow.captured) == {"black", *names[:names.index("zone_r1_c0")]}
    first_attempt = len(calls)
    asyncio.run(seq.capture_tv_light(flow))
    resumed = calls[first_attempt:]
    assert resumed[0] == "zone_r1_c0" and "black" not in resumed       # resumed, not restarted
    assert session_flow.TEXT_RESUMING in events.texts()
    assert flow.arrays is not None and flow.captured == {}
