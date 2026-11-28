"""Pilot commands with a fake context and a fake sequence."""
from __future__ import annotations

import asyncio
import types

import pytest

from studio.config import load_config
from studio.contracts import Calibration, CameraModel, PoseResult, TVPose
from studio.orchestrator.pilot import Pilot
from studio.orchestrator.session import Session


class FakeSequence:
    def __init__(self, calibrated=True):
        self.calls = []
        self.confirmed = []
        self.scene_id = None
        self.calibrated = calibrated
        self.gate = None

    def current_calibration(self):
        return object() if self.calibrated else None

    async def empty_calibration(self):
        self.calls.append("empty_calibration")
        if self.gate is not None:
            await self.gate.wait()
        cam = CameraModel(width=2, height=2, K=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        pose = PoseResult(pose=TVPose(rvec=[0, 0, 0], tvec=[0, 0, 1]), H_tv_to_cam=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                          reprojection_error_px=0.1, marker_count=10, distance_m=1, angles_deg={})
        return Calibration(date="d", camera=cam, pose=pose)

    async def prepare_backdrop(self, scene_id):
        self.calls.append(("backdrop", scene_id))

    async def seating_and_recalibration(self):
        self.calls.append("seating")

    async def calibrate_lens(self):
        self.calls.append("lens")

    async def shoot(self):
        self.calls.append("shoot")
        return "video.mp4"

    async def stop(self):
        self.calls.append("stop")
        return "video.mp4"

    async def process_brackets(self, paths, times, scene_id=None):
        self.calls.append(("brackets", tuple(paths), tuple(times), scene_id))

    def confirm(self, key):
        self.confirmed.append(key)


def make(mode="simulation", calibrated=True):
    cfg = load_config(use_local=False, overrides={"ui": {"locale": "en"}})
    seq = FakeSequence(calibrated)
    ctx = types.SimpleNamespace(cfg=cfg, mode=mode, session=Session(cfg, mode), sequence=seq)
    ctx.get_sequence = lambda: seq
    return Pilot(ctx), ctx, seq


def test_calibrate_chain_with_scene():
    async def run():
        pilot, ctx, seq = make()
        ctx.session.select_scene("fanfa-test")
        r = await pilot.execute("calibrate")
        assert r == {"ok": True, "message": "calibrate started"}
        await pilot.wait()
        return seq

    seq = asyncio.run(run())
    assert seq.calls == ["empty_calibration", ("backdrop", "fanfa-test"), "seating"]


def test_busy_refusal():
    async def run():
        pilot, ctx, seq = make()
        seq.gate = asyncio.Event()
        await pilot.execute("calibrate")
        await asyncio.sleep(0)
        r = await pilot.execute("calibrate_lens")
        seq.gate.set()
        await pilot.wait()
        return r

    r = asyncio.run(run())
    assert not r["ok"] and "is running" in r["message"]


def test_warmup_blocks_real_calibration():
    async def run():
        pilot, ctx, seq = make("real")
        ctx.session.change_state("warmup")
        r1 = await pilot.execute("calibrate")
        r2 = await pilot.execute("confirm_step")
        r3 = await pilot.execute("calibrate")
        await pilot.wait()
        return r1, r2, r3, seq

    r1, r2, r3, seq = asyncio.run(run())
    assert not r1["ok"] and "warm-up" in r1["message"]
    assert r2 == {"ok": True, "message": "Step confirmed: warmup"} and seq.confirmed == ["warmup"]
    assert r3["ok"] and seq.calls[0] == "empty_calibration"


def test_select_scene_before_calibration():
    async def run():
        pilot, ctx, seq = make(calibrated=False)
        r = await pilot.execute("select_scene", {"scene_id": "fanfa-test"})
        missing = await pilot.execute("select_scene", {})
        return r, missing, ctx, seq

    r, missing, ctx, seq = asyncio.run(run())
    assert r["ok"] and ctx.session.scene_id == "fanfa-test" and seq.scene_id == "fanfa-test" and seq.calls == []
    assert not missing["ok"]


def test_shoot_requires_ready_state_and_reminds_checks():
    async def run():
        pilot, ctx, seq = make()
        msgs = []
        ctx.session.subscribe(msgs.append)
        refused = await pilot.execute("shoot")
        ctx.session.change_state("ready", force=True)
        ok = await pilot.execute("shoot")
        stopped = await pilot.execute("stop")
        return refused, ok, stopped, msgs, seq

    refused, ok, stopped, msgs, seq = asyncio.run(run())
    assert not refused["ok"] and "Not possible from the state" in refused["message"]
    assert ok == {"ok": True, "message": "Recording: video.mp4"}
    assert stopped == {"ok": True, "message": "Stopped: video.mp4"}
    assert any(m["type"] == "instruction" and "battery, sd_card" in m["text"] for m in msgs)


def test_capture_lighting():
    async def run():
        pilot, ctx, seq = make()
        msgs = []
        ctx.session.subscribe(msgs.append)
        r1 = await pilot.execute("capture_lighting")
        r2 = await pilot.execute("capture_lighting", {"paths": ["a", "b"], "times": [0.01, 0.04]})
        await pilot.wait()
        return r1, r2, msgs, ctx, seq

    r1, r2, msgs, ctx, seq = asyncio.run(run())
    assert r1["ok"] and ctx.session.state == "lighting"
    assert any(m["type"] == "instruction" and "exposure bracket" in m["text"] for m in msgs)
    assert seq.calls == [("brackets", ("a", "b"), (0.01, 0.04), None)]


def test_answers_follow_locale():
    async def run():
        pilot, ctx, seq = make()
        await pilot.execute("set_locale", {"locale": "fr"})
        return await pilot.execute("check", {"key": "sd_card", "value": True})

    assert asyncio.run(run()) == {"ok": True, "message": "Case mise à jour"}


def test_missing_module_is_reported():
    async def run():
        pilot, ctx, seq = make()

        def boom():
            raise ImportError("studio.simulation")

        ctx.get_sequence = boom
        return await pilot.execute("calibrate_lens")

    r = asyncio.run(run())
    assert not r["ok"] and "Missing studio module" in r["message"]
