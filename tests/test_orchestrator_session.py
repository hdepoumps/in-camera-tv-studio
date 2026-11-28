"""Session state machine, broadcast and locale switch."""
from __future__ import annotations

import asyncio

import pytest

from studio.config import load_config
from studio.contracts import Criterion, Instruction
from studio.orchestrator.session import STATES, Session, TransitionError


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def cfg():
    return load_config(use_local=False, overrides={"ui": {"locale": "en"}})


def _collect(session):
    msgs = []
    session.subscribe(msgs.append)
    return msgs


def test_state_json_matches_protocol(cfg):
    s = Session(cfg, "simulation")
    st = s.state_json()
    assert set(st) == {"state", "steps", "light", "scene_id", "seam_y_px", "seam_points_px", "warmup_remaining_s",
                       "recording", "checks", "criteria", "mode", "locale"}
    assert st["state"] == "idle" and st["light"] == "red" and st["mode"] == "simulation" and st["locale"] == "en"
    assert set(st["checks"]) == {"battery", "sd_card"}
    assert all(set(step) >= {"key", "title", "status"} for step in st["steps"])
    assert {step["status"] for step in st["steps"]} == {"todo"}


def test_transitions(cfg):
    s = Session(cfg)
    msgs = _collect(s)
    s.change_state("empty_calibration")
    assert s.state == "empty_calibration"
    assert msgs[-1]["type"] == "state" and msgs[-1]["state"]["state"] == "empty_calibration"
    with pytest.raises(TransitionError):
        s.change_state("shooting")
    s.change_state("shooting", force=True)
    s.change_state("alert")
    assert s.state_before_alert == "shooting"
    s.leave_alert()
    assert s.state == "shooting"
    with pytest.raises(TransitionError):
        s.change_state("nope")
    assert all(state in STATES for state in ("idle", "warmup", "checks", "lighting", "remove_probe", "seating",
                                             "recalibration", "ready"))


def test_instruction_locale_switch(cfg):
    s = Session(cfg)
    msgs = _collect(s)
    ins = Instruction(text="Move the chair back by {cm} cm (away from the screen): too close to the screen for "
                           "moire (panel blur {blur} px, minimum {min} px).", level="action", step="seating",
                      params={"cm": 8, "blur": "1.2", "min": "2.0"})
    s.instruct(ins)
    assert msgs[-1] == {"type": "instruction", "level": "action", "step": "seating",
                        "text": "Move the chair back by 8 cm (away from the screen): too close to the screen for "
                                "moire (panel blur 1.2 px, minimum 2.0 px)."}
    msgs.clear()
    s.set_locale("fr")
    # the state is re-sent translated and the last instruction is re-sent in French
    assert msgs[0]["type"] == "state" and msgs[0]["state"]["locale"] == "fr"
    titles = {step["key"]: step["title"] for step in msgs[0]["state"]["steps"]}
    assert titles["warmup"] == "Préchauffage de la TV"
    assert msgs[1]["type"] == "instruction"
    assert msgs[1]["text"].startswith("Recule la chaise de 8 cm")
    s.instruct(ins)
    assert msgs[-1]["text"] == msgs[1]["text"]
    with pytest.raises(ValueError):
        s.set_locale("xx")


def test_initial_locale_from_config():
    s = Session(load_config(use_local=False, overrides={"ui": {"locale": "fr"}}))
    assert s.locale == "fr"
    assert s.state_json()["steps"][0]["title"] == "Préchauffage de la TV"


def test_alert_criteria_and_details_translated(cfg):
    s = Session(cfg)
    msgs = _collect(s)
    s.set_locale("fr")
    s.alert("calibration", "Calibration interrupted: {error}", {"error": "boom"})
    assert msgs[-1] == {"type": "alert", "code": "calibration", "text": "Calibration interrompue : boom"}
    s.set_criteria([Criterion(name="moire", ok=False, value=0.3, threshold=0.15,
                              message="Moire visible: move a little away from the screen.")])
    crit = s.state_json()["criteria"][0]
    assert crit["message"] == "Moiré visible : éloigne-toi un peu de l'écran." and crit["value"] == 0.3
    s.set_step("lens", "ok", "{n} views, error {rms} px", {"n": 15, "rms": "0.31"})
    lens = next(st for st in s.state_json()["steps"] if st["key"] == "lens")
    assert lens["detail"] == "15 vues, erreur 0.31 px"


def test_blocking_alert_and_light(cfg):
    s = Session(cfg)
    msgs = _collect(s)
    s.change_state("ready", force=True)
    s.alert("shooting", "Shooting interrupted: {error}", {"error": "x"}, blocking=True)
    assert s.state == "alert"
    s.set_backdrop(True, "fanfa-bodega")    # green only with a backdrop on the TV (test_orchestrator_backdrop.py)
    s.set_light("green")
    assert {"type": "light", "color": "green"} in msgs
    with pytest.raises(ValueError):
        s.set_light("blue")


def test_notifier_events(cfg):
    s = Session(cfg)
    msgs = _collect(s)
    s({"type": "instruction", "text": "You can start recording.", "level": "action", "step": "ready"})
    s({"type": "step", "key": "seating", "status": "running"})
    s({"type": "session.state", "state": "seating", "force": True})
    s({"type": "session.seam", "mean_y_px": 400.5, "points_px": [[0, 400], [1079, 401]]})
    s({"type": "session.scene", "scene_id": "fanfa-bodega"})
    s({"type": "session.recording", "active": True, "duration_s": 1.5, "file": "x.mp4"})
    s({"type": "measurements", "measurements": {"delta_e": {"mean": 1.0}}})
    s({"type": "ready_to_shoot"})
    st = s.state_json()
    assert st["state"] == "seating" and st["seam_y_px"] == 400.5 and st["scene_id"] == "fanfa-bodega"
    assert st["recording"] == {"active": True, "duration_s": 1.5, "file": "x.mp4"}
    assert {"type": "ready_to_shoot"} in msgs
    assert any(m["type"] == "instruction" and m["text"] == "You can start recording." for m in msgs)
    init = s.initial_messages()
    assert init[0]["type"] == "state" and init[1]["type"] == "light"
    assert any(m["type"] == "measurements" for m in init)


def test_warmup_timer_and_confirm(cfg):
    clock = Clock()
    s = Session(cfg, clock=clock)
    s.change_state("warmup")
    total = cfg.session.warmup_min * 60
    assert s.warmup_remaining_s() == pytest.approx(total)
    assert not s.warmup_done()
    clock.t += 60
    assert s.warmup_remaining_s() == pytest.approx(total - 60)
    assert s.confirm_step() == "warmup"   # skippable
    assert s.warmup_remaining_s() == 0.0 and s.warmup_done()
    s2 = Session(cfg, clock=clock)
    s2.change_state("warmup")
    clock.t += total + 1
    assert s2.warmup_done()
    assert next(st for st in s2.state_json()["steps"] if st["key"] == "warmup")["status"] == "ok"


def test_warmup_timer_on_loop(cfg):
    async def run():
        s = Session(load_config(use_local=False, overrides={"session": {"warmup_min": 0.001}}))
        s.attach_loop()
        msgs = _collect(s)
        s.change_state("warmup")
        await asyncio.sleep(0.2)
        return s, msgs

    s, msgs = asyncio.run(run())
    assert s.steps["warmup"]["status"] == "ok"
    assert any(m["type"] == "instruction" and "warm-up finished" in m["text"] for m in msgs)


def test_async_subscribers_from_threads(cfg):
    async def run():
        s = Session(cfg)
        s.attach_loop()
        got = []

        async def send(msg):
            got.append(msg)

        s.subscribe(send)
        await asyncio.to_thread(s.instruct, "You can start recording.", "action", "ready")
        await asyncio.sleep(0.05)
        return got

    got = asyncio.run(run())
    assert got and got[0]["text"] == "You can start recording."


def test_manual_checks(cfg):
    s = Session(cfg)
    assert not s.checks_done()
    s.check("battery", True)
    s.check("sd_card", True)
    assert s.checks_done()


def test_confirm_step_prefers_current_state(cfg):
    s = Session(cfg)
    s.set_step("lighting", "running")   # stale running step
    s.change_state("remove_probe", force=True)
    assert s.confirm_step() == "remove_probe"


def test_criterion_string_values_translated(cfg):
    s = Session(cfg)
    s.set_locale("fr")
    s.set_criteria([Criterion(name="tv_bottom_hidden", ok=True, value="yes", threshold="yes"),
                    Criterion(name="head_margin", ok=True, value="not measured", threshold=40.0)])
    crit = s.state_json()["criteria"]
    assert crit[0]["value"] == "oui" and crit[0]["threshold"] == "oui" and crit[1]["value"] == "non mesuré"
