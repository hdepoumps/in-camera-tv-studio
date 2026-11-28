"""Command line (parser, calculator and verdict printing; no 3D generation, no server)."""
from __future__ import annotations

import sys
import types

import studio.__main__ as cli
from studio.contracts import Calibration, CameraModel, Criterion, SetupResult


def test_parser():
    p = cli.build_parser()
    a = p.parse_args(["--lang", "fr", "calculator", "--gap", "0.3", "--camera-height", "1.2"])
    assert a.lang == "fr" and a.presenter_to_screen_m == 0.3 and a.camera_height_m == 1.2
    a = p.parse_args(["serve", "--simulation", "--port", "9000"])
    assert a.simulation and a.port == 9000
    a = p.parse_args(["calibrate", "--simulation", "--scene", "fanfa-test"])
    assert a.scene == "fanfa-test"
    assert p.parse_args(["patterns", "--out", "x"]).out == "x"


def test_calibrate_requires_simulation(capsys):
    assert cli.main(["--lang", "en", "calibrate"]) == 2
    assert "pilot console" in capsys.readouterr().err


def test_calculator_prints(monkeypatch, capsys):
    seen = {}

    def compute(assumptions, cfg, camera=None, locale="en"):
        seen["a"] = assumptions
        return SetupResult(head_on_tv_m=1.0, screen_top_min_m=1.4, screen_top_actual_m=1.5, head_margin_on_tv_m=0.1,
                           field_at_tv_m=(1.0, 1.8), seam_px=400, seam_pct=20, tv_blur_px=3, min_gap_2px_m=0.2,
                           min_gap_3px_m=0.3, table_hides_bottom=True, table_on_tv_m=0.2,
                           side_extension_needed=False, moire_verdict="ok", instructions=[f"translated:{locale}"])

    monkeypatch.setitem(sys.modules, "studio.geometry.calculator", types.SimpleNamespace(compute=compute))
    assert cli.main(["--lang", "fr", "calculator", "--gap", "0.42"]) == 0
    out = capsys.readouterr().out
    assert seen["a"].presenter_to_screen_m == 0.42
    assert "Hypothèses" in out and "moire_verdict: ok" in out and "translated:fr" in out


def test_print_verdict_translated():
    cam = CameraModel(width=2, height=2, K=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    calib = Calibration(date="d", camera=cam, delta_e={"mean": 1.23},
                        criteria=[Criterion(name="moire", ok=False, value=0.3, threshold=0.15,
                                            message="Moire visible: move a little away from the screen.")])
    lines = []
    cli.print_verdict(calib, None, lines.append, "fr")
    text = "\n".join(lines)
    assert "Verdict, critère par critère" in text and "[--] moire 0.3 (seuil 0.15)" in text
    assert "Moiré visible" in text and "Prêt à filmer : non" in text and "non enregistrée" in text
