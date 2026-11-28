"""Tests of scenes/pixal3d_props.py. No real generation is ever started: dry runs or an injected runner only."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.config import load_config  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pp = _load("pixal3d_props", ROOT / "scenes" / "pixal3d_props.py")
TARGET = "fanfa-bodega/lantern-left"


@pytest.fixture(autouse=True)
def no_subprocess(monkeypatch):
    """Any attempt to launch a process fails the test."""
    def forbidden(*a, **k):
        raise AssertionError("a subprocess was launched")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(pp, "_run", forbidden)


@pytest.fixture(scope="module")
def cfg():
    return load_config(use_local=False)


@pytest.fixture(autouse=True)
def no_local_config(monkeypatch):
    """The CLI loads the configuration itself: never with the developer's config/local.yaml in tests."""
    monkeypatch.setattr(pp, "load_config", lambda path=None, overrides=None, use_local=True:
                        load_config(path, overrides, use_local=False))


@pytest.fixture
def scenes_copy(tmp_path):
    dst = tmp_path / "scenes"
    shutil.copytree(ROOT / "scenes" / "fanfa-bodega", dst / "fanfa-bodega")
    return dst


@pytest.fixture
def fake_models3d(tmp_path):
    m3d = tmp_path / "modeles-3d"
    (m3d / "scripts").mkdir(parents=True)
    (m3d / "scripts" / "generer.py").write_text("# stand-in, never run\n", encoding="utf-8")
    py = tmp_path / "venv" / "python.exe"
    py.parent.mkdir()
    py.write_text("", encoding="utf-8")
    (m3d / "CLAUDE.md").write_text(f'Run:\n\n```\n"{py}" scripts\\generer.py image.png\n```\n', encoding="utf-8")
    return m3d, py


def test_slots_inventory(cfg):
    slots = pp.list_slots(cfg)
    assert len(slots) >= 16
    assert len({s.target for s in slots}) == len(slots)
    for s in slots:
        assert s.brief and s.target_height_m and s.target_height_m > 0
        assert s.faces == 150_000 and s.texture == 4096 and s.resolution == 1536
        assert s.model_name == pp.clean_name(f"{s.scene_id}-{s.object_id}")
    assert TARGET in {s.target for s in slots}


def test_committed_list_is_up_to_date(cfg):
    committed = (ROOT / "scenes" / pp.LIST_FILE).read_text(encoding="utf-8")
    assert committed == pp.render_markdown(pp.list_slots(cfg), pp.slot_visibility(cfg))
    for forbidden in ("C:\\Users", "D:\\AI", "ComfyUI-Desktop"):
        assert forbidden not in committed


def test_find_comfy_python(fake_models3d, tmp_path):
    m3d, py = fake_models3d
    assert pp.find_comfy_python(m3d) == py
    assert pp.find_comfy_python(tmp_path / "missing") is None


def test_find_slot_errors(cfg):
    slots = pp.list_slots(cfg)
    with pytest.raises(ValueError):
        pp.find_slot("no-slash", slots)
    with pytest.raises(ValueError):
        pp.find_slot("fanfa-bodega/unknown", slots)


def test_dry_run_builds_the_command_and_writes_nothing(cfg, scenes_copy, fake_models3d, tmp_path):
    m3d, py = fake_models3d
    image = tmp_path / "lantern.png"
    image.write_bytes(b"png")
    scene_file = scenes_copy / "fanfa-bodega" / "scene.json"
    before = scene_file.read_bytes()
    r = pp.generate(TARGET, image, cfg=cfg, dry_run=True, models3d_dir=m3d, folder=scenes_copy)
    assert not r.executed
    assert r.command == [str(py), str(m3d / "scripts" / "generer.py"), str(image.resolve()),
                         "--modele", "pixal3d", "--resolution", "1536", "--faces", "150000", "--texture", "4096",
                         "--nom", "fanfa-bodega-lantern-left"]
    assert r.src == "models/lantern-left.glb"
    assert r.glb_destination == scenes_copy / "fanfa-bodega" / "models" / "lantern-left.glb"
    assert scene_file.read_bytes() == before
    assert not (scenes_copy / "fanfa-bodega" / "models").exists()
    assert "dry run" in r.message


def test_dry_run_without_python_uses_a_placeholder(cfg, scenes_copy, tmp_path):
    r = pp.generate(TARGET, tmp_path / "missing.png", cfg=cfg, dry_run=True, models3d_dir=tmp_path / "none",
                    folder=scenes_copy)
    assert r.command[0] == pp.PYTHON_PLACEHOLDER
    assert "not found" in r.message


def test_real_run_requires_python_and_image(cfg, scenes_copy, fake_models3d, tmp_path):
    with pytest.raises(FileNotFoundError):
        pp.generate(TARGET, tmp_path / "x.png", cfg=cfg, models3d_dir=tmp_path / "none", folder=scenes_copy)
    m3d, _ = fake_models3d
    with pytest.raises(FileNotFoundError):
        pp.generate(TARGET, tmp_path / "x.png", cfg=cfg, models3d_dir=m3d, folder=scenes_copy,
                    runner=lambda c, cwd: (0, ""))


def test_injected_runner_copies_the_model_and_sets_src(cfg, scenes_copy, fake_models3d, tmp_path):
    m3d, _ = fake_models3d
    image = tmp_path / "lantern.png"
    image.write_bytes(b"png")
    calls = []

    def runner(command, cwd):
        calls.append((command, cwd))
        out_dir = m3d / "modeles" / "fanfa-bodega-lantern-left_2"     # generer.py adds _2 on a name collision
        out_dir.mkdir(parents=True)
        glb = out_dir / "fanfa-bodega-lantern-left_2.glb"
        glb.write_bytes(b"glTF-fake")
        return 0, f"Terminé en 14 min 2 s.\nModèle  : {glb}\nAperçu  : {out_dir / 'apercu.png'}\n"

    r = pp.generate(TARGET, image, cfg=cfg, models3d_dir=m3d, folder=scenes_copy, runner=runner)
    assert r.code == 0 and r.executed, r.message
    assert calls and calls[0][1] == m3d
    dest = scenes_copy / "fanfa-bodega" / "models" / "lantern-left.glb"
    assert dest.read_bytes() == b"glTF-fake"
    scene = json.loads((scenes_copy / "fanfa-bodega" / "scene.json").read_text(encoding="utf-8"))
    slot = next(o for o in scene["objects"] if o["id"] == "lantern-left")
    assert slot["src"] == "models/lantern-left.glb"
    # the file stays a valid scene with the same layout
    assert (scenes_copy / "fanfa-bodega" / "scene.json").read_text(encoding="utf-8") == pp.format_json(scene) + "\n"
    slots = pp.list_slots(folder=scenes_copy)
    assert next(s for s in slots if s.object_id == "lantern-left").src == "models/lantern-left.glb"


def test_failed_generation_leaves_the_scene_untouched(cfg, scenes_copy, fake_models3d, tmp_path):
    m3d, _ = fake_models3d
    image = tmp_path / "lantern.png"
    image.write_bytes(b"png")
    scene_file = scenes_copy / "fanfa-bodega" / "scene.json"
    before = scene_file.read_bytes()
    r = pp.generate(TARGET, image, cfg=cfg, models3d_dir=m3d, folder=scenes_copy, runner=lambda c, cwd: (3, "boom"))
    assert r.code == 3 and "failed" in r.message
    r2 = pp.generate(TARGET, image, cfg=cfg, models3d_dir=m3d, folder=scenes_copy, runner=lambda c, cwd: (0, "ok"))
    assert r2.code == 1 and "no .glb" in r2.message
    assert scene_file.read_bytes() == before


def test_cli_dry_run(capsys, tmp_path, fake_models3d):
    m3d, _ = fake_models3d
    image = tmp_path / "img.png"
    image.write_bytes(b"png")
    code = pp.main(["--generate", TARGET, "--image", str(image), "--dry-run", "--models-3d", str(m3d)])
    out = capsys.readouterr().out
    assert code == 0
    assert "--modele pixal3d --resolution 1536 --faces 150000 --texture 4096 --nom fanfa-bodega-lantern-left" in out
    assert "dry run" in out


def test_cli_list_writes_markdown(capsys, tmp_path):
    out_md = tmp_path / "list.md"
    assert pp.main(["--output", str(out_md)]) == 0
    text = out_md.read_text(encoding="utf-8")
    assert text.startswith("# Pixal3D props to generate")
    assert "| `lantern-left` (left golden lantern) | 0.40 m | to do | yes (" in text
    assert "| `barrel` (barrel) | 0.90 m | to do | TV only: low priority |" in text


def test_slot_visibility(cfg):
    vis = pp.slot_visibility(cfg)
    slots = pp.list_slots(cfg)
    assert set(vis) == {s.target for s in slots}
    cam, tv = vis["fanfa-bodega/barrel"]
    assert cam == 0 and tv > 0                       # beside the TV area the camera sees: never in the video
    assert vis["fanfa-banda-bandstand/bandstand"][0] > 0.05
    assert pp.visibility_text((0.0, 0.0)) == "not visible: skip"
    assert pp.visibility_text((0.0005, 0.01)).startswith("barely")
    assert pp.visibility_text(None) == "-"


def test_cli_unknown_target(capsys, tmp_path):
    image = tmp_path / "img.png"
    image.write_bytes(b"png")
    assert pp.main(["--generate", "fanfa-bodega/nothing", "--image", str(image), "--dry-run"]) == 2
