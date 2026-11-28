"""3D model slots ("gltf" objects) of the scenes, and their generation with Pixal3D.

- No option: lists every slot (scene, object, brief, target height) and writes scenes/props_to_generate.md.
- `--generate SCENE/OBJECT --image PATH`: runs the presenter's local pipeline (../modeles-3d/scripts/generer.py,
  with the ComfyUI python given in that folder's CLAUDE.md) with Pixal3D, copies the .glb into
  scenes/<id>/models/ and sets "src" in scene.json. `--dry-run` prints what would be done without running or
  writing anything.

A generation takes about 4 to 12 minutes at the 1536 / 4096 defaults (a multi-view one about 20) and keeps the
GPU busy: run it only on purpose.

Usage
    .venv/Scripts/python.exe scenes/pixal3d_props.py
    .venv/Scripts/python.exe scenes/pixal3d_props.py --generate fanfa-bodega/lantern-left --image lantern.png --dry-run
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

SCENES_DIR = Path(__file__).resolve().parent
ROOT = SCENES_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.config import load_config, project_path  # noqa: E402
from studio.contracts import Config  # noqa: E402

DEFAULT_MODELS3D_DIR = ROOT.parent / "modeles-3d"   # the presenter's local Pixal3D pipeline (sibling folder)
DEFAULT_FACES = 150_000       # plenty for a blurred backdrop prop, far below the workflow's 700 000
DEFAULT_TEXTURE = 4096
DEFAULT_RESOLUTION = 1536    # generator voxel resolution: finer detail than 1024 and faster on the reference GPU
MODELS_SUBDIR = "models"      # scenes/<id>/models/<object>.glb
LIST_FILE = "props_to_generate.md"
PYTHON_PLACEHOLDER = "<comfyui-python>"
VISIBLE_SHARE = 0.001         # below 0.1 % of the camera frame a prop is "barely visible" (display wording only)
VISIBILITY_STEP_PX = 8.0      # ray sampling step used for the visibility column

Runner = Callable[[list[str], Path], tuple[int, str]]


@dataclass
class Slot:
    scene_id: str
    brand: str
    object_id: str
    name: str
    brief: str
    target_height_m: Optional[float]
    src: Optional[str]
    faces: int
    texture: int
    resolution: int
    scene_file: Path

    @property
    def target(self) -> str:
        return f"{self.scene_id}/{self.object_id}"

    @property
    def model_name(self) -> str:
        """Name passed to generer.py --nom (same cleaning as generer.py)."""
        return clean_name(f"{self.scene_id}-{self.object_id}")


@dataclass
class GenerationResult:
    command: list[str]
    glb_source: Optional[Path]
    glb_destination: Path
    src: str
    scene_file: Path
    executed: bool
    code: int = 0
    message: str = ""


def clean_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


# ---------------------------------------------------------------------------
# Readable JSON (short arrays on one line): same layout for every scene
# ---------------------------------------------------------------------------

def format_json(value: Any, indent: int = 2, width: int = 110, _level: int = 0) -> str:
    """Indented JSON; any block whose compact form fits in `width` stays on one line."""
    compact = json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    if len(compact) + indent * _level <= width or not isinstance(value, (dict, list)) or not value:
        return compact
    pad = " " * (indent * (_level + 1))
    end = " " * (indent * _level)
    if isinstance(value, dict):
        body = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {format_json(v, indent, width, _level + 1)}"
                for k, v in value.items()]
        return "{\n" + ",\n".join(body) + "\n" + end + "}"
    body = [pad + format_json(v, indent, width, _level + 1) for v in value]
    return "[\n" + ",\n".join(body) + "\n" + end + "]"


def write_scene(path: Path, scene: dict[str, Any]) -> None:
    path.write_text(format_json(scene) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def iter_gltf(objects: Iterable[Any]) -> Iterable[dict[str, Any]]:
    for o in objects:
        if not isinstance(o, dict):
            continue
        if o.get("type") == "gltf":
            yield o
        elif o.get("type") == "group":
            yield from iter_gltf(o.get("children") or [])


def scenes_dir(cfg: Config) -> Path:
    return project_path(cfg, cfg.scenes.folder)


def list_slots(cfg: Optional[Config] = None, folder: Optional[Path] = None) -> list[Slot]:
    """Every gltf slot of every scene (order: scene, then file order)."""
    folder = Path(folder) if folder else scenes_dir(cfg or load_config())
    out: list[Slot] = []
    for scene_file in sorted(folder.glob("*/scene.json")):
        scene = json.loads(scene_file.read_text(encoding="utf-8"))
        for o in iter_gltf(scene.get("objects") or []):
            px = o.get("pixal3d") or {}
            out.append(Slot(
                scene_id=scene.get("id", scene_file.parent.name), brand=scene.get("brand", "?"),
                object_id=o["id"], name=o.get("name") or o["id"], brief=px.get("brief", ""),
                target_height_m=o.get("target_height_m"), src=o.get("src"),
                faces=int(px.get("faces", DEFAULT_FACES)), texture=int(px.get("texture", DEFAULT_TEXTURE)),
                resolution=int(px.get("resolution", DEFAULT_RESOLUTION)),
                scene_file=scene_file))
    return out


def _check_scenes():
    """The sibling module scenes/check_scenes.py (ray casting), loaded once."""
    mod = sys.modules.get("check_scenes")
    if mod is None:
        spec = importlib.util.spec_from_file_location("check_scenes", SCENES_DIR / "check_scenes.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["check_scenes"] = mod
        spec.loader.exec_module(mod)
    return mod


def slot_visibility(cfg: Config, folder: Optional[Path] = None,
                    step_px: float = VISIBILITY_STEP_PX) -> dict[str, tuple[float, float]]:
    """target -> (share of the camera frame, share of the TV image) at the assumed pose (check_scenes ray casting).
    A prop outside the camera frame never appears in the video, whatever the TV shows."""
    cs = _check_scenes()
    folder = Path(folder) if folder else scenes_dir(cfg)
    out: dict[str, tuple[float, float]] = {}
    for scene_file in sorted(folder.glob("*/scene.json")):
        scene = json.loads(scene_file.read_text(encoding="utf-8"))
        _, m = cs.analyze_views(scene, cfg, step_px)
        for slot_id, cam in m["slot_camera_share"].items():
            out[f"{scene.get('id', scene_file.parent.name)}/{slot_id}"] = (cam, m["slot_tv_share"][slot_id])
    return out


def visibility_text(share: Optional[tuple[float, float]]) -> str:
    if share is None:
        return "-"
    cam, tv = share
    if cam >= VISIBLE_SHARE:
        return f"yes ({100 * cam:.1f} % of the frame)"
    if cam > 0:
        return "barely (< 0.1 % of the frame)"
    if tv > 0:
        return "TV only: low priority"
    return "not visible: skip"


def render_markdown(slots: list[Slot], visibility: Optional[dict[str, tuple[float, float]]] = None) -> str:
    """Markdown list of the slots. `visibility` (from slot_visibility) adds the "In the video" column."""
    lines = [
        "# Pixal3D props to generate",
        "",
        "Generated by `scenes/pixal3d_props.py` (do not edit by hand: change the `scene.json` files and run it again).",
        "",
        "Source image to prepare for each object (rule of the local Pixal3D pipeline): **a single object, whole in the "
        "frame, neutral background, flat lighting, three-quarter view**. Light, matte colours (no black: the TV "
        "reflects the room in dark areas).",
        "",
        "\"In the video\" is measured at the reference pose (camera 1.15 m high, presenter 2.0 m from the camera and "
        "0.35 m from the screen): the camera only sees about 0.8 m of the TV's width, so a prop shown only on the TV "
        "never reaches the video. Generate the visible ones first.",
        "",
        "Generation (about 4 to 12 min each at 1536 / 4096, GPU busy):",
        "",
        "```",
        ".venv\\Scripts\\python.exe scenes\\pixal3d_props.py --generate <scene>/<object> --image <image.png> --dry-run",
        "```",
        "",
        "Remove `--dry-run` to really run it. The `.glb` is copied to `scenes/<scene>/models/<object>.glb` and `src` is "
        "updated; the renderer rescales it to the target height.",
        "",
    ]
    done = sum(1 for s in slots if s.src)
    summary = f"**{len(slots)} slots, {done} model(s) already generated"
    if visibility is not None:
        seen = sum(1 for s in slots if visibility.get(s.target, (0.0, 0.0))[0] > 0)
        summary += f", {seen} visible in the camera frame"
    lines.append(summary + ".**")
    lines.append("")
    current = None
    for s in slots:
        if s.scene_id != current:
            current = s.scene_id
            header = "| Object | Target height | Status |"
            rule = "| --- | --- | --- |"
            if visibility is not None:
                header += " In the video |"
                rule += " --- |"
            lines += ["", f"## {s.scene_id} ({s.brand})", "", header + " Brief (source image) |", rule + " --- |"]
        h = f"{s.target_height_m:.2f} m" if s.target_height_m else "-"
        status = f"done: `{s.src}`" if s.src else "to do"
        brief = s.brief.replace("|", "\\|").replace("\n", " ")
        vis = f" {visibility_text(visibility.get(s.target))} |" if visibility is not None else ""
        lines.append(f"| `{s.object_id}` ({s.name}) | {h} | {status} |{vis} {brief} |")
    lines.append("")
    return "\n".join(lines)


def write_list(slots: list[Slot], path: Optional[Path] = None,
               visibility: Optional[dict[str, tuple[float, float]]] = None) -> Path:
    path = Path(path) if path else (SCENES_DIR / LIST_FILE)
    path.write_text(render_markdown(slots, visibility), encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def find_comfy_python(models3d_dir: Path) -> Optional[Path]:
    """ComfyUI venv python, read from the CLAUDE.md of the models folder (first quoted "...python.exe" path)."""
    doc = Path(models3d_dir) / "CLAUDE.md"
    if not doc.exists():
        return None
    m = re.search(r'"([^"\n]*python(?:\.exe)?)"', doc.read_text(encoding="utf-8", errors="replace"))
    return Path(m.group(1)) if m else None


def find_slot(target: str, slots: list[Slot]) -> Slot:
    if "/" not in target:
        raise ValueError("the target must be written SCENE/OBJECT")
    for s in slots:
        if s.target == target:
            return s
    known = ", ".join(s.target for s in slots) or "none"
    raise ValueError(f"unknown slot: {target} (known: {known})")


def generation_command(slot: Slot, image: Path, python: Path | str, models3d_dir: Path,
                       faces: Optional[int] = None, texture: Optional[int] = None,
                       resolution: Optional[int] = None) -> list[str]:
    return [str(python), str(Path(models3d_dir) / "scripts" / "generer.py"), str(Path(image).resolve()),
            "--modele", "pixal3d", "--resolution", str(resolution or slot.resolution),
            "--faces", str(faces or slot.faces), "--texture", str(texture or slot.texture),
            "--nom", slot.model_name]


def _produced_glb(output: str, models3d_dir: Path, name: str, start: float) -> Optional[Path]:
    """The .glb announced by generer.py (its "Modèle  : ..." line), else the newest one in modeles/<name>*/.
    generer.py appends _2, _3... to the folder when the name already exists, hence the glob."""
    # "Mod.le": the accented letter may come out in any encoding from the child process
    m = re.search(r"Mod.{1,2}le\s*:\s*(.+\.glb)\s*$", output, flags=re.MULTILINE | re.IGNORECASE)
    if m and Path(m.group(1).strip()).exists():
        return Path(m.group(1).strip())
    candidates = [p for d in (Path(models3d_dir) / "modeles").glob(f"{name}*") if d.is_dir()
                  for p in d.glob("*.glb") if p.stat().st_mtime >= start - 1]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _run(command: list[str], cwd: Path) -> tuple[int, str]:
    """Runs the command, echoing its output as it comes; returns (code, output)."""
    lines: list[str] = []
    with subprocess.Popen(command, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as p:
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        code = p.wait()
    return code, "".join(lines)


def set_src(scene_file: Path, object_id: str, src: Optional[str]) -> None:
    scene = json.loads(Path(scene_file).read_text(encoding="utf-8"))
    found = False
    for o in iter_gltf(scene.get("objects") or []):
        if o.get("id") == object_id:
            o["src"] = src
            found = True
    if not found:
        raise ValueError(f"gltf object {object_id!r} not in {scene_file}")
    write_scene(Path(scene_file), scene)


def generate(target: str, image: str | Path, *, cfg: Optional[Config] = None, dry_run: bool = False,
             python: Optional[str | Path] = None, models3d_dir: Optional[str | Path] = None,
             faces: Optional[int] = None, texture: Optional[int] = None, resolution: Optional[int] = None,
             runner: Optional[Runner] = None,
             folder: Optional[str | Path] = None) -> GenerationResult:
    """Generates the model of a slot ("scene/object") from an image, copies it and sets src.

    `runner(command, cwd) -> (code, output)` replaces the real launch (tests). With `dry_run`, nothing is run or
    written. `folder` replaces the scenes folder (tests)."""
    cfg = cfg or load_config()
    m3d = Path(models3d_dir) if models3d_dir else DEFAULT_MODELS3D_DIR
    slot = find_slot(target, list_slots(cfg, Path(folder) if folder else None))
    image = Path(image)
    py: Optional[Path | str] = Path(python) if python else find_comfy_python(m3d)
    if py is None:
        if not dry_run:
            raise FileNotFoundError(f"ComfyUI python not found (no --python, no path in {m3d / 'CLAUDE.md'})")
        py = PYTHON_PLACEHOLDER
    command = generation_command(slot, image, py, m3d, faces, texture, resolution)
    src = f"{MODELS_SUBDIR}/{clean_name(slot.object_id)}.glb"
    dest = slot.scene_file.parent / src
    res = GenerationResult(command, None, dest, src, slot.scene_file, executed=not dry_run)
    if dry_run:
        missing = [str(p) for p in (image, py, m3d / "scripts" / "generer.py")
                   if str(p) == PYTHON_PLACEHOLDER or not Path(p).exists()]
        res.message = "dry run: nothing is launched or written" + (f" (not found: {', '.join(missing)})"
                                                                     if missing else "")
        return res
    if not image.is_file():
        raise FileNotFoundError(f"image not found: {image}")
    start = time.time()
    code, output = (runner or _run)(command, m3d)
    res.code = code
    if code != 0:
        res.message = f"generer.py failed (code {code})"
        return res
    glb = _produced_glb(output, m3d, slot.model_name, start)
    if glb is None:
        res.code = 1
        res.message = "generation finished but no .glb was found"
        return res
    res.glb_source = glb
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(glb, dest)
    set_src(slot.scene_file, slot.object_id, src)
    res.message = f"model copied to {dest}; src = {src}"
    return res


def _utf8_output() -> None:
    """Windows console (cp1252): force UTF-8 so that any character prints."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Pixal3D slots of the scenes; generation of one model.")
    p.add_argument("--config", help="configuration file (default: config/studio.yaml)")
    p.add_argument("--generate", metavar="SCENE/OBJECT", help="slot to generate")
    p.add_argument("--image", help="source image of the object (single object, neutral background, three-quarter)")
    p.add_argument("--dry-run", action="store_true", help="print the command without running or writing anything")
    p.add_argument("--python", help="ComfyUI venv python (default: read from the models folder's CLAUDE.md)")
    p.add_argument("--models-3d", dest="models3d", help="local Pixal3D pipeline folder (default: ../modeles-3d)")
    p.add_argument("--faces", type=int, help="target face count (default: the scene's, else 150 000)")
    p.add_argument("--texture", type=int, choices=(1024, 2048, 4096), help="texture size (default: the scene's, else 4096)")
    p.add_argument("--resolution", type=int, help="generator resolution, 1024 to 2048 in steps of 128 (default: the scene's, else 1536)")
    p.add_argument("--output", help="path of the Markdown list (default: scenes/props_to_generate.md)")
    args = p.parse_args(argv)
    _utf8_output()
    cfg = load_config(args.config)

    if not args.generate:
        slots = list_slots(cfg)
        visibility = slot_visibility(cfg)
        for s in slots:
            h = f"{s.target_height_m:.2f} m" if s.target_height_m else "-"
            print(f"{s.target:<48} {h:>8}  {'done' if s.src else 'to do':<6} "
                  f"{visibility_text(visibility.get(s.target)):<30} {s.brief[:60]}")
        path = write_list(slots, Path(args.output) if args.output else None, visibility)
        print(f"\n{len(slots)} slots -> {path}")
        return 0
    if not args.image:
        p.error("--generate needs --image PATH")
    try:
        r = generate(args.generate, args.image, cfg=cfg, dry_run=args.dry_run, python=args.python,
                     models3d_dir=args.models3d, faces=args.faces, texture=args.texture,
                     resolution=args.resolution)
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print("Command:", subprocess.list2cmdline(r.command))
    print(f"Copy   : <produced glb> -> {r.glb_destination}")
    print(f"src    : {r.src}  (in {r.scene_file})")
    print(r.message)
    return r.code


if __name__ == "__main__":
    sys.exit(main())
