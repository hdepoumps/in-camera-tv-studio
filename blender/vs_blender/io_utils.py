"""Job file, render settings and outputs of the Blender side (ARCHITECTURE.md §11).

- Colour management: view transform "Standard", look "None", exposure 0, gamma 1, display "sRGB", no curves, no
  white balance, no dithering: an emissive colour c (linear) is saved as enc(c) in the PNG.
- Colour image: 16-bit RGB PNG (encoded sRGB) saved from the Render Result (`Image.save_render`).
- Geometry: the Position pass (world coordinates, Blender axes) written by a compositor File Output node as a
  single-layer float32 OpenEXR (channels X, Y, Z, ZIP). The compositor also routes the Combined image to its Group
  Output, unchanged. The background has an empty (zero) position.
- Frame naming: `frame_{index:05d}.png` and `frame_{index:05d}_position.exr` (index = loop index).
- Device: Cycles on the configured device type (HIP for AMD; CPU fallback reported); EEVEE ("BLENDER_EEVEE",
  "BLENDER_EEVEE_NEXT" on 4.2-4.x). Depth of field and motion blur off, film not transparent.
- Presets {engine, samples, denoise, scale}: `scale` is applied by the caller through the render size (the window
  mapping stays exact, see `vs_blender.camera`).

Only `bpy` and the standard library are used. Verified with Blender 5.3.0.
"""
from __future__ import annotations

import glob
import json
import os
import sys

COMPOSITOR_NAME = "VS_COMPOSITOR"
POSITION_NODE = "VS_POSITION_OUTPUT"
POSITION_ITEM = "position"
PROGRESS_PREFIX = "VS_PROGRESS"
RESULT_PREFIX = "VS_RESULT"


# ---------------------------------------------------------------------------
# Job file and naming
# ---------------------------------------------------------------------------

def job_path_from_argv(argv=None):
    """The job file path: the first argument after `--` on Blender's command line."""
    argv = list(sys.argv if argv is None else argv)
    if "--" not in argv or argv.index("--") + 1 >= len(argv):
        raise SystemExit("usage: blender -b [file.blend] --python blender/vs_blender/job.py -- job.json")
    return argv[argv.index("--") + 1]


def read_job(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def color_name(index):
    return f"frame_{int(index):05d}.png"


def position_name(index):
    return f"frame_{int(index):05d}_{POSITION_ITEM}.exr"


def log(prefix, **fields):
    """One machine-readable line on stdout (parsed by studio.render.blender)."""
    print(prefix + " " + json.dumps(fields, separators=(",", ":")), flush=True)


def scrub_ui_paths():
    """Drop the workspaces that hold a file browser before saving a .blend.

    The factory start-up UI keeps a file browser (Shading workspace) whose folder history holds the user's home
    folder, and `wm.save_as_mainfile` writes it into the file: a committed .blend would leak a machine path. A
    backdrop needs no UI."""
    import bpy

    doomed = [ws for ws in bpy.data.workspaces
              if any(sp.type == "FILE_BROWSER" for sc in ws.screens for area in sc.areas for sp in area.spaces)]
    if doomed:
        bpy.data.batch_remove(doomed)
    return len(doomed)


def srgb_to_linear(c):
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def parse_color(value):
    """'#rrggbb' or [r, g, b] (encoded sRGB 0..1) -> linear (r, g, b)."""
    if isinstance(value, str):
        h = value.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    else:
        rgb = [float(v) for v in value][:3]
    return tuple(srgb_to_linear(v) for v in rgb)


# ---------------------------------------------------------------------------
# Render settings
# ---------------------------------------------------------------------------

def set_color_management(scene):
    vs = scene.view_settings
    scene.display_settings.display_device = "sRGB"
    vs.view_transform = "Standard"
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0
    vs.use_curve_mapping = False
    if hasattr(vs, "use_white_balance"):
        vs.use_white_balance = False
    scene.render.dither_intensity = 0.0


def set_engine(scene, engine):
    """Select the render engine; "BLENDER_EEVEE" falls back to "BLENDER_EEVEE_NEXT" (Blender 4.2-4.x)."""
    try:
        scene.render.engine = engine
    except TypeError:
        if engine == "BLENDER_EEVEE":
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        else:
            raise
    return scene.render.engine


def setup_device(scene, device):
    """Cycles compute device. Returns the device actually used ("HIP", "CPU", ...)."""
    device = str(device or "CPU").upper()
    if device == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    import bpy
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.get_devices()
        found = False
        for d in prefs.devices:
            d.use = d.type == device
            found = found or d.use
    except (KeyError, TypeError, AttributeError) as e:
        print(f"VS_WARNING Cycles device {device} unavailable ({e}): using the CPU", flush=True)
        found = False
    if not found:
        print(f"VS_WARNING no {device} device found: using the CPU", flush=True)
        scene.cycles.device = "CPU"
        return "CPU"
    scene.cycles.device = "GPU"
    return device


def apply_preset(scene, preset, device):
    """Engine, samples and denoising of a preset; fixed settings shared by every render. Returns a summary."""
    engine = set_engine(scene, preset.get("engine", "BLENDER_EEVEE"))
    samples = int(preset.get("samples", 32))
    used_device = "GPU"
    if engine == "CYCLES":
        used_device = setup_device(scene, device)
        c = scene.cycles
        c.samples = samples
        c.use_denoising = bool(preset.get("denoise", False))
        if hasattr(c, "use_animated_seed"):
            c.use_animated_seed = False       # same noise pattern on every frame of a loop (no static-area shimmer)
        c.seed = int(preset.get("seed", 0))
    else:
        scene.eevee.taa_render_samples = samples
    r = scene.render
    r.film_transparent = False
    r.use_motion_blur = False
    r.use_compositing = True
    r.use_sequencer = False
    if hasattr(r, "use_persistent_data"):
        r.use_persistent_data = True          # keep the scene data between the frames of a sequence (Cycles)
    for obj in scene.objects:
        if obj.type == "CAMERA":
            obj.data.dof.use_dof = False
    set_color_management(scene)
    return {"engine": engine, "samples": samples, "device": used_device,
            "denoise": bool(preset.get("denoise", False)) if engine == "CYCLES" else False}


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def setup_outputs(scene):
    """Enable the Position pass and build the compositor: Render Layers -> Group Output (Combined unchanged) and
    Position -> File Output (single-layer float32 EXR). Returns the File Output node."""
    import bpy

    for vl in scene.view_layers:
        vl.use_pass_position = True
    if not hasattr(scene, "compositing_node_group"):
        return _setup_outputs_legacy(scene)
    tree = bpy.data.node_groups.get(COMPOSITOR_NAME)
    if tree is None:
        tree = bpy.data.node_groups.new(COMPOSITOR_NAME, "CompositorNodeTree")
    tree.nodes.clear()
    if not any(s.in_out == "OUTPUT" and s.name == "Image" for s in tree.interface.items_tree
               if getattr(s, "item_type", "SOCKET") == "SOCKET"):
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = tree.nodes.new("CompositorNodeRLayers")
    rl.scene = scene
    out = tree.nodes.new("NodeGroupOutput")
    tree.links.new(rl.outputs["Image"], out.inputs["Image"])
    fo = tree.nodes.new("CompositorNodeOutputFile")
    fo.name = POSITION_NODE
    _exr_format(fo.format)
    fo.file_output_items.clear()
    fo.file_output_items.new("VECTOR", POSITION_ITEM)
    tree.links.new(rl.outputs["Position"], fo.inputs[POSITION_ITEM])
    scene.compositing_node_group = tree
    return fo


def _exr_format(fmt):
    if hasattr(fmt, "media_type"):
        fmt.media_type = "IMAGE"
    fmt.file_format = "OPEN_EXR"
    fmt.color_depth = "32"
    fmt.exr_codec = "ZIP"
    try:
        fmt.color_mode = "RGB"
    except TypeError:
        pass


def _setup_outputs_legacy(scene):
    """Blender 4.x compositor (scene.node_tree). Not verified (only Blender 5.3.0 was available)."""
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], comp.inputs["Image"])
    fo = tree.nodes.new("CompositorNodeOutputFile")
    fo.name = POSITION_NODE
    _exr_format(fo.format)
    fo.file_slots.clear()
    fo.file_slots.new(POSITION_ITEM)
    tree.links.new(rl.outputs["Position"], fo.inputs[POSITION_ITEM])
    return fo


def prepare_position_output(node, folder, index):
    """Point the File Output node at `folder` for this frame (the produced file is renamed by
    `finalize_position_output`)."""
    prefix = f"frame_{int(index):05d}_"
    if hasattr(node, "directory"):
        node.directory = folder
        node.file_name = prefix
    else:   # Blender 4.x
        node.base_path = os.path.join(folder, prefix)
    for stale in glob.glob(os.path.join(glob.escape(folder), prefix + POSITION_ITEM + "*.exr")):
        os.remove(stale)


def finalize_position_output(folder, index):
    """Rename what the File Output node wrote (it may append a frame number) to `position_name(index)`."""
    target = os.path.join(folder, position_name(index))
    prefix = f"frame_{int(index):05d}_"
    candidates = [p for p in glob.glob(os.path.join(glob.escape(folder), prefix + "*" + POSITION_ITEM + "*.exr"))
                  if os.path.abspath(p) != os.path.abspath(target)]
    if not candidates:
        if os.path.exists(target):
            return target
        raise RuntimeError(f"The Position pass was not written for frame {index} in {folder}")
    newest = max(candidates, key=os.path.getmtime)
    os.replace(newest, target)
    return target


def save_color_png(scene, path):
    """Save the Render Result (view transform applied) as a 16-bit RGB PNG."""
    import bpy

    s = scene.render.image_settings
    if hasattr(s, "media_type"):
        s.media_type = "IMAGE"
    s.file_format = "PNG"
    s.color_mode = "RGB"
    s.color_depth = "16"
    s.compression = 15
    bpy.data.images["Render Result"].save_render(path, scene=scene)
    if not os.path.exists(path):
        raise RuntimeError(f"The colour image was not written: {path}")
    return path
