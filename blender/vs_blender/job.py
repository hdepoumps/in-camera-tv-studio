"""Entry point run inside Blender (ARCHITECTURE.md §11):

    blender -b [scene.blend] --factory-startup --python-exit-code 1 --python blender/vs_blender/job.py -- job.json

Job file (JSON, written by `studio.render.blender.BlenderEngine`):

- build mode `{"mode": "build", "build_script": path, "blend": path, "scene_folder": path, "config": {...}}`:
  empties the default scene, runs the scene's build script (with `blender/` and the scene folder on `sys.path`;
  the toolkit's `scene_io.load_build_args()` reads `config`, the studio `Config` dump, from this job file) and saves
  the .blend without the UI workspaces that hold a file browser (`io_utils.scrub_ui_paths`: no machine path in a
  committed file).
- render mode `{"mode": "render", ...}`:
  - `window` {u0, v0, width, height}, `render_size` [w, h], `eye_tv` [x, y, z] (camera centre C, TV frame),
    `tv` {resolution_px, active_area_m}, `clip` [start, end];
  - `frames`: loop indices; Blender frame = scene.frame_start + index;
  - `preset` {engine, samples, denoise, ...}, `device` (Cycles device type);
  - `relight` (RelightParams as a dict, optional) and `relight_section` (scene.json `blender.relight`);
  - `clear_scene` (empty the startup scene: no .blend), `inline` {test_points, test_planes, world} (test objects);
  - `output_folder`, `result_path`.
  Outputs per frame: `frame_{index:05d}.png` (16-bit sRGB) and `frame_{index:05d}_position.exr` (Position pass);
  progress lines `VS_PROGRESS {...}` on stdout; a result JSON at `result_path`.
"""
from __future__ import annotations

import os
import runpy
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_BLENDER_DIR = os.path.dirname(_HERE)
if _BLENDER_DIR not in sys.path:
    sys.path.insert(0, _BLENDER_DIR)

import bpy  # noqa: E402

from vs_blender import camera as vs_camera  # noqa: E402
from vs_blender import io_utils, relight, tv_to_blender  # noqa: E402

SPHERE_SEGMENTS = 96     # inline test spheres: enough facets for a symmetric silhouette
SPHERE_RINGS = 48


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _emission_material(name, color_lin, strength):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color_lin, 1.0)
    em.inputs["Strength"].default_value = float(strength)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def add_inline_objects(scene, inline):
    """Test objects given in the job: emissive spheres (`test_points`) and planes facing the camera (`test_planes`,
    in the TV frame, normal +Z_tv), world colour (`world` {color (encoded sRGB), strength})."""
    for k, p in enumerate(inline.get("test_points", [])):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=SPHERE_SEGMENTS, ring_count=SPHERE_RINGS,
                                             radius=float(p["radius"]), location=tv_to_blender(p["position_tv"]))
        obj = bpy.context.active_object
        obj.name = p.get("name", f"VS_TEST_POINT_{k}")
        bpy.ops.object.shade_smooth()
        obj.data.materials.append(_emission_material(obj.name, io_utils.parse_color(p.get("color", "#ffffff")),
                                                     p.get("strength", 1.0)))
    for k, p in enumerate(inline.get("test_planes", [])):
        w, h = (float(v) for v in p["size"])
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=tv_to_blender(p["center_tv"]),
                                         rotation=(1.5707963267948966, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = p.get("name", f"VS_TEST_PLANE_{k}")
        obj.scale = (w, h, 1.0)
        obj.data.materials.append(_emission_material(obj.name, io_utils.parse_color(p.get("color", "#808080")),
                                                     p.get("strength", 1.0)))
    world_cfg = inline.get("world")
    if world_cfg is not None:
        world = scene.world or bpy.data.worlds.new("VS_WORLD")
        scene.world = world
        bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg is not None:
            bg.inputs["Color"].default_value = (*io_utils.parse_color(world_cfg.get("color", "#000000")), 1.0)
            bg.inputs["Strength"].default_value = float(world_cfg.get("strength", 1.0))


def run_build(job):
    clear_scene()
    folder = job.get("scene_folder")
    if folder and folder not in sys.path:
        sys.path.insert(0, folder)
    runpy.run_path(job["build_script"], run_name="__main__")
    blend = os.path.abspath(job["blend"])
    os.makedirs(os.path.dirname(blend), exist_ok=True)
    io_utils.scrub_ui_paths()
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    io_utils.log(io_utils.RESULT_PREFIX, mode="build", blend=blend)
    if job.get("result_path"):
        io_utils.write_json(job["result_path"], {"mode": "build", "blend": blend,
                                                 "blender_version": bpy.app.version_string})


def run_render(job):
    scene = bpy.context.scene
    if job.get("clear_scene"):
        clear_scene()
    add_inline_objects(scene, job.get("inline") or {})

    tv = job["tv"]
    params = vs_camera.blender_camera_params(job["window"], job["eye_tv"], tv["resolution_px"], tv["active_area_m"],
                                             job.get("render_size"))
    clip = job.get("clip", [0.05, 1000.0])
    cam = vs_camera.setup_camera(scene, params, clip[0], clip[1])
    settings = io_utils.apply_preset(scene, job.get("preset") or {}, job.get("device", "CPU"))
    camera_check_px = vs_camera.check_camera(scene, cam, params, job["eye_tv"])
    relit = None
    if job.get("relight"):
        relit = relight.apply_relight(scene, job["relight"], job.get("relight_section") or {})
    out_dir = os.path.abspath(job["output_folder"])
    os.makedirs(out_dir, exist_ok=True)
    node = io_utils.setup_outputs(scene)

    frames = [int(f) for f in job.get("frames", [0])]
    done = []
    t_all = time.time()
    for k, index in enumerate(frames):
        t0 = time.time()
        scene.frame_set(scene.frame_start + index)
        io_utils.prepare_position_output(node, out_dir, index)
        bpy.ops.render.render(write_still=False)
        color = io_utils.save_color_png(scene, os.path.join(out_dir, io_utils.color_name(index)))
        position = io_utils.finalize_position_output(out_dir, index)
        dt = time.time() - t0
        done.append({"index": index, "color": os.path.basename(color), "position": os.path.basename(position),
                     "seconds": dt})
        io_utils.log(io_utils.PROGRESS_PREFIX, done=k + 1, total=len(frames), index=index, seconds=round(dt, 3))

    result = {"mode": "render", "frames": done, "render_seconds": time.time() - t_all,
              "camera_check_px": camera_check_px, "camera": {k: v for k, v in params.items() if k != "intrinsics"},
              "intrinsics": params["intrinsics"], "settings": settings, "relight": relit,
              "blender_version": bpy.app.version_string,
              "resolution": [scene.render.resolution_x, scene.render.resolution_y]}
    if job.get("result_path"):
        io_utils.write_json(job["result_path"], result)
    io_utils.log(io_utils.RESULT_PREFIX, mode="render", frames=len(done), camera_check_px=camera_check_px)


def main():
    job = io_utils.read_job(io_utils.job_path_from_argv())
    if job.get("mode", "render") == "build":
        run_build(job)
    else:
        run_render(job)


if __name__ == "__main__":
    main()
