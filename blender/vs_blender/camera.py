"""Blender camera for an extended window of the TV plane (ARCHITECTURE.md §11).

The window is a rectangle of the panel plane Z = 0 sampled at the TV pixel pitch: window pixel (i, j) (OpenCV
convention, integer = pixel centre) is the TV pixel (u, v) = (i + u0, j + v0), i.e. the panel point
X = (u - (W_tv - 1)/2)·pitch_x, Y = ((H_tv - 1)/2 - v)·pitch_y. A render of R_w × R_h pixels covers the same
rectangle [-0.5, W - 0.5] × [-0.5, H - 0.5] of window coordinates (render pixel i' <-> i = (i' + 0.5)·W/R_w - 0.5).

Derivation. The eye is C = (C_x, C_y, C_z) (TV frame, C_z > 0). A camera at C whose axes are the TV axes
(x right = X, y down = -Y, z forward = -Z) is the pinhole x = fx·(X - C_x)/(C_z - Z) + cx, ...; on the plane Z = 0:
    fx = C_z / pitch_x,  cx = C_x / pitch_x - u0 + (W_tv - 1)/2,
    fy = C_z / pitch_y,  cy = (H_tv - 1)/2 - v0 - C_y / pitch_y          (window pixels)
then rescaled to the render grid (c' = (c + 0.5)·s - 0.5, f' = f·s per axis).

Blender (Cycles `blender_camera_viewplane`, EEVEE `BKE_camera_params_compute_viewplane`), with
sensor_fit = HORIZONTAL and pixel aspect (a_x, a_y), ycor = a_y / a_x: the view plane at unit distance spans
[-0.5·R_w, 0.5·R_w] (x) and [-0.5·ycor·R_h, 0.5·ycor·R_h] (y) in units of sensor_width / (lens·R_w), shifted by
(shift_x·R_w, shift_y·R_w); pixel centres are at +0.5 and Blender rows count from the bottom. Matching the pinhole:
    lens = fx'·sensor_width / R_w,    ycor = fx' / fy'  (a_x, a_y >= 1, the smaller one = 1)
    shift_x = ((R_w - 1)/2 - cx') / R_w,    shift_y = ycor·(cy' - (R_h - 1)/2) / R_w
which is shift = (window centre - C) / (W·pitch_x) on each axis. Camera object: location (C_x, -C_z, C_y)
(Blender axes), rotation_euler (π/2, 0, 0) (camera -Z = -Z_tv, camera +Y = +Y_tv).

`blender_pixel_to_tv_px` re-implements Blender's view plane from the parameters, so the formulas are checked
numerically without Blender (tests/test_blender_cameras.py); the job also checks them inside Blender with
`world_to_camera_view`, and the test render checks them against sphere centroids.

Pure functions: no `bpy` import at module level.
"""
from __future__ import annotations

import math

SENSOR_WIDTH_MM = 36.0
CAMERA_NAME = "VS_WINDOW_CAMERA"


def _window(window):
    return int(window["u0"]), int(window["v0"]), int(window["width"]), int(window["height"])


def window_intrinsics(window, eye_tv, tv_resolution, active_area_m, render_size=None):
    """Pinhole intrinsics {fx, fy, cx, cy, width, height} of the render grid (OpenCV convention, y down) of an
    eye at `eye_tv` (TV frame, metres) looking through the window, camera axes = TV axes (looking towards -Z)."""
    u0, v0, W, H = _window(window)
    Wtv, Htv = int(tv_resolution[0]), int(tv_resolution[1])
    px, py = float(active_area_m[0]) / Wtv, float(active_area_m[1]) / Htv
    Cx, Cy, Cz = (float(c) for c in eye_tv)
    if Cz <= 0:
        raise ValueError(f"The eye must be in front of the panel (Z > 0), got Z = {Cz}")
    Rw, Rh = (int(render_size[0]), int(render_size[1])) if render_size else (W, H)
    sx, sy = Rw / W, Rh / H
    fx, fy = Cz / px, Cz / py
    cx = Cx / px - u0 + (Wtv - 1) / 2.0
    cy = (Htv - 1) / 2.0 - v0 - Cy / py
    return {"fx": fx * sx, "fy": fy * sy, "cx": (cx + 0.5) * sx - 0.5, "cy": (cy + 0.5) * sy - 0.5,
            "width": Rw, "height": Rh}


def blender_camera_params(window, eye_tv, tv_resolution, active_area_m, render_size=None,
                          sensor_width_mm=SENSOR_WIDTH_MM):
    """Blender camera / render settings for the window (see the module docstring for the derivation)."""
    k = window_intrinsics(window, eye_tv, tv_resolution, active_area_m, render_size)
    Rw, Rh = k["width"], k["height"]
    ycor = k["fx"] / k["fy"]
    if ycor >= 1.0:
        aspect_x, aspect_y = 1.0, ycor
    else:
        aspect_x, aspect_y = 1.0 / ycor, 1.0
    Cx, Cy, Cz = (float(c) for c in eye_tv)
    return {
        "resolution": [Rw, Rh],
        "pixel_aspect": [aspect_x, aspect_y],
        "sensor_fit": "HORIZONTAL",
        "sensor_width": float(sensor_width_mm),
        "lens": k["fx"] * float(sensor_width_mm) / Rw,
        "shift_x": ((Rw - 1) / 2.0 - k["cx"]) / Rw,
        "shift_y": ycor * (k["cy"] - (Rh - 1) / 2.0) / Rw,
        "location": [Cx, -Cz, Cy],
        "rotation_euler": [math.pi / 2.0, 0.0, 0.0],
        "intrinsics": k,
    }


def blender_pixel_ray(params, i, j):
    """Direction (TV frame, camera-local = TV axes, z = -1) of the centre of render pixel (i, j) (OpenCV
    convention), computed the way Blender builds its view plane from `params` (independent of the intrinsics)."""
    Rw, Rh = params["resolution"]
    ax, ay = params["pixel_aspect"]
    ycor = ay / ax
    unit = params["sensor_width"] / params["lens"] / Rw       # view-plane size of one x pixel at unit distance
    xmin = -0.5 * Rw + params["shift_x"] * Rw
    ymin = -0.5 * ycor * Rh + params["shift_y"] * Rw
    r = Rh - 1 - j                                             # Blender rows count from the bottom
    x = (xmin + i + 0.5) * unit
    y = (ymin + (r + 0.5) * ycor) * unit
    return (x, y, -1.0)


def blender_pixel_to_tv_px(params, eye_tv, tv_resolution, active_area_m, i, j):
    """TV pixel (u, v) seen through render pixel (i, j) according to Blender's view plane (verification)."""
    dx, dy, dz = blender_pixel_ray(params, i, j)
    Cx, Cy, Cz = (float(c) for c in eye_tv)
    s = Cz / -dz
    X, Y = Cx + s * dx, Cy + s * dy
    Wtv, Htv = int(tv_resolution[0]), int(tv_resolution[1])
    px, py = float(active_area_m[0]) / Wtv, float(active_area_m[1]) / Htv
    return X / px + (Wtv - 1) / 2.0, (Htv - 1) / 2.0 - Y / py


def setup_camera(scene, params, clip_start, clip_end, name=CAMERA_NAME):
    """Create (or reuse) the window camera in `scene` and make it the active camera. Depth of field off."""
    import bpy

    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "CAMERA":
        data = bpy.data.cameras.new(name)
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
    data = obj.data
    obj.animation_data_clear()
    data.animation_data_clear()
    for c in list(obj.constraints):
        obj.constraints.remove(c)
    obj.parent = None
    data.type = "PERSP"
    data.lens_unit = "MILLIMETERS"
    data.sensor_fit = params["sensor_fit"]
    data.sensor_width = params["sensor_width"]
    data.lens = params["lens"]
    data.shift_x = params["shift_x"]
    data.shift_y = params["shift_y"]
    data.clip_start = float(clip_start)
    data.clip_end = float(clip_end)
    data.dof.use_dof = False
    obj.rotation_mode = "XYZ"
    obj.location = params["location"]
    obj.rotation_euler = params["rotation_euler"]
    obj.scale = (1.0, 1.0, 1.0)
    scene.camera = obj

    r = scene.render
    r.resolution_x, r.resolution_y = (int(v) for v in params["resolution"])
    r.resolution_percentage = 100
    r.pixel_aspect_x, r.pixel_aspect_y = (float(v) for v in params["pixel_aspect"])
    r.use_border = False
    r.use_crop_to_border = False
    return obj


def check_camera(scene, obj, params, eye_tv):
    """Largest error (render pixels) between Blender's own projection (`world_to_camera_view`) of TV-plane points
    and the expected render pixels, over a 3 × 3 grid of the window. Used by the job as a self-check."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    bpy_context_update(scene)
    k = params["intrinsics"]
    Rw, Rh = params["resolution"]
    Cx, Cy, Cz = (float(c) for c in eye_tv)
    worst = 0.0
    for fi in (0.1, 0.5, 0.9):
        for fj in (0.1, 0.5, 0.9):
            i, j = fi * (Rw - 1), fj * (Rh - 1)
            # Expected TV-plane point of render pixel (i, j) from the intrinsics.
            X = Cx + (i - k["cx"]) / k["fx"] * Cz
            Y = Cy - (j - k["cy"]) / k["fy"] * Cz
            ndc = world_to_camera_view(scene, obj, Vector((X, 0.0, Y)))
            bi = ndc.x * Rw - 0.5
            bj = (1.0 - ndc.y) * Rh - 0.5
            worst = max(worst, math.hypot(bi - i, bj - j))
    return worst


def bpy_context_update(scene):
    """Make sure matrices are up to date before reading them (view_layer update)."""
    try:
        scene.view_layers[0].update()
    except Exception:   # noqa: BLE001 - best effort, only used by the self-check
        pass
