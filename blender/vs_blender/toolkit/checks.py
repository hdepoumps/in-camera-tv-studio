"""Checks of a backdrop inside Blender: darkness (L*), loop closure (state and renders), material palettes.

Images are read with Blender (colour space forced to Non-Color so the stored values come back unchanged):
PNG / JPEG / TIFF values are encoded sRGB, EXR / HDR values are linear. Uses Blender's bundled numpy.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import bpy
import numpy as np

from . import animation, materials, scene_io

LINEAR_EXTENSIONS = (".exr", ".hdr")


# ---------------------------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------------------------

def read_image(path: str) -> tuple[np.ndarray, bool]:
    """(H, W, 3) float32 array, top row first, and whether the values are linear."""
    im = bpy.data.images.load(os.path.abspath(path), check_existing=False)
    try:
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size
        px = np.empty(w * h * im.channels, dtype=np.float32)
        im.pixels.foreach_get(px)
        arr = px.reshape(h, w, im.channels)[::-1, :, :3].copy()
    finally:
        bpy.data.images.remove(im)
    return arr, path.lower().endswith(LINEAR_EXTENSIONS)


def srgb_decode(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lstar_map(rgb: np.ndarray, linear: bool = False) -> np.ndarray:
    """CIE L* per pixel (D65, sRGB primaries) of an encoded (default) or linear RGB image."""
    lin = np.clip(rgb, 0.0, None) if linear else srgb_decode(rgb)
    y = lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722
    e = 216.0 / 24389.0
    f = np.where(y > e, np.cbrt(np.maximum(y, 0)), (24389.0 / 27.0 * y + 16.0) / 116.0)
    return 116.0 * f - 16.0


def _as_array(image) -> tuple[np.ndarray, bool]:
    if isinstance(image, str):
        return read_image(image)
    return np.asarray(image, dtype=np.float32)[..., :3], False


def dark_fraction(image, min_lstar: Optional[float] = None, *, linear: Optional[bool] = None) -> float:
    """Fraction of pixels below L* `min_lstar` (default scenes.min_lstar). `image`: path or encoded array."""
    arr, lin = _as_array(image)
    lin = lin if linear is None else linear
    thr = scene_io.current().min_lstar if min_lstar is None else float(min_lstar)
    return float((lstar_map(arr, lin) < thr).mean())


def luminance_report(image, *, min_lstar: Optional[float] = None, max_dark_fraction: Optional[float] = None,
                     linear: Optional[bool] = None) -> dict:
    """Darkness check of a rendered image: fraction below L* min_lstar against scenes.max_dark_fraction."""
    arr, lin = _as_array(image)
    lin = lin if linear is None else linear
    frame = scene_io.current()
    thr = frame.min_lstar if min_lstar is None else float(min_lstar)
    max_frac = frame.max_dark_fraction if max_dark_fraction is None else float(max_dark_fraction)
    L = lstar_map(arr, lin)
    frac = float((L < thr).mean())
    return {"dark_fraction": frac, "min_lstar": thr, "max_dark_fraction": max_frac,
            "mean_lstar": float(L.mean()), "p01_lstar": float(np.percentile(L, 1)),
            "lowest_lstar": float(L.min()), "ok": frac <= max_frac}


def image_difference(a, b) -> dict:
    """Max / mean absolute difference of two images (same domain), and the fraction of differing pixels."""
    x, _ = _as_array(a)
    y, _ = _as_array(b)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
    d = np.abs(x - y)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "changed_fraction": float((d.max(axis=-1) > 1.0 / 255.0).mean())}


# ---------------------------------------------------------------------------------------------------------------
# Loop closure
# ---------------------------------------------------------------------------------------------------------------

def _animated_ids():
    ids = []
    for coll in (bpy.data.objects, bpy.data.shape_keys, bpy.data.lights, bpy.data.cameras):
        ids.extend(coll)
    for mat in bpy.data.materials:
        if mat.node_tree is not None:
            ids.append(mat.node_tree)
    for w in bpy.data.worlds:
        if w.node_tree is not None:
            ids.append(w.node_tree)
    ids.extend(bpy.data.node_groups)
    return ids


def state_snapshot(frame_number: int, *, include_meshes: bool = True) -> dict[str, list[float]]:
    """Every animated value at a frame: evaluated object matrices, F-curve targets (shape keys, lights, node
    sockets...), and evaluated vertex positions of meshes with shape keys."""
    scene = bpy.context.scene
    scene.frame_set(int(frame_number))
    dg = bpy.context.evaluated_depsgraph_get()
    snap: dict[str, list[float]] = {}
    for obj in scene.objects:
        ev = obj.evaluated_get(dg)
        snap[f"matrix:{obj.name}"] = [c for row in ev.matrix_world for c in row]
        if obj.type == "LIGHT":
            snap[f"energy:{obj.name}"] = [float(ev.data.energy)]
    for idb in _animated_ids():
        for fc in animation.iter_fcurves(idb):
            try:
                val = idb.path_resolve(fc.data_path)
            except ValueError:
                continue
            v = val[fc.array_index] if hasattr(val, "__len__") else val
            snap[f"fcurve:{idb.name}:{fc.data_path}[{fc.array_index}]"] = [float(v)]
    if include_meshes:
        for obj in scene.objects:
            if obj.type == "MESH" and obj.data.shape_keys is not None:
                ev = obj.evaluated_get(dg)
                me = ev.to_mesh()
                co = np.empty(len(me.vertices) * 3, dtype=np.float64)
                me.vertices.foreach_get("co", co)
                ev.to_mesh_clear()
                snap[f"verts:{obj.name}"] = co.tolist()
    return snap


def state_closure(frame_a: int = 0, frame_b: Optional[int] = None, *, tol: float = 1e-5) -> dict:
    """Compare every animated value at frame_a and frame_b (default loop_frames): a seamless loop gives 0."""
    n = scene_io.current().loop_frames if frame_b is None else frame_b
    if frame_b is None and "vs_loop_frames" in bpy.context.scene:
        n = int(bpy.context.scene["vs_loop_frames"])
    a = state_snapshot(frame_a)
    b = state_snapshot(n)
    worst, worst_key, animated = 0.0, None, 0
    for k, va in a.items():
        vb = b.get(k)
        if vb is None or len(vb) != len(va):
            return {"ok": False, "max_diff": math.inf, "worst": k, "count": len(a), "frame_b": n}
        d = max((abs(x - y) for x, y in zip(va, vb)), default=0.0)
        if k.startswith("fcurve:"):
            animated += 1
        if d > worst:
            worst, worst_key = d, k
    bpy.context.scene.frame_set(frame_a)
    return {"ok": worst <= tol, "max_diff": worst, "worst": worst_key, "count": len(a),
            "animated_channels": animated, "frame_b": n}


def motion_amplitude(frames=None) -> dict:
    """Largest change of any animated value between consecutive frames (sanity check that things move)."""
    n = scene_io.current().loop_frames
    frames = list(range(0, n + 1)) if frames is None else list(frames)
    prev = None
    peak: dict[str, float] = {}
    for f in frames:
        s = state_snapshot(f, include_meshes=False)
        if prev is not None:
            for k, v in s.items():
                pv = prev.get(k)
                if pv is not None:
                    d = max(abs(x - y) for x, y in zip(v, pv)) if v else 0.0
                    peak[k] = max(peak.get(k, 0.0), d)
        prev = s
    bpy.context.scene.frame_set(frames[0] if frames else 0)
    moving = {k: v for k, v in peak.items() if v > 0}
    return {"moving_channels": len(moving), "largest": max(moving.values(), default=0.0)}


def render_loop_closure(folder: str, *, frame_b: Optional[int] = None, width: int = 64, height: int = 96,
                        samples: int = 4, engine: str = "CYCLES") -> dict:
    """Render frame 0 and frame N (default loop_frames) with a static seed and compare them (should be ~0)."""
    n = scene_io.current().loop_frames if frame_b is None else frame_b
    pa = scene_io.render_still(os.path.join(folder, "loop_0000.png"), frame_number=0, width=width, height=height,
                               samples=samples, engine=engine)
    pb = scene_io.render_still(os.path.join(folder, f"loop_{n:04d}.png"), frame_number=n, width=width,
                               height=height, samples=samples, engine=engine)
    res = image_difference(pa, pb)
    res.update({"frame_a": 0, "frame_b": n, "paths": [pa, pb]})
    bpy.context.scene.frame_set(0)
    return res


# ---------------------------------------------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------------------------------------------

def material_palette_report(min_lstar: Optional[float] = None, mats=None) -> dict:
    """Lowest palette L* of every toolkit material (base colours are convex mixes of the palette)."""
    thr = scene_io.current().min_lstar if min_lstar is None else float(min_lstar)
    rows, failures, unchecked = {}, [], []
    for mat in (mats if mats is not None else bpy.data.materials):
        pal = mat.get("vs_palette")
        if pal is None:
            unchecked.append(mat.name)
            continue
        lo = min((materials.lstar(h) for h in pal), default=100.0)
        rows[mat.name] = lo
        if lo < thr - 1e-6:
            failures.append(mat.name)
    worlds = {w.name: min((materials.lstar(h) for h in w.get("vs_palette", [])), default=100.0)
              for w in bpy.data.worlds if w.get("vs_palette")}
    return {"min_lstar": thr, "materials": rows, "worlds": worlds, "failures": failures, "unchecked": unchecked,
            "ok": not failures and all(v >= thr for v in worlds.values())}
