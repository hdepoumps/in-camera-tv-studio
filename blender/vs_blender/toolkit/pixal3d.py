"""Pixal3D props (.glb) in a backdrop (runs inside Blender).

`import_glb` imports a model, bakes its transforms into the mesh data (scale applied: the object scale stays 1),
scales it to a target height in metres with its bottom centre at the root's origin, optionally decimates it,
and fixes its materials for a backdrop (base colour lifted to L* >= min_lstar, matte: metallic capped, roughness
floored, no emission). When the file does not exist yet (the generation has not been run), a light primitive of
the same height stands in, so scenes build and render before their props exist.

Axes: Blender's glTF importer converts glTF Y-up to Blender Z-up, the same rotation as the TV -> Blender mapping
(ARCHITECTURE.md §11): a model facing glTF +Z faces the camera (-y) once imported.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Sequence

import bpy
from mathutils import Matrix, Vector

from . import materials, scene_io


def _lift_socket(nt, sock, floor_lin: float) -> None:
    """Insert c * (1 - f) + f in front of a linked colour socket: black becomes the L* floor, white stays white."""
    src = sock.links[0].from_socket
    node = nt.nodes.new("ShaderNodeVectorMath")
    node.operation = "MULTIPLY_ADD"
    node.name = node.label = "VS_LIFT"
    nt.links.new(src, node.inputs[0])
    node.inputs[1].default_value = (1.0 - floor_lin,) * 3
    node.inputs[2].default_value = (floor_lin,) * 3
    nt.links.new(node.outputs["Vector"], sock)


def _clamp_socket(nt, sock, op: str, value: float) -> None:
    if sock.links:
        src = sock.links[0].from_socket
        node = nt.nodes.new("ShaderNodeMath")
        node.operation = op
        nt.links.new(src, node.inputs[0])
        node.inputs[1].default_value = value
        nt.links.new(node.outputs[0], sock)
    else:
        sock.default_value = (min if op == "MINIMUM" else max)(sock.default_value, value)


def fix_material(mat, *, min_lstar: Optional[float] = None, max_metallic: float = 0.2,
                 min_roughness: float = 0.5) -> None:
    """Backdrop fix-ups of an imported material (idempotent)."""
    if mat is None or mat.get("vs_fixed") or mat.node_tree is None:
        return
    min_l = scene_io.current().min_lstar if min_lstar is None else float(min_lstar)
    floor_lin = materials.y_from_lstar(min_l + 1e-3)
    nt = mat.node_tree
    palette = []
    for bsdf in [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]:
        base = bsdf.inputs["Base Color"]
        if base.links:
            _lift_socket(nt, base, floor_lin)
            palette.append(materials.to_srgb((floor_lin,) * 3))
        else:
            rgb = materials.to_srgb(base.default_value[:3])
            lifted = materials.lift_to_lstar(rgb, min_l)
            base.default_value = (*materials.to_linear(lifted), 1.0)
            palette.append(lifted)
        _clamp_socket(nt, bsdf.inputs["Metallic"], "MINIMUM", max_metallic)
        _clamp_socket(nt, bsdf.inputs["Roughness"], "MAXIMUM", min_roughness)
        es = bsdf.inputs.get("Emission Strength")
        if es is not None and not es.links:
            es.default_value = 0.0
    mat["vs_fixed"] = True
    mat["vs_palette"] = [materials.srgb_to_hex(c) for c in palette]
    mat["vs_min_lstar"] = min_l


def _fallback(name: str, height: float, kind: str, size, color: str, coll):
    mat = materials.flat(color, name=f"{name}_fallback")
    mb = scene_io.MeshBuilder()
    w, d = size if size is not None else (0.5 * height, 0.5 * height)
    if kind == "cylinder":
        mb.cylinder(max(w, d) / 2.0, height, (0, 0, 0), segments=20)
    else:
        mb.box((w, d, height), (0, 0, 0), anchor="bottom")
    obj = mb.to_object(f"{name}_fallback", [mat], coll=coll)
    obj["vs_fallback"] = True
    return obj


def footprint_yaw(points_xy) -> float:
    """Yaw (radians) that turns the minimum-area rectangle around the 2D points so that its longest side lies
    along +X. Pixal3D keeps the pose of the source photo (usually a three-quarter view), so a model comes out
    turned about the vertical axis; rotating it by this angle squares it up. Front/back (180 degrees) stays
    ambiguous: the caller's `rotation` decides which side faces the camera."""
    import numpy as np

    pts = np.unique(np.round(np.asarray(points_xy, dtype=np.float64), 6), axis=0)
    if len(pts) < 3:
        return 0.0
    # convex hull (monotone chain)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out

    hull = np.array(half(pts)[:-1] + half(pts[::-1])[:-1])
    best = (math.inf, 0.0, 0.0, 0.0)
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        if not np.any(e):
            continue
        a = math.atan2(e[1], e[0])
        c, s = math.cos(-a), math.sin(-a)
        x = hull[:, 0] * c - hull[:, 1] * s
        y = hull[:, 0] * s + hull[:, 1] * c
        w, d = x.max() - x.min(), y.max() - y.min()
        if w * d < best[0]:
            best = (w * d, a, w, d)
    _, a, w, d = best
    yaw = -a if w >= d else -a + math.pi / 2
    # the smallest turn that does it, in (-pi/2, pi/2]: the model keeps its original facing (a winning hull edge on
    # the far side would otherwise turn it round)
    while yaw > math.pi / 2:
        yaw -= math.pi
    while yaw <= -math.pi / 2:
        yaw += math.pi
    return yaw


def import_glb(path: str, target_height_m: float, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0),
               decimate_ratio: Optional[float] = None, *, name: Optional[str] = None, coll=None,
               min_lstar: Optional[float] = None, max_metallic: float = 0.2, min_roughness: float = 0.5,
               fallback: str = "box", fallback_size: Optional[Sequence[float]] = None,
               fallback_color: str = "#d9ccb4", straighten: bool = True):
    """Import a Pixal3D .glb as a prop of `target_height_m`, bottom centre at `location` (Blender axes, metres),
    rotated by the Euler XYZ `rotation` (radians). Returns the root Empty (children: the meshes).

    `straighten`: first turn the model about the vertical axis so that its footprint is square to the axes,
    longest side along X, by the smallest such turn (`footprint_yaw`; the applied yaw is stored in
    `vs_straighten_yaw`). `vs_source` keeps the file name only.
    `decimate_ratio` in (0, 1) collapses the meshes (applied). Missing file -> a `fallback` primitive
    ("box" / "cylinder", or "none" to raise FileNotFoundError); the root then has `vs_fallback = True`.
    """
    name = name or os.path.splitext(os.path.basename(path))[0] or "prop"
    coll = coll or scene_io.collection("Props")
    root = scene_io.empty(name, location, rotation, coll=coll)
    root["vs_source"] = os.path.basename(path)   # never a machine path in a saved (public) .blend
    root["vs_height_m"] = float(target_height_m)
    if not path or not os.path.isfile(path):
        if fallback == "none":
            raise FileNotFoundError(path)
        part = _fallback(name, target_height_m, fallback, fallback_size, fallback_color, coll)
        scene_io.parent_to(part, root)
        root["vs_fallback"] = True
        return root
    root["vs_fallback"] = False
    before = set(bpy.data.objects)
    kwargs = {"filepath": os.path.abspath(path)}
    props = bpy.ops.import_scene.gltf.get_rna_type().properties
    if "import_scene_as_collection" in props:
        kwargs["import_scene_as_collection"] = False
    bpy.ops.import_scene.gltf(**kwargs)
    new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"no mesh in {path}")
    # bake world transforms into the mesh data (single-user meshes), drop helper empties
    for o in meshes:
        mw = o.matrix_world.copy()
        if o.data.users > 1:
            o.data = o.data.copy()
        o.data.transform(mw)
        o.parent = None
        o.matrix_world = Matrix.Identity(4)
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    yaw = 0.0
    if straighten:
        yaw = footprint_yaw([(v.co.x, v.co.y) for o in meshes for v in o.data.vertices])
        turn = Matrix.Rotation(yaw, 4, "Z")
        for o in meshes:
            o.data.transform(turn)
    root["vs_straighten_yaw"] = yaw
    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    for o in meshes:
        for v in o.data.vertices:
            lo = Vector(map(min, lo, v.co))
            hi = Vector(map(max, hi, v.co))
    height = hi.z - lo.z
    if height <= 0:
        raise RuntimeError(f"flat model {path}")
    s = float(target_height_m) / height
    bottom_centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    m = Matrix.Diagonal(Vector((s, s, s, 1.0))) @ Matrix.Translation(-bottom_centre)
    for o in meshes:
        o.data.transform(m)
        o.data.update()
        for c in list(o.users_collection):
            c.objects.unlink(o)
        scene_io.link(o, coll)
        scene_io.parent_to(o, root)
        if decimate_ratio is not None and 0.0 < decimate_ratio < 1.0:
            mod = o.modifiers.new("Decimate", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = float(decimate_ratio)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            reduced = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
            old = o.data
            o.modifiers.remove(mod)
            o.data = reduced
            if old.users == 0:
                bpy.data.meshes.remove(old)
        for slot in o.material_slots:
            fix_material(slot.material, min_lstar=min_lstar, max_metallic=max_metallic, min_roughness=min_roughness)
    root["vs_scale_applied"] = s
    bpy.context.view_layer.update()
    return root


def world_height(root) -> float:
    """Height (z extent, metres) of a prop's meshes in world space."""
    bpy.context.view_layer.update()
    zs = []
    for o in root.children_recursive:
        if o.type == "MESH":
            mw = o.matrix_world
            zs.extend((mw @ v.co).z for v in o.data.vertices)
    return (max(zs) - min(zs)) if zs else 0.0
