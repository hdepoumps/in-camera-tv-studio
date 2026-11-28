"""Procedural PBR materials with light, controllable base colours (runs inside Blender).

Every function takes its base colour(s) as encoded sRGB hex strings, a deterministic `seed`, and returns a
`bpy.types.Material`. Texture coordinates are Object coordinates in metres (`scale` multiplies the feature
frequency), so materials keep a believable scale on any builder mesh.

Darkness bound by construction: every base colour the shader can produce is a convex combination (mix factors
clamped to [0, 1], in linear light) of the material's palette colours, and every palette colour is lifted to at
least `min_lstar` (default: `scenes.min_lstar` of the configuration). The palette is stored on the material as
the custom property `vs_palette` (hex list) so checks can verify it (`checks.material_palette_report`).
Ambient occlusion / dirt mix towards a (lifted) dirt colour of the palette: mild and still bounded.
"""
from __future__ import annotations

import math
import random
from typing import Optional, Sequence

import bpy

from . import scene_io

# ---------------------------------------------------------------------------------------------------------------
# Colour helpers (pure Python)
# ---------------------------------------------------------------------------------------------------------------


def hex_to_srgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"bad hex colour {hex_color!r}")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def srgb_to_hex(rgb: Sequence[float]) -> str:
    return "#" + "".join(f"{max(0, min(255, int(round(c * 255)))):02x}" for c in rgb)


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    c = max(0.0, c)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def to_linear(rgb: Sequence[float]) -> tuple[float, float, float]:
    return tuple(srgb_to_linear(float(c)) for c in rgb[:3])


def to_srgb(lin: Sequence[float]) -> tuple[float, float, float]:
    return tuple(linear_to_srgb(float(c)) for c in lin[:3])


def luminance_lin(lin: Sequence[float]) -> float:
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def lstar_from_y(y: float) -> float:
    e = 216.0 / 24389.0
    f = y ** (1.0 / 3.0) if y > e else (24389.0 / 27.0 * y + 16.0) / 116.0
    return 116.0 * f - 16.0


def y_from_lstar(lstar: float) -> float:
    f = (lstar + 16.0) / 116.0
    return f ** 3 if f ** 3 > 216.0 / 24389.0 else (116.0 * f - 16.0) * 27.0 / 24389.0


def lstar(color) -> float:
    """CIE L* of an encoded sRGB colour (hex or 0..1 triple)."""
    rgb = hex_to_srgb(color) if isinstance(color, str) else color
    return lstar_from_y(luminance_lin(to_linear(rgb)))


def lift_to_lstar(color, min_lstar: float) -> tuple[float, float, float]:
    """Smallest change that brings an sRGB colour to L* >= min_lstar: scale the light, then blend towards white."""
    rgb = hex_to_srgb(color) if isinstance(color, str) else tuple(color[:3])
    lin = to_linear(rgb)
    target = y_from_lstar(min_lstar + 0.5)    # margin: palettes are stored as 8-bit hex
    y = luminance_lin(lin)
    if y >= target:
        return tuple(rgb)
    if y <= 1e-6:
        lin = (target, target, target)
    else:
        k = target / y
        lin = tuple(min(1.0, c * k) for c in lin)
    if luminance_lin(lin) < target:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            test = tuple(c + (1 - c) * mid for c in lin)
            if luminance_lin(test) < target:
                lo = mid
            else:
                hi = mid
        lin = tuple(c + (1 - c) * hi for c in lin)
    return to_srgb(lin)


def shade(color, delta_lstar: float, min_lstar: float) -> tuple[float, float, float]:
    """Colour with L* changed by `delta_lstar` (negative = darker, by scaling the light), never below min_lstar."""
    rgb = hex_to_srgb(color) if isinstance(color, str) else tuple(color[:3])
    lin = to_linear(rgb)
    y = luminance_lin(lin)
    if y > 1e-6:
        target = y_from_lstar(max(0.0, min(100.0, lstar_from_y(y) + delta_lstar)))
        k = target / y
        lin = tuple(min(1.0, c * k) for c in lin)
    return lift_to_lstar(to_srgb(lin), min_lstar)


def mix_srgb(a, b, t: float) -> tuple[float, float, float]:
    """Mix in linear light (what the shader does)."""
    la = to_linear(hex_to_srgb(a) if isinstance(a, str) else a)
    lb = to_linear(hex_to_srgb(b) if isinstance(b, str) else b)
    return to_srgb(tuple(x + (y - x) * t for x, y in zip(la, lb)))


def _min_lstar(min_lstar: Optional[float]) -> float:
    return scene_io.current().min_lstar if min_lstar is None else float(min_lstar)


# ---------------------------------------------------------------------------------------------------------------
# Node building
# ---------------------------------------------------------------------------------------------------------------


def _sock(sockets, identifier: str):
    """Socket by identifier (several sockets of a node may share a display name)."""
    for sk in sockets:
        if sk.identifier == identifier:
            return sk
    raise KeyError(identifier)


class Nodes:
    """Small helper around a shader node tree (sockets or constants accepted everywhere)."""

    def __init__(self, node_tree) -> None:
        self.nt = node_tree
        self.x = 0

    def new(self, kind: str, **props):
        node = self.nt.nodes.new(kind)
        node.location = (self.x, 0)
        self.x += 200
        for k, v in props.items():
            setattr(node, k, v)
        return node

    def set(self, sock, value) -> None:
        if value is None:
            return
        if hasattr(value, "is_linked") or hasattr(value, "links") and hasattr(value, "node"):
            self.nt.links.new(value, sock)
            return
        if isinstance(value, (tuple, list)):
            n = len(sock.default_value)
            value = tuple(value) + (1.0,) * (n - len(value)) if len(value) < n else tuple(value[:n])
        sock.default_value = value

    def link(self, a, b) -> None:
        self.nt.links.new(a, b)

    def math(self, op: str, a, b=None, *, clamp: bool = False):
        n = self.new("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs[1], b)
        return n.outputs[0]

    def vmath(self, op: str, a, b=None):
        n = self.new("ShaderNodeVectorMath", operation=op)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs[1], b)
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "DISTANCE", "LENGTH") else n.outputs["Vector"]

    def mix(self, fac, a, b, blend: str = "MIX", clamp: bool = True):
        n = self.new("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_factor=clamp)
        self.set(_sock(n.inputs, "Factor_Float"), fac)
        self.set(_sock(n.inputs, "A_Color"), a)
        self.set(_sock(n.inputs, "B_Color"), b)
        return _sock(n.outputs, "Result_Color")

    def map_range(self, value, from_min: float, from_max: float, to_min: float = 0.0, to_max: float = 1.0,
                  smooth: bool = False, clamp: bool = True):
        n = self.new("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR", clamp=clamp)
        self.set(n.inputs["Value"], value)
        n.inputs["From Min"].default_value = from_min
        n.inputs["From Max"].default_value = from_max
        n.inputs["To Min"].default_value = to_min
        n.inputs["To Max"].default_value = to_max
        return n.outputs["Result"]

    def coords(self, mode: str = "object", scale: float = 1.0, seed: int = 0):
        """Texture vector: Object coordinates (metres) offset by the seed and scaled.

        mode "wall": (x + y, z, 0) so 2-D patterns (bricks, tiles) run horizontally on walls facing x or y.
        mode "uv": the UV map (in metres for builder meshes, 0..1 for cards).
        """
        tc = self.new("ShaderNodeTexCoord")
        vec = tc.outputs["UV" if mode == "uv" else "Object"]
        if mode == "wall":
            sep = self.new("ShaderNodeSeparateXYZ")
            self.link(vec, sep.inputs[0])
            comb = self.new("ShaderNodeCombineXYZ")
            self.link(self.math("ADD", sep.outputs["X"], sep.outputs["Y"]), comb.inputs["X"])
            self.link(sep.outputs["Z"], comb.inputs["Y"])
            vec = comb.outputs[0]
        rnd = random.Random(int(seed) * 7919 + 17)
        mp = self.new("ShaderNodeMapping", vector_type="POINT")
        self.link(vec, mp.inputs["Vector"])
        if mode != "uv":
            mp.inputs["Location"].default_value = (rnd.uniform(-50, 50), rnd.uniform(-50, 50), rnd.uniform(-50, 50))
        mp.inputs["Scale"].default_value = (scale, scale, scale)
        return mp.outputs["Vector"]

    def noise(self, vec, scale: float, detail: float = 2.0, roughness: float = 0.5, *, w: Optional[float] = None,
              distortion: float = 0.0):
        n = self.new("ShaderNodeTexNoise", noise_dimensions="4D" if w is not None else "3D")
        self.set(n.inputs["Vector"], vec)
        if w is not None:
            n.inputs["W"].default_value = w
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = roughness
        n.inputs["Distortion"].default_value = distortion
        return n.outputs["Fac"]

    def voronoi(self, vec, scale: float, *, feature: str = "F1", randomness: float = 1.0, output: str = "Distance"):
        n = self.new("ShaderNodeTexVoronoi", feature=feature)
        self.set(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = scale
        n.inputs["Randomness"].default_value = randomness
        return n.outputs[output]

    def wave(self, vec, scale: float, *, bands: str = "X", distortion: float = 0.0, detail: float = 2.0,
             profile: str = "SIN"):
        n = self.new("ShaderNodeTexWave", wave_type="BANDS", bands_direction=bands, wave_profile=profile)
        self.set(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = scale
        n.inputs["Distortion"].default_value = distortion
        n.inputs["Detail"].default_value = detail
        return n.outputs["Fac"]

    def bump(self, height, strength: float = 0.2, distance: float = 0.01, normal=None):
        n = self.new("ShaderNodeBump")
        self.set(n.inputs["Height"], height)
        n.inputs["Strength"].default_value = strength
        n.inputs["Distance"].default_value = distance
        if normal is not None:
            self.link(normal, n.inputs["Normal"])
        return n.outputs["Normal"]


def _rgba(rgb) -> tuple[float, float, float, float]:
    lin = to_linear(rgb)
    return (lin[0], lin[1], lin[2], 1.0)


def _new_material(name: str, kind: str):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (1300, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat["vs_kind"] = kind
    return mat, Nodes(nt), bsdf, out


def _finish(mat, palette: Sequence, min_lstar: float, base_rgb):
    mat["vs_palette"] = [srgb_to_hex(c) for c in palette]
    mat["vs_min_lstar"] = float(min_lstar)
    mat.diffuse_color = (*_rgba(base_rgb)[:3], 1.0)       # viewport / solid mode colour
    return mat


def _dirt(n: Nodes, color_sock, dirt: float, dirt_rgb, seed: int, scale: float):
    """Mild ambient-occlusion + noise grime: mixes towards the (lifted) dirt colour, factor <= dirt."""
    if dirt <= 0:
        return color_sock
    ao = n.new("ShaderNodeAmbientOcclusion", samples=8)
    ao.inputs["Distance"].default_value = 0.25
    occl = n.math("SUBTRACT", 1.0, ao.outputs["AO"], clamp=True)
    grime = n.map_range(n.noise(n.coords("object", scale, seed + 101), 3.0, 4.0, 0.6), 0.45, 0.75)
    fac = n.math("MULTIPLY", n.math("ADD", n.math("MULTIPLY", occl, 0.7), n.math("MULTIPLY", grime, 0.3)),
                 dirt, clamp=True)
    return n.mix(fac, color_sock, _rgba(dirt_rgb))


def _two_tone(n: Nodes, fac, light_rgb, dark_rgb):
    return n.mix(fac, _rgba(light_rgb), _rgba(dark_rgb))


def _palette(color, min_l: float, variation: float, dirt: float, *, dirt_shift: float = -18.0):
    base = lift_to_lstar(color, min_l)
    var = shade(base, -12.0 * variation, min_l)
    grime = shade(mix_srgb(base, (0.55, 0.47, 0.38), 0.35), dirt_shift, min_l)
    return base, var, grime


# ---------------------------------------------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------------------------------------------


def plaster(color: str = "#f2e9d8", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
            variation: float = 0.5, dirt: float = 0.12, roughness: float = 0.92, bump: float = 0.15,
            min_lstar: Optional[float] = None):
    """Lime-washed plaster: broad cloudy tone variation, fine trowel bump, very matte."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    mat, n, bsdf, _ = _new_material(name or "plaster", "plaster")
    vec = n.coords("object", scale, seed)
    cloud = n.map_range(n.noise(vec, 0.8, 6.0, 0.55), 0.35, 0.7)
    col = _dirt(n, _two_tone(n, cloud, base, var), dirt, grime, seed, scale)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    n.link(n.bump(n.noise(vec, 18.0, 8.0, 0.7), bump, 0.004), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, grime), min_l, base)


def stone(color: str = "#d8d0bf", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
          variation: float = 0.6, dirt: float = 0.15, roughness: float = 0.85, bump: float = 0.35,
          min_lstar: Optional[float] = None):
    """Dressed limestone: speckles and veins, pitted surface."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    mat, n, bsdf, _ = _new_material(name or "stone", "stone")
    vec = n.coords("object", scale, seed)
    cells = n.voronoi(vec, 2.5, output="Distance")
    speck = n.noise(vec, 6.0, 8.0, 0.65)
    fac = n.math("MULTIPLY", n.map_range(speck, 0.4, 0.7), n.map_range(cells, 0.0, 0.8, 0.5, 1.0), clamp=True)
    col = _dirt(n, _two_tone(n, fac, base, var), dirt, grime, seed, scale)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    n.link(n.bump(n.noise(vec, 25.0, 6.0, 0.7), bump, 0.006), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, grime), min_l, base)


def sandstone(color: str = "#e6c99c", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
              variation: float = 0.6, dirt: float = 0.12, roughness: float = 0.9, bump: float = 0.3,
              min_lstar: Optional[float] = None):
    """Warm sandstone with soft horizontal strata."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    mat, n, bsdf, _ = _new_material(name or "sandstone", "sandstone")
    vec = n.coords("object", scale, seed)
    strata = n.wave(vec, 2.2, bands="Z", distortion=3.0, detail=3.0)
    grain = n.noise(vec, 4.0, 5.0, 0.6)
    fac = n.map_range(n.math("ADD", n.math("MULTIPLY", strata, 0.5), n.math("MULTIPLY", grain, 0.5)), 0.35, 0.75)
    col = _dirt(n, _two_tone(n, fac, base, var), dirt, grime, seed, scale)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    n.link(n.bump(n.noise(vec, 40.0, 4.0, 0.7), bump, 0.004), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, grime), min_l, base)


def brick(color: str = "#c9785a", *, mortar: str = "#e4dac8", name: Optional[str] = None, seed: int = 0,
          brick_size=(0.22, 0.065), mortar_m: float = 0.01, variation: float = 0.7, dirt: float = 0.12,
          roughness: float = 0.88, bump: float = 0.5, min_lstar: Optional[float] = None):
    """Running-bond brick (Toulouse-style light red / pink brick), light mortar joints."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    mortar_rgb = lift_to_lstar(mortar, min_l)
    mat, n, bsdf, _ = _new_material(name or "brick", "brick")
    vec = n.coords("wall", 1.0, seed)
    bt = n.new("ShaderNodeTexBrick", offset=0.5, squash=1.0)
    n.link(vec, bt.inputs["Vector"])
    tone = n.map_range(n.voronoi(n.coords("wall", 1.0, seed + 3), 9.0, output="Distance"), 0.0, 1.0)
    bt.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    bt.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    bt.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)
    bt.inputs["Scale"].default_value = 1.0
    bt.inputs["Brick Width"].default_value = brick_size[0]
    bt.inputs["Row Height"].default_value = brick_size[1]
    bt.inputs["Mortar Size"].default_value = mortar_m
    bt.inputs["Mortar Smooth"].default_value = 0.2
    face = _two_tone(n, n.math("MULTIPLY", tone, 0.8, clamp=True), base, var)
    col = n.mix(bt.outputs["Fac"], face, _rgba(mortar_rgb))
    col = _dirt(n, col, dirt, grime, seed, 1.0)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    height = n.math("SUBTRACT", 1.0, bt.outputs["Fac"])
    n.link(n.bump(height, bump, 0.008), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, mortar_rgb, grime), min_l, base)


def roof_tiles(color: str = "#cf7a52", *, name: Optional[str] = None, seed: int = 0, tile_size=(0.21, 0.14),
               variation: float = 0.8, dirt: float = 0.18, roughness: float = 0.8, bump: float = 0.6,
               min_lstar: Optional[float] = None):
    """Terracotta canal (Roman) tiles: per-tile colour variation, rounded channels running down the slope."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    light = shade(base, +5.0, min_l)
    mat, n, bsdf, _ = _new_material(name or "roof_tiles", "roof_tiles")
    vec = n.coords("wall", 1.0, seed)
    bt = n.new("ShaderNodeTexBrick", offset=0.5)
    n.link(vec, bt.inputs["Vector"])
    bt.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    bt.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    bt.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)
    bt.inputs["Scale"].default_value = 1.0
    bt.inputs["Brick Width"].default_value = tile_size[0]
    bt.inputs["Row Height"].default_value = tile_size[1]
    bt.inputs["Mortar Size"].default_value = 0.004
    per_tile = bt.outputs["Color"]
    sep = n.new("ShaderNodeSeparateColor")
    n.link(per_tile, sep.inputs[0])
    col = _two_tone(n, sep.outputs[0], base, var)
    col = n.mix(n.math("MULTIPLY", n.noise(vec, 3.0, 3.0), 0.5), col, _rgba(light))
    col = _dirt(n, col, dirt, grime, seed, 1.0)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    channels = n.wave(vec, 1.0 / tile_size[0] * 0.5, bands="X", profile="SIN")
    n.link(n.bump(n.math("ADD", channels, n.math("MULTIPLY", bt.outputs["Fac"], 0.3)), bump, 0.02),
           bsdf.inputs["Normal"])
    return _finish(mat, (base, var, light, grime), min_l, base)


def painted_wood(color: str = "#c0504a", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
                 variation: float = 0.4, dirt: float = 0.1, roughness: float = 0.6, bump: float = 0.15,
                 grain_axis: str = "Z", min_lstar: Optional[float] = None):
    """Painted timber (shutters, colombages, barriers): grain showing through the paint, soft sheen."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    mat, n, bsdf, _ = _new_material(name or "painted_wood", "painted_wood")
    vec = n.coords("object", scale, seed)
    grain = _streaks(n, vec, grain_axis if grain_axis in ("X", "Y", "Z") else "Z", 4.0)
    col = _two_tone(n, n.map_range(grain, 0.35, 0.75, 0.0, 0.6), base, var)
    col = _dirt(n, col, dirt, grime, seed, scale)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    n.link(n.bump(grain, bump, 0.002), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, grime), min_l, base)


def _streaks(n: "Nodes", vec, axis: str, scale: float = 3.0):
    """Wood grain: noise stretched along `axis` (long fibres)."""
    st = {"X": (0.2, 6.0, 6.0), "Y": (6.0, 0.2, 6.0), "Z": (6.0, 6.0, 0.2)}.get(axis, (0.2, 6.0, 6.0))
    mp = n.new("ShaderNodeMapping", vector_type="POINT")
    n.link(vec, mp.inputs["Vector"])
    mp.inputs["Scale"].default_value = st
    return n.noise(mp.outputs["Vector"], scale, 6.0, 0.6, distortion=0.6)


def oiled_wood(color: str = "#b98457", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
               variation: float = 0.7, dirt: float = 0.06, roughness: float = 0.5, bump: float = 0.1,
               grain_axis: str = "X", planks: Optional[Sequence[float]] = None, min_lstar: Optional[float] = None):
    """Oiled oak / chestnut: long grain streaks along `grain_axis`, satin finish (benches, desks, beams).

    `planks=(width, length)` adds floor boards (in the x / y plane, boards along x) with per-board tone and fine
    joints."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    mat, n, bsdf, _ = _new_material(name or "oiled_wood", "oiled_wood")
    vec = n.coords("object", scale, seed)
    grain = _streaks(n, vec, grain_axis if grain_axis in ("X", "Y", "Z") else "X")
    fine = n.noise(vec, 60.0, 2.0)
    fac = n.map_range(n.math("ADD", n.math("MULTIPLY", grain, 0.75), n.math("MULTIPLY", fine, 0.25)), 0.3, 0.72)
    height = grain
    if planks:
        bt = n.new("ShaderNodeTexBrick", offset=0.37, offset_frequency=1)
        n.link(n.coords("object", 1.0, seed + 11), bt.inputs["Vector"])
        bt.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
        bt.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
        bt.inputs["Mortar"].default_value = (1.0, 1.0, 1.0, 1.0)
        bt.inputs["Scale"].default_value = 1.0
        bt.inputs["Brick Width"].default_value = float(planks[1])
        bt.inputs["Row Height"].default_value = float(planks[0])
        bt.inputs["Mortar Size"].default_value = 0.0025
        sep = n.new("ShaderNodeSeparateColor")
        n.link(bt.outputs["Color"], sep.inputs[0])
        fac = n.math("ADD", n.math("MULTIPLY", fac, 0.6), n.math("MULTIPLY", sep.outputs[0], 0.4), clamp=True)
        fac = n.math("MAXIMUM", fac, bt.outputs["Fac"])
        height = n.math("SUBTRACT", grain, n.math("MULTIPLY", bt.outputs["Fac"], 2.0))
    col = _dirt(n, _two_tone(n, fac, base, var), dirt, grime, seed, scale)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    n.link(n.bump(height, bump, 0.002), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, grime), min_l, base)


def fabric(color: str = "#cf5a64", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
           velvet: bool = False, variation: float = 0.35, dirt: float = 0.0, roughness: float = 0.95,
           bump: float = 0.08, glow: float = 0.0, min_lstar: Optional[float] = None):
    """Woven fabric (flags, bunting, banners, curtains) or velvet (lightened: sheen instead of dark folds).

    `glow` > 0 adds a faint emission of the base colour (curtains lit from a room behind: windows never read as
    dark holes)."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l + (8.0 if velvet else 0.0), variation, dirt)
    sheen = shade(base, +15.0, min_l)
    mat, n, bsdf, _ = _new_material(name or ("velvet" if velvet else "fabric"), "velvet" if velvet else "fabric")
    vec = n.coords("object", scale, seed)
    mottle = n.map_range(n.noise(vec, 4.0, 3.0), 0.4, 0.7)
    col = _dirt(n, _two_tone(n, mottle, base, var), dirt, grime, seed, scale)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Sheen Weight"].default_value = 0.8 if velvet else 0.25
    bsdf.inputs["Sheen Tint"].default_value = _rgba(sheen)
    bsdf.inputs["Sheen Roughness"].default_value = 0.4
    if glow > 0:
        n.link(col, bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = glow
    weave = n.math("MULTIPLY", n.wave(vec, 400.0, bands="X"), n.wave(vec, 400.0, bands="Z"))
    n.link(n.bump(weave, bump, 0.0005), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, sheen, grime), min_l, base)


def painted_metal(color: str = "#7f9a78", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
                  variation: float = 0.3, dirt: float = 0.1, roughness: float = 0.45, bump: float = 0.05,
                  min_lstar: Optional[float] = None):
    """Painted iron (railings, lanterns, music stands): satin paint, faint orange-peel."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    mat, n, bsdf, _ = _new_material(name or "painted_metal", "painted_metal")
    vec = n.coords("object", scale, seed)
    col = _dirt(n, _two_tone(n, n.map_range(n.noise(vec, 5.0, 2.0), 0.4, 0.7), base, var), dirt, grime, seed,
                scale)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    n.link(n.bump(n.noise(vec, 120.0, 2.0), bump, 0.0005), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, grime), min_l, base)


def cobblestones(color: str = "#d3c9b6", *, joint: str = "#bdb3a0", name: Optional[str] = None, seed: int = 0,
                 stone_m: float = 0.14, variation: float = 0.8, dirt: float = 0.1, roughness: float = 0.8,
                 bump: float = 0.8, min_lstar: Optional[float] = None):
    """Rounded paving stones (pavés) with sandy joints, per-stone colour variation."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, dirt)
    joint_rgb = lift_to_lstar(joint, min_l)
    mat, n, bsdf, _ = _new_material(name or "cobblestones", "cobblestones")
    vec = n.coords("object", 1.0, seed)
    edge = n.voronoi(vec, 1.0 / stone_m, feature="DISTANCE_TO_EDGE", randomness=0.8, output="Distance")
    cell = n.voronoi(vec, 1.0 / stone_m, feature="F1", randomness=0.8, output="Color")
    sep = n.new("ShaderNodeSeparateColor")
    n.link(cell, sep.inputs[0])
    face = _two_tone(n, sep.outputs[0], base, var)
    is_joint = n.map_range(edge, 0.03, 0.08, 1.0, 0.0)
    col = n.mix(is_joint, face, _rgba(joint_rgb))
    col = _dirt(n, col, dirt, grime, seed, 1.0)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    dome = n.map_range(edge, 0.0, 0.25, 0.0, 1.0, smooth=True)
    n.link(n.bump(dome, bump, 0.02), bsdf.inputs["Normal"])
    return _finish(mat, (base, var, joint_rgb, grime), min_l, base)


def sand(color: str = "#efdfbc", *, name: Optional[str] = None, seed: int = 0, scale: float = 1.0,
         variation: float = 0.5, roughness: float = 1.0, bump: float = 0.25, raked: bool = True,
         min_lstar: Optional[float] = None):
    """Arena sand: fine grain, broad tonal patches, optional raking marks."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, 0.0)
    mat, n, bsdf, _ = _new_material(name or "sand", "sand")
    vec = n.coords("object", scale, seed)
    patches = n.map_range(n.noise(vec, 0.6, 4.0, 0.6), 0.35, 0.75)
    n.link(_two_tone(n, patches, base, var), bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    height = n.noise(vec, 300.0, 2.0)
    if raked:
        height = n.math("ADD", height, n.math("MULTIPLY", n.wave(vec, 8.0, bands="X", distortion=2.0), 0.5))
    n.link(n.bump(height, bump, 0.003), bsdf.inputs["Normal"])
    return _finish(mat, (base, var), min_l, base)


def foliage(color: str = "#8db36a", *, name: Optional[str] = None, seed: int = 0, variation: float = 0.6,
            roughness: float = 0.65, leaf_card: bool = True, translucency: float = 0.3,
            min_lstar: Optional[float] = None):
    """Leaves. With `leaf_card`, alpha cut-out clusters of leaves drawn from the UVs (0..1 per card)."""
    min_l = _min_lstar(min_lstar)
    base, var, grime = _palette(color, min_l, variation, 0.0)
    back = shade(base, +12.0, min_l)
    mat, n, bsdf, out = _new_material(name or "foliage", "foliage")
    vec = n.coords("object", 1.0, seed)
    fac = n.map_range(n.noise(vec, 2.0, 3.0), 0.35, 0.7)
    col = _two_tone(n, fac, base, var)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if leaf_card:
        uv = n.coords("uv", 1.0, seed)
        leaves = n.voronoi(n.vmath("ADD", uv, (seed * 0.37 % 1.0, seed * 0.61 % 1.0, 0.0)), 5.0,
                           output="Distance")
        leaf = n.math("LESS_THAN", leaves, 0.42)
        centred = n.vmath("SUBTRACT", uv, (0.5, 0.5, 0.0))
        radial = n.math("LESS_THAN", n.vmath("LENGTH", centred), 0.5)
        n.link(n.math("MULTIPLY", leaf, radial), bsdf.inputs["Alpha"])
        mat.surface_render_method = "DITHERED"
    if translucency > 0:
        tr = n.new("ShaderNodeBsdfTranslucent")
        tr.inputs["Color"].default_value = _rgba(back)
        mix = n.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = translucency
        n.link(bsdf.outputs["BSDF"], mix.inputs[1])
        n.link(tr.outputs["BSDF"], mix.inputs[2])
        if leaf_card:
            # keep the cut-out for the translucent part too
            trans = n.new("ShaderNodeBsdfTransparent")
            mix2 = n.new("ShaderNodeMixShader")
            n.link(bsdf.inputs["Alpha"].links[0].from_socket, mix2.inputs["Fac"])
            n.link(trans.outputs["BSDF"], mix2.inputs[1])
            n.link(mix.outputs["Shader"], mix2.inputs[2])
            n.link(mix2.outputs["Shader"], out.inputs["Surface"])
        else:
            n.link(mix.outputs["Shader"], out.inputs["Surface"])
    return _finish(mat, (base, var, back), min_l, base)


def glass(tint: str = "#eef3f2", *, name: Optional[str] = None, roughness: float = 0.04, thin: bool = True,
          min_lstar: Optional[float] = None):
    """Subtle clear glass (windows, skylights): thin-walled, faint tint, no dark reflections of its own."""
    min_l = _min_lstar(min_lstar)
    rgb = lift_to_lstar(tint, max(min_l, 80.0))
    mat, n, bsdf, _ = _new_material(name or "glass", "glass")
    bsdf.inputs["Base Color"].default_value = _rgba(rgb)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["IOR"].default_value = 1.45
    bsdf.inputs["Thin Wall"].default_value = bool(thin)
    return _finish(mat, (rgb,), min_l, rgb)


def emissive(color: str = "#ffd9a0", strength: float = 3.0, *, name: Optional[str] = None,
             base: Optional[str] = None, min_lstar: Optional[float] = None):
    """Glowing glass / bulb (lanterns, skylight panels). Emission Strength is the socket animated by flicker."""
    min_l = _min_lstar(min_lstar)
    rgb = lift_to_lstar(color, min_l)
    base_rgb = lift_to_lstar(base or color, min_l)
    mat, n, bsdf, _ = _new_material(name or "emissive", "emissive")
    bsdf.inputs["Base Color"].default_value = _rgba(base_rgb)
    bsdf.inputs["Roughness"].default_value = 0.4
    bsdf.inputs["Emission Color"].default_value = _rgba(rgb)
    bsdf.inputs["Emission Strength"].default_value = strength
    mat["vs_emission_strength"] = float(strength)
    return _finish(mat, (base_rgb, rgb), min_l, base_rgb)


def flat(color: str, *, name: Optional[str] = None, roughness: float = 0.9, min_lstar: Optional[float] = None):
    """Plain matte colour (distant silhouettes, blockouts)."""
    min_l = _min_lstar(min_lstar)
    rgb = lift_to_lstar(color, min_l)
    mat, n, bsdf, _ = _new_material(name or "flat", "flat")
    bsdf.inputs["Base Color"].default_value = _rgba(rgb)
    bsdf.inputs["Roughness"].default_value = roughness
    return _finish(mat, (rgb,), min_l, rgb)


CATALOG = {
    "plaster": plaster, "stone": stone, "sandstone": sandstone, "brick": brick, "roof_tiles": roof_tiles,
    "painted_wood": painted_wood, "oiled_wood": oiled_wood, "fabric": fabric, "painted_metal": painted_metal,
    "cobblestones": cobblestones, "sand": sand, "foliage": foliage, "glass": glass, "emissive": emissive,
    "flat": flat,
}


def palette_lstars(mat) -> list[float]:
    """L* of every palette colour recorded on a toolkit material (empty for foreign materials)."""
    return [lstar(h) for h in mat.get("vs_palette", [])]
