"""Sky, key light (relight convention), periodic clouds, fill and bounce lights (runs inside Blender).

Relight convention (ARCHITECTURE.md §13, applied by vs_blender/relight.py):
- `KEY_LIGHT`: a SUN lamp; custom properties `authored_strength` (on the object AND its light data;
  energy = authored_strength x blackbody gain of the authored temperature, the relight's formula),
  `authored_direction_tv` (unit vector TOWARDS the light, TV frame), `authored_temperature_k`, `authored_color`.
  Its local +Z points towards the light (a sun shines along its local -Z). Never animated.
- World: Background node named `WORLD_BACKGROUND`; the world carries `authored_strength` (= that node's Strength)
  and `authored_color` (linear). Clouds and sky colour live upstream of that node, so the ambient multiplier
  scales them (the relight inserts its tint node between them and the Background).
- Fill / bounce lamps carry `relight_role = "ambient"` and `authored_strength`: they follow the ambient multiplier.
- Never dark: the gradient colours and the cloud colour are lifted to L* >= scenes.min_lstar; a physical sky is
  mixed over the gradient with a bounded weight and scaled to a sane brightness under the Standard view transform.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import bpy
from mathutils import Vector

from . import (AUTHORED_COLOR, AUTHORED_DIRECTION_TV, AUTHORED_STRENGTH, AUTHORED_TEMPERATURE, KEY_LIGHT_NAME,
               RELIGHT_ROLE, WORLD_BACKGROUND_NODE, animation, scene_io, tv_to_blender)
from .materials import Nodes, hex_to_srgb, lift_to_lstar, to_linear

# Brightness of the physical sky texture under the Standard view transform (its raw radiance is physical units):
# empirically, a multiple-scattering sky at a 30 degree sun gives mid-sky values of a few units; this scale
# brings it to about 0.5 (linear) so the sky reads as a bright daytime sky without clipping.
PHYSICAL_SKY_SCALE = 0.08


# ---------------------------------------------------------------------------------------------------------------
# Directions and colour temperature
# ---------------------------------------------------------------------------------------------------------------

def direction_from_angles(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    """TV-frame unit vector towards a light: azimuth 0 = towards the camera (+Z_tv), + towards +X; elevation up."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return (math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az))


def angles_from_direction(d_tv: Sequence[float]) -> tuple[float, float]:
    x, y, z = d_tv
    n = math.sqrt(x * x + y * y + z * z)
    return math.degrees(math.atan2(x, z)), math.degrees(math.asin(max(-1.0, min(1.0, y / n))))


def blackbody_linear_rgb(temperature_k: float) -> tuple[float, float, float]:
    """Linear sRGB (Rec.709) chromaticity of a Planckian radiator, normalised to max channel = 1.

    Planckian locus approximation of Kim et al. (2002), valid 1667-25000 K.
    """
    t = max(1667.0, min(25000.0, float(temperature_k)))
    if t <= 4000:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    X, Y, Z = x / y, 1.0, (1 - x - y) / y
    r = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    g = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    b = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z
    rgb = [max(0.0, c) for c in (r, g, b)]
    m = max(rgb)
    return tuple(c / m for c in rgb)


def blackbody_gain(temperature_k: float) -> float:
    """Energy factor of a max-normalised blackbody colour so that colour x gain has luminance 1."""
    r, g, b = blackbody_linear_rgb(temperature_k)
    return 1.0 / (0.2126 * r + 0.7152 * g + 0.0722 * b)


# ---------------------------------------------------------------------------------------------------------------
# Key light
# ---------------------------------------------------------------------------------------------------------------

def key_light(direction_tv: Optional[Sequence[float]] = None, *, azimuth_deg: float = -35.0,
              elevation_deg: float = 35.0, strength: float = 2.5, temperature_k: float = 5200.0,
              angle_deg: float = 2.0, name: str = KEY_LIGHT_NAME, coll=None):
    """The scene's key light: a sun lamp named KEY_LIGHT, carrying the relight properties.

    `direction_tv` (towards the light, TV frame) wins over azimuth / elevation. `strength` (stored as
    `authored_strength`) is the luminance-equivalent sun strength (W/m2 of a white sun): the lamp energy is
    strength x blackbody_gain(temperature) with a max-normalised blackbody colour, exactly as vs_blender.relight
    sets it. `angle_deg` is the sun's angular diameter (soft shadows).
    """
    d = tuple(direction_tv) if direction_tv is not None else direction_from_angles(azimuth_deg, elevation_deg)
    dn = Vector(d).normalized()
    data = bpy.data.lights.get(name) or bpy.data.lights.new(name, "SUN")
    obj = bpy.data.objects.get(name) or bpy.data.objects.new(name, data)
    scene_io.link(obj, coll)
    data.angle = math.radians(angle_deg)
    data.use_temperature = False
    col = blackbody_linear_rgb(temperature_k)
    data.color = col
    # Same convention as vs_blender.relight: colour max-normalised, energy = authored_strength x gain with
    # colour x gain of luminance 1, so relighting with the authored temperature and intensity 1 is the identity.
    data.energy = float(strength) * blackbody_gain(temperature_k)
    data.use_shadow = True
    b = Vector(tv_to_blender(dn))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = b.to_track_quat("Z", "Y")
    obj.location = (b * 20.0)
    for target in (obj, data):
        target[AUTHORED_STRENGTH] = float(strength)
        target[AUTHORED_TEMPERATURE] = float(temperature_k)
        target[AUTHORED_COLOR] = list(col)
    obj[AUTHORED_DIRECTION_TV] = [float(c) for c in dn]
    scene_io.update()
    return obj


def _light(name: str, kind: str, *, location, toward, strength: float, color_hex: str, size: float, coll,
           role: str = "ambient"):
    data = bpy.data.lights.new(name, kind)
    obj = bpy.data.objects.new(name, data)
    scene_io.link(obj, coll)
    data.energy = float(strength)
    lin = to_linear(hex_to_srgb(color_hex))
    m = max(lin) or 1.0
    data.color = tuple(c / m for c in lin)
    if kind == "AREA":
        data.shape = "DISK"
        data.size = size
    obj.location = location
    d = Vector(toward) - Vector(location)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (-d).to_track_quat("Z", "Y")
    obj[RELIGHT_ROLE] = role
    obj[AUTHORED_STRENGTH] = float(strength)
    data[AUTHORED_STRENGTH] = float(strength)
    return obj


def fill_light(frame=None, *, strength: float = 400.0, color: str = "#fff2e0", size: float = 8.0,
               height_m: float = 2.5, distance_m: float = 6.0, side: float = 1.0, coll=None,
               name: str = "FILL_LIGHT"):
    """Large soft area light from the camera side, opposite the key (side = +1 / -1 for +x / -x)."""
    frame = frame or scene_io.current()
    cx, cy, cz = frame.camera_center
    loc = (side * distance_m * 0.5, cy - distance_m * 0.3, frame.floor_z + height_m + 1.0)
    return _light(name, "AREA", location=loc, toward=(0.0, 6.0, frame.floor_z + 1.5), strength=strength,
                  color_hex=color, size=size, coll=coll)


def bounce_light(frame=None, *, strength: float = 80.0, color: str = "#ffe6c4", size: float = 8.0, coll=None,
                 name: str = "BOUNCE_LIGHT"):
    """Warm light from the ground in front of the backdrop (sun bounced by sand / paving), aimed up and back."""
    frame = frame or scene_io.current()
    loc = (0.0, 1.0, frame.floor_z + 0.2)
    return _light(name, "AREA", location=loc, toward=(0.0, 8.0, frame.floor_z + 4.0), strength=strength,
                  color_hex=color, size=size, coll=coll)


# ---------------------------------------------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------------------------------------------

def _decode_srgb(n: Nodes, color_sock):
    """Exact sRGB decode in nodes (per channel, piecewise)."""
    sep = n.new("ShaderNodeSeparateColor")
    n.link(color_sock, sep.inputs[0])
    comb = n.new("ShaderNodeCombineColor")
    for i in range(3):
        c = sep.outputs[i]
        low = n.math("DIVIDE", c, 12.92)
        high = n.math("POWER", n.math("DIVIDE", n.math("ADD", c, 0.055), 1.055), 2.4)
        is_low = n.math("LESS_THAN", c, 0.04045)
        val = n.math("ADD", n.math("MULTIPLY", low, is_low), n.math("MULTIPLY", high, n.math("SUBTRACT", 1.0, is_low)))
        n.link(val, comb.inputs[i])
    return comb.outputs[0]


def _world_base(world=None):
    scene = bpy.context.scene
    world = world or scene.world or bpy.data.worlds.new("World")
    scene.world = world
    nt = world.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    n = Nodes(nt)
    out = n.new("ShaderNodeOutputWorld")
    bg = n.new("ShaderNodeBackground")
    bg.name = bg.label = WORLD_BACKGROUND_NODE
    n.link(bg.outputs["Background"], out.inputs["Surface"])
    tc = n.new("ShaderNodeTexCoord")
    direction = n.vmath("NORMALIZE", tc.outputs["Generated"])
    return world, n, bg, direction


def _set_strength(world, bg, strength: float, ref_rgb) -> None:
    bg.inputs["Strength"].default_value = float(strength)
    world[AUTHORED_STRENGTH] = float(strength)
    world[AUTHORED_COLOR] = list(to_linear(ref_rgb))


def _gradient(n: Nodes, direction, top_rgb, bottom_rgb):
    """ARCHITECTURE.md §1 gradient: s = clamp((elevation_deg + 30) / 60), mix in encoded sRGB, then decode."""
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(direction, sep.inputs[0])
    elev = n.math("DEGREES", n.math("ARCSINE", sep.outputs["Z"]))
    s = n.map_range(elev, -30.0, 30.0)
    enc = n.mix(s, (*bottom_rgb, 1.0), (*top_rgb, 1.0))
    return _decode_srgb(n, enc)


def gradient_world(top: str = "#bcd8ee", bottom: str = "#f4ead6", *, strength: float = 1.0,
                   min_lstar: Optional[float] = None, world=None):
    """Gradient sky (same function of the ray direction as the three.js gradient background)."""
    min_l = scene_io.current().min_lstar if min_lstar is None else min_lstar
    top_rgb, bottom_rgb = lift_to_lstar(top, min_l + 15.0), lift_to_lstar(bottom, min_l + 15.0)
    world, n, bg, direction = _world_base(world)
    color = _gradient(n, direction, top_rgb, bottom_rgb)
    n.link(color, bg.inputs["Color"])
    _set_strength(world, bg, strength, top_rgb)
    world["vs_palette"] = [_hex(top_rgb), _hex(bottom_rgb)]
    return world


def physical_sky(*, sun_direction_tv: Optional[Sequence[float]] = None, weight: float = 0.6,
                 brightness: float = 1.0, top: str = "#bcd8ee", bottom: str = "#f4ead6", strength: float = 1.0,
                 sky_type: str = "MULTIPLE_SCATTERING", altitude_m: float = 200.0, air_density: float = 1.0,
                 aerosol_density: float = 1.2, ozone_density: float = 1.0, min_lstar: Optional[float] = None,
                 world=None):
    """Physical sky (Blender's scattering sky texture, sun disc OFF: KEY_LIGHT is the only sun) mixed over the
    light gradient with `weight` (<= 0.8), so the sky can never go dark. Sun direction defaults to KEY_LIGHT's."""
    min_l = scene_io.current().min_lstar if min_lstar is None else min_lstar
    top_rgb, bottom_rgb = lift_to_lstar(top, min_l + 15.0), lift_to_lstar(bottom, min_l + 15.0)
    if sun_direction_tv is None:
        key = bpy.data.objects.get(KEY_LIGHT_NAME)
        sun_direction_tv = tuple(key[AUTHORED_DIRECTION_TV]) if key is not None else direction_from_angles(-35, 35)
    world, n, bg, direction = _world_base(world)
    grad = _gradient(n, direction, top_rgb, bottom_rgb)
    sky = n.new("ShaderNodeTexSky", sky_type=sky_type)
    sky.sun_disc = False
    b = Vector(tv_to_blender(Vector(sun_direction_tv).normalized()))
    sky.sun_elevation = max(math.radians(1.0), math.asin(max(-1.0, min(1.0, b.z))))
    sky.sun_rotation = sky_sun_rotation(b)
    for attr, v in (("altitude", altitude_m), ("air_density", air_density), ("aerosol_density", aerosol_density),
                    ("ozone_density", ozone_density)):
        if hasattr(sky, attr):
            setattr(sky, attr, v)
    scale = n.new("ShaderNodeVectorMath", operation="SCALE")
    n.link(sky.outputs["Color"], scale.inputs[0])
    scale.inputs["Scale"].default_value = PHYSICAL_SKY_SCALE * brightness
    w = max(0.0, min(0.8, weight))
    color = n.mix(w, grad, scale.outputs["Vector"])
    n.link(color, bg.inputs["Color"])
    _set_strength(world, bg, strength, top_rgb)
    world["vs_palette"] = [_hex(top_rgb), _hex(bottom_rgb)]
    world["vs_sky_type"] = sky_type
    return world


def sky_sun_rotation(b: Vector) -> float:
    """Sky texture `sun_rotation` for a Blender-world direction towards the sun.

    Blender's sky texture puts the sun at horizontal direction (sin r, cos r) (azimuth r from +y towards +x),
    checked with an equirectangular render (tests/test_blender_toolkit.py).
    """
    return math.atan2(b.x, b.y)


def _hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, int(round(c * 255)))):02x}" for c in rgb)


# ---------------------------------------------------------------------------------------------------------------
# Clouds (periodic drift, cross-faded)
# ---------------------------------------------------------------------------------------------------------------

def clouds(*, coverage: float = 0.4, softness: float = 0.12, opacity: float = 0.85, color: str = "#fbfaf6",
           size_m: float = 700.0, altitude_m: float = 1500.0, drift: Sequence[float] = (0.12, 0.04),
           seed: int = 0, mask: Optional[animation.SeamBand] = None, loop_frames: Optional[int] = None,
           min_lstar: Optional[float] = None, world=None):
    """Soft clouds on a plane at `altitude_m`, mixed into the world colour, drifting periodically.

    Drift is `drift` cloud sizes per loop (keep each component <= 0.25 to avoid ghosting). Seamless by cross-fade:
    field(t) = (1 - t/N) A(q + v t) + (t/N) A(q + v (t - N)) with the same noise A, so frame N = frame 0 and the
    drift is continuous. In the seam band of `mask` (a SeamBand) the clouds are static (direction factor 0).
    """
    n_frames = animation._loop_frames(loop_frames)
    min_l = scene_io.current().min_lstar if min_lstar is None else min_lstar
    cloud_rgb = lift_to_lstar(color, max(min_l, 80.0))
    world = world or bpy.context.scene.world
    nt = world.node_tree
    bg = nt.nodes[WORLD_BACKGROUND_NODE]
    if not bg.inputs["Color"].links:
        raise RuntimeError("clouds(): build the sky first (gradient_world or physical_sky)")
    sky_sock = bg.inputs["Color"].links[0].from_socket
    n = Nodes(nt)
    n.x = 2000
    tc = n.new("ShaderNodeTexCoord")
    d = n.vmath("NORMALIZE", tc.outputs["Generated"])
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(d, sep.inputs[0])
    zc = n.math("MAXIMUM", sep.outputs["Z"], 0.03)
    k = n.math("DIVIDE", altitude_m / size_m, zc)
    comb = n.new("ShaderNodeCombineXYZ")
    n.link(n.math("MULTIPLY", sep.outputs["X"], k), comb.inputs["X"])
    n.link(n.math("MULTIPLY", sep.outputs["Y"], k), comb.inputs["Y"])
    q = comb.outputs[0]                                 # plane coordinates in cloud sizes
    w_seed = (seed % 97) * 1.37 + 0.3

    def field(offset_node_name: Optional[str]):
        vec = q
        if offset_node_name:
            add = n.new("ShaderNodeVectorMath", operation="ADD")
            add.name = add.label = offset_node_name
            n.link(q, add.inputs[0])
            vec = add.outputs["Vector"]
        return n.noise(vec, 1.0, 6.0, 0.55, w=w_seed)

    a = field("CLOUD_OFFSET_A")
    b = field("CLOUD_OFFSET_B")
    still = field(None)
    wa = n.new("ShaderNodeValue")
    wa.name = wa.label = "CLOUD_WEIGHT_B"
    moving = n.math("ADD", n.math("MULTIPLY", a, n.math("SUBTRACT", 1.0, wa.outputs[0])),
                    n.math("MULTIPLY", b, wa.outputs[0]))
    if mask is not None:
        dot = n.math("ABSOLUTE", n.vmath("DOT_PRODUCT", d, tuple(mask.normal)))
        m = n.map_range(dot, mask.sin_inner, mask.sin_outer, mask.floor, 1.0, smooth=True)
        field_val = n.math("ADD", n.math("MULTIPLY", moving, m), n.math("MULTIPLY", still, n.math("SUBTRACT", 1.0, m)))
    else:
        field_val = moving
    lo = 1.0 - coverage
    dens = n.map_range(field_val, lo - softness, lo + softness, 0.0, 1.0, smooth=True)
    horizon = n.map_range(sep.outputs["Z"], 0.02, 0.2, 0.0, 1.0, smooth=True)
    fac = n.math("MULTIPLY", n.math("MULTIPLY", dens, horizon), opacity, clamp=True)
    lin = to_linear(cloud_rgb)
    color = n.mix(fac, sky_sock, (lin[0], lin[1], lin[2], 1.0))
    n.link(color, bg.inputs["Color"])
    vx, vy = (float(c) / n_frames for c in drift)       # cloud sizes per frame
    na = f'nodes["CLOUD_OFFSET_A"].inputs[1].default_value'
    nb = f'nodes["CLOUD_OFFSET_B"].inputs[1].default_value'
    animation.bake(nt, na, lambda f: (vx * f, vy * f, 0.0), loop_frames=n_frames)
    animation.bake(nt, nb, lambda f: (vx * (f - n_frames), vy * (f - n_frames), 0.0), loop_frames=n_frames)
    animation.bake(nt, 'nodes["CLOUD_WEIGHT_B"].outputs[0].default_value', lambda f: f / n_frames,
                   loop_frames=n_frames)
    pal = list(world.get("vs_palette", []))
    world["vs_palette"] = pal + [_hex(cloud_rgb)]
    return world


def daylight_rig(frame=None, *, azimuth_deg: float = -35.0, elevation_deg: float = 35.0, sun_strength: float = 2.5,
                 temperature_k: float = 5200.0, top: str = "#bcd8ee", bottom: str = "#f4ead6",
                 physical: bool = True, with_clouds: bool = True, fill: bool = True, bounce: bool = False,
                 seed: int = 0, calm_band: bool = True):
    """Convenience: KEY_LIGHT + sky (+ clouds static in the seam band) + fill (+ bounce)."""
    frame = frame or scene_io.current()
    coll = scene_io.collection("Lights")
    key = key_light(azimuth_deg=azimuth_deg, elevation_deg=elevation_deg, strength=sun_strength,
                    temperature_k=temperature_k, coll=coll)
    if physical:
        physical_sky(top=top, bottom=bottom)
    else:
        gradient_world(top, bottom)
    if with_clouds:
        clouds(seed=seed, mask=animation.SeamBand.from_frame(frame) if calm_band else None)
    lights = [key]
    if fill:
        lights.append(fill_light(frame, side=1.0 if azimuth_deg < 0 else -1.0, coll=coll))
    if bounce:
        lights.append(bounce_light(frame, coll=coll))
    return lights
