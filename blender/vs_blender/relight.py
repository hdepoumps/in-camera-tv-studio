"""Apply `RelightParams` (studio/contracts.py) inside Blender (ARCHITECTURE.md §13).

- Key light: the object named by the scene's `blender.relight.key_light`.
  - direction (`key_direction_tv`, unit vector TOWARDS the light, TV frame) -> rotation: the lamp's local +Z axis
    points towards the light (a sun / spot / area lamp emits along its local -Z). A non-sun lamp is also moved to
    `pivot + distance · direction` (pivot: custom property `relight_pivot`, Blender axes, default the origin),
    keeping its distance to the pivot.
  - colour temperature -> lamp colour by a blackbody conversion (`blackbody_rgb`: Planckian locus of Kim et al.
    2002, CIE xy -> XYZ -> linear Rec.709, luminance 1); Blender's own `use_temperature` is turned off.
  - intensity: `energy = authored_strength × key_intensity`; the authored strength is stored on first use as the
    custom property `authored_strength` of the object, so applying several RelightParams in a row is idempotent.
- World (when the scene's `blender.relight.world` is true): Background strength = authored × `ambient_intensity`,
  colour = authored colour × `ambient_rgb_lin` (custom properties `authored_strength` / `authored_color` of the
  world). When the Background colour is driven by a texture, a multiply node `VS_AMBIENT_TINT` is inserted (or an
  existing node of that name is reused: its sockets are looked up by identifier, then by name).
- Ambient lamps (custom property `relight_role = "ambient"`, e.g. the toolkit's fill and bounce lights) follow the
  ambient multiplier when the world is adjustable: energy = authored × `ambient_intensity`, colour = authored colour ×
  `ambient_rgb_lin` (normalised to max 1, the excess goes into the energy). A lamp whose energy or colour is
  keyframed is left untouched (its F-curves would override the value at every frame) and reported.

The conversions are pure functions (no `bpy` import at module level).
"""
from __future__ import annotations

import math

AUTHORED_STRENGTH = "authored_strength"
AUTHORED_COLOR = "authored_color"
PIVOT = "relight_pivot"
RELIGHT_ROLE = "relight_role"
TINT_NODE = "VS_AMBIENT_TINT"
CCT_RANGE_K = (1667.0, 25000.0)   # validity range of the Planckian locus approximation

# CIE XYZ -> linear sRGB / Rec.709 (D65).
_XYZ_TO_REC709 = ((3.2404542, -1.5371385, -0.4985314),
                  (-0.9692660, 1.8760108, 0.0415560),
                  (0.0556434, -0.2040259, 1.0572252))


def planckian_xy(cct_k):
    """CIE 1931 xy chromaticity of a blackbody (Kim et al. 2002 cubic approximation, 1667 K - 25000 K)."""
    T = min(max(float(cct_k), CCT_RANGE_K[0]), CCT_RANGE_K[1])
    if T <= 4000.0:
        x = -0.2661239e9 / T ** 3 - 0.2343589e6 / T ** 2 + 0.8776956e3 / T + 0.179910
    else:
        x = -3.0258469e9 / T ** 3 + 2.1070379e6 / T ** 2 + 0.2226347e3 / T + 0.240390
    if T <= 2222.0:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif T <= 4000.0:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    return x, y


def blackbody_rgb(cct_k):
    """Linear Rec.709 colour of a blackbody, normalised to luminance Y = 1 (negative components clipped)."""
    x, y = planckian_xy(cct_k)
    XYZ = (x / y, 1.0, (1.0 - x - y) / y)
    rgb = [max(0.0, sum(m * c for m, c in zip(row, XYZ))) for row in _XYZ_TO_REC709]
    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return tuple(c / lum for c in rgb)


def light_color_and_gain(cct_k):
    """(colour with max component 1, energy gain) so that colour × gain = `blackbody_rgb` (Blender colours are
    kept in [0, 1])."""
    rgb = blackbody_rgb(cct_k)
    m = max(rgb)
    return tuple(c / m for c in rgb), m


def _normalize(v):
    n = math.sqrt(sum(float(c) * float(c) for c in v))
    if n <= 0:
        raise ValueError("Zero key light direction")
    return tuple(float(c) / n for c in v)


_TRANSFORM_PATHS = ("rotation_euler", "rotation_quaternion", "rotation_axis_angle", "location")


def _fcurve_collections(action):
    """F-curve collections of an action: legacy `action.fcurves` or the channel bags of layered actions (5.x)."""
    legacy = getattr(action, "fcurves", None)
    if legacy is not None:
        yield legacy
    for layer in getattr(action, "layers", []):
        for strip in getattr(layer, "strips", []):
            for bag in getattr(strip, "channelbags", []):
                yield bag.fcurves


def _remove_transform_fcurves(obj):
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return
    for fcurves in _fcurve_collections(ad.action):
        for fc in list(fcurves):
            if fc.data_path in _TRANSFORM_PATHS:
                fcurves.remove(fc)


def apply_key_light(obj, params):
    """Apply direction / colour temperature / intensity to the key light object `obj`. Returns a summary dict."""
    from mathutils import Matrix, Vector

    from vs_blender import tv_to_blender

    light = obj.data
    if AUTHORED_STRENGTH not in obj:
        obj[AUTHORED_STRENGTH] = float(light.energy)
    authored = float(obj[AUTHORED_STRENGTH])

    # Remove keyframed rotation / location: they would override the relit transform at every frame_set.
    _remove_transform_fcurves(obj)

    d = Vector(tv_to_blender(_normalize(params["key_direction_tv"])))
    q = d.to_track_quat("Z", "Y")
    loc = obj.matrix_world.to_translation()
    if light.type != "SUN":
        pivot = Vector(tuple(obj[PIVOT])) if PIVOT in obj else Vector((0.0, 0.0, 0.0))
        loc = pivot + d * (loc - pivot).length
    scale = obj.matrix_world.to_scale()
    obj.matrix_world = Matrix.LocRotScale(loc, q, scale)

    color, gain = light_color_and_gain(params["key_color_temperature_k"])
    if hasattr(light, "use_temperature"):
        light.use_temperature = False
    light.color = color
    light.energy = authored * float(params["key_intensity"]) * gain
    return {"key_light": obj.name, "energy": float(light.energy), "color": list(color),
            "direction_blender": list(d)}


def _background_node(world):
    nt = world.node_tree
    if nt is None:
        return None
    out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD" and getattr(n, "is_active_output", True)), None)
    if out is not None and out.inputs["Surface"].is_linked:
        node = out.inputs["Surface"].links[0].from_node
        if node.type == "BACKGROUND":
            return node
    return next((n for n in nt.nodes if n.type == "BACKGROUND"), None)


def _sock(sockets, key):
    """Socket by identifier (Blender 5.x `sockets[...]` looks names up), then by name."""
    for s in sockets:
        if getattr(s, "identifier", None) == key:
            return s
    for s in sockets:
        if s.name == key:
            return s
    base = key.split("_")[0]   # "A_Color" -> "A" (name of the socket of the requested type)
    for s in sockets:
        if s.name == base and getattr(s, "enabled", True):
            return s
    raise KeyError(key)


def _is_keyframed(id_data, paths):
    ad = getattr(id_data, "animation_data", None)
    if ad is None or ad.action is None:
        return False
    for fcurves in _fcurve_collections(ad.action):
        if any(fc.data_path in paths for fc in fcurves):
            return True
    return False


def apply_ambient_lights(objects, params):
    """Scale the lamps tagged `relight_role = "ambient"` by the ambient multiplier. Returns a summary list."""
    amb = [float(c) for c in params.get("ambient_rgb_lin", [1.0, 1.0, 1.0])]
    k = float(params.get("ambient_intensity", 1.0))
    m = max(max(amb), 1e-9)
    out = []
    for obj in objects:
        if obj.type != "LIGHT" or obj.get(RELIGHT_ROLE) != "ambient":
            continue
        light = obj.data
        if _is_keyframed(light, ("energy", "color")) or _is_keyframed(obj, ("data.energy", "data.color")):
            out.append({"light": obj.name, "skipped": "keyframed"})
            continue
        if AUTHORED_STRENGTH in obj:
            authored = float(obj[AUTHORED_STRENGTH])
        elif AUTHORED_STRENGTH in light:
            authored = float(light[AUTHORED_STRENGTH])
        else:
            authored = float(light.energy)
            obj[AUTHORED_STRENGTH] = authored
        if AUTHORED_COLOR not in light:
            light[AUTHORED_COLOR] = list(light.color)[:3]
        a = [float(c) for c in light[AUTHORED_COLOR]]
        light.color = (a[0] * amb[0] / m, a[1] * amb[1] / m, a[2] * amb[2] / m)
        light.energy = authored * k * m
        out.append({"light": obj.name, "energy": float(light.energy)})
    return out


def apply_world(world, params):
    """Ambient multiplier / colour on the world Background. Returns a summary dict."""
    bg = _background_node(world)
    amb = [float(c) for c in params.get("ambient_rgb_lin", [1.0, 1.0, 1.0])]
    k = float(params.get("ambient_intensity", 1.0))
    if bg is None:
        # World without a node tree: plain colour.
        if AUTHORED_COLOR not in world:
            world[AUTHORED_COLOR] = list(world.color)
        world.color = [c * a * k for c, a in zip(world[AUTHORED_COLOR], amb)]
        return {"world": world.name, "mode": "color"}
    strength = bg.inputs["Strength"]
    color = bg.inputs["Color"]
    if AUTHORED_STRENGTH not in world:
        world[AUTHORED_STRENGTH] = float(strength.default_value)
    strength.default_value = float(world[AUTHORED_STRENGTH]) * k
    if not color.is_linked:
        if AUTHORED_COLOR not in world:
            world[AUTHORED_COLOR] = list(color.default_value)[:3]
        a = world[AUTHORED_COLOR]
        color.default_value = (a[0] * amb[0], a[1] * amb[1], a[2] * amb[2], 1.0)
        return {"world": world.name, "mode": "background_color", "strength": strength.default_value}
    nt = world.node_tree
    tint = nt.nodes.get(TINT_NODE)
    if tint is None:
        src = color.links[0].from_socket
        tint = nt.nodes.new("ShaderNodeMix")
        tint.name = TINT_NODE
        tint.data_type = "RGBA"
        tint.blend_type = "MULTIPLY"
        _sock(tint.inputs, "Factor_Float").default_value = 1.0
        nt.links.new(src, _sock(tint.inputs, "A_Color"))
        nt.links.new(_sock(tint.outputs, "Result_Color"), color)
    _sock(tint.inputs, "B_Color").default_value = (amb[0], amb[1], amb[2], 1.0)
    return {"world": world.name, "mode": "tint_node", "strength": strength.default_value}


def apply_relight(scene, params, relight_section):
    """Apply RelightParams `params` (dict) using the scene's `blender.relight` section (key_light, world)."""
    import bpy

    summary = {}
    name = (relight_section or {}).get("key_light")
    if name:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "LIGHT":
            raise RuntimeError(f"Key light object not found or not a light: {name!r}")
        summary.update(apply_key_light(obj, params))
    if (relight_section or {}).get("world", False):
        if scene.world is not None:
            summary.update(apply_world(scene.world, params))
        ambient = apply_ambient_lights(scene.objects, params)
        if ambient:
            summary["ambient_lights"] = ambient
    return summary
