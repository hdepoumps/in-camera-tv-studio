"""Exactly periodic ambient motion for seamless loops (ARCHITECTURE.md §12), baked to keyframes.

Rules
- Period = `loop_frames` (N). Every motion is a sum of terms with a WHOLE number of cycles per loop, or noise
  sampled on a circle in time (`periodic_noise`), so the value at frame N equals the value at frame 0.
- Everything is baked to keyframes at frames 0..N (key N is written as the literal value of key 0, linear
  interpolation, Cycles F-modifier outside): no Python drivers, so the saved .blend animates in any Blender process
  (auto-exec off) and renders identically.
- Damping masks keep motion (and light changes) tiny near the seam band: a mask maps a world point (Blender axes)
  to a factor in [0, 1] (0 = frozen). `SeamBand` is the wedge of rays from the camera centre around the panel's top
  edge (the seam seen by the camera); `BoxMask` an axis-aligned box; any callable `p -> factor` works.
- Do not animate `KEY_LIGHT` or the world strength: the relight owns them (ARCHITECTURE.md §13).

The pure functions (`periodic_noise`, `periodic_sines`, masks) do not need `bpy`.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Iterable, Optional, Sequence, Union

try:  # pure helpers stay importable outside Blender
    import bpy
    from mathutils import Matrix, Vector
except ImportError:  # pragma: no cover
    bpy = None
    Matrix = Vector = None

TWO_PI = 2.0 * math.pi

# ---------------------------------------------------------------------------------------------------------------
# Periodic signals (pure Python)
# ---------------------------------------------------------------------------------------------------------------

_PERM_CACHE: dict[int, list[int]] = {}
_GRAD3 = [(1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
          (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1)]


def _perm(seed: int) -> list[int]:
    p = _PERM_CACHE.get(seed)
    if p is None:
        p = list(range(256))
        random.Random(seed * 1013 + 7).shuffle(p)
        p = p + p
        _PERM_CACHE[seed] = p
    return p


def _fade(t: float) -> float:
    return t * t * t * (t * (t * 6 - 15) + 10)


def gradient_noise3(x: float, y: float, z: float, seed: int = 0) -> float:
    """Deterministic 3-D Perlin gradient noise in about [-1, 1] (seeded permutation)."""
    p = _perm(seed)
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    xi, yi, zi = xi & 255, yi & 255, zi & 255
    u, v, w = _fade(xf), _fade(yf), _fade(zf)

    def g(ix, iy, iz, dx, dy, dz):
        gr = _GRAD3[p[p[p[ix] + iy] + iz] % 12]
        return gr[0] * dx + gr[1] * dy + gr[2] * dz

    def lerp(a, b, t):
        return a + (b - a) * t

    x1 = lerp(g(xi, yi, zi, xf, yf, zf), g(xi + 1, yi, zi, xf - 1, yf, zf), u)
    x2 = lerp(g(xi, yi + 1, zi, xf, yf - 1, zf), g(xi + 1, yi + 1, zi, xf - 1, yf - 1, zf), u)
    y1 = lerp(x1, x2, v)
    x3 = lerp(g(xi, yi, zi + 1, xf, yf, zf - 1), g(xi + 1, yi, zi + 1, xf - 1, yf, zf - 1), u)
    x4 = lerp(g(xi, yi + 1, zi + 1, xf, yf - 1, zf - 1), g(xi + 1, yi + 1, zi + 1, xf - 1, yf - 1, zf - 1), u)
    y2 = lerp(x3, x4, v)
    return lerp(y1, y2, w)


def phase(t: float, period: float) -> float:
    """Angle 2*pi*(t mod period)/period, reduced BEFORE trigonometry so that t = period gives exactly 0."""
    return TWO_PI * (math.fmod(t, period) % period) / period


def periodic_noise(t: float, period: float, seed: int = 0, *, radius: float = 1.0, octaves: int = 3,
                   persistence: float = 0.5) -> float:
    """Smooth noise in about [-1, 1], exactly periodic in t with `period` (noise sampled on a circle in time).

    `radius` sets how busy it is: about 2*radius independent wiggles per period at the first octave.
    """
    a = phase(t, period)
    cx, cy = math.cos(a), math.sin(a)
    z = (seed % 997) * 3.731 + 0.5
    total, norm, amp, freq = 0.0, 0.0, 1.0, 1.0
    for o in range(max(1, octaves)):
        total += amp * gradient_noise3(cx * radius * freq + 11.3 * o, cy * radius * freq - 7.1 * o, z, seed)
        norm += amp
        amp *= persistence
        freq *= 2.0
    # Perlin values rarely exceed +-0.7: rescale to use about [-1, 1].
    return max(-1.0, min(1.0, 1.4 * total / norm))


def periodic_sines(t: float, period: float, terms: Sequence[tuple[int, float, float]]) -> float:
    """Sum of a * sin(2*pi*k*t/period + phi) over terms (k whole cycles per period, a amplitude, phi phase)."""
    a = phase(t, period)
    return sum(amp * math.sin(int(k) * a + ph) for k, amp, ph in terms)


def cycles_per_loop(loop_frames: int, period_frames: float) -> int:
    """Whole number of cycles per loop closest to the desired period (>= 1)."""
    if period_frames <= 0:
        return 1
    return max(1, int(round(loop_frames / period_frames)))


# ---------------------------------------------------------------------------------------------------------------
# Damping masks (pure Python on 3-tuples)
# ---------------------------------------------------------------------------------------------------------------

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    n = math.sqrt(_dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n) if n > 0 else (0.0, 0.0, 0.0)


def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 0.0 if x < e0 else 1.0
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


class SeamBand:
    """Calm band around the seam: rays from the camera centre `eye` close to the plane through `eye` and the
    panel's top edge [edge_a, edge_b] (Blender axes).

    factor(p) = 0 within `half_angle` of that plane (frozen), rising smoothly to 1 at `half_angle * falloff`,
    never below `floor`. Works for points and, through `direction_factor`, for sky directions.
    """

    def __init__(self, eye, edge_a, edge_b, half_angle_rad: float, *, falloff: float = 3.0, floor: float = 0.0):
        self.eye = tuple(float(c) for c in eye)
        self.edge_a = tuple(float(c) for c in edge_a)
        self.edge_b = tuple(float(c) for c in edge_b)
        self.normal = _norm(_cross(_sub(self.edge_b, self.edge_a), _sub(self.edge_a, self.eye)))
        self.half_angle = float(half_angle_rad)
        self.falloff = float(falloff)
        self.floor = float(floor)
        self.sin_inner = math.sin(self.half_angle)
        self.sin_outer = math.sin(min(math.pi / 2, self.half_angle * self.falloff))

    @classmethod
    def from_frame(cls, frame, *, band_px: Optional[float] = None, falloff: float = 3.0, floor: float = 0.0,
                   eye=None) -> "SeamBand":
        """Band of `animation.seam_calm_band_px` camera pixels (default) around the seam, from the assumed eye."""
        band = frame.seam_calm_band_px if band_px is None else band_px
        a, b = frame.seam_edge()
        return cls(eye or frame.camera_center, a, b, math.atan(band / frame.focal_px), falloff=falloff, floor=floor)

    def sin_angle(self, p) -> float:
        d = _sub(tuple(p), self.eye)
        n = math.sqrt(_dot(d, d))
        return abs(_dot(d, self.normal)) / n if n > 1e-9 else 0.0

    def __call__(self, p) -> float:
        return max(self.floor, smoothstep(self.sin_inner, self.sin_outer, self.sin_angle(p)))

    def direction_factor(self, d) -> float:
        """Factor for a direction at infinity (sky)."""
        dn = _norm(tuple(d))
        return max(self.floor, smoothstep(self.sin_inner, self.sin_outer, abs(_dot(dn, self.normal))))


class BoxMask:
    """0 inside the axis-aligned box [lo, hi] (Blender axes), 1 beyond `falloff_m` from it."""

    def __init__(self, lo, hi, falloff_m: float = 0.5, floor: float = 0.0):
        self.lo = tuple(float(c) for c in lo)
        self.hi = tuple(float(c) for c in hi)
        self.falloff = float(falloff_m)
        self.floor = float(floor)

    def __call__(self, p) -> float:
        d = math.sqrt(sum(max(lo - c, 0.0, c - hi) ** 2 for c, lo, hi in zip(p, self.lo, self.hi)))
        return max(self.floor, smoothstep(0.0, self.falloff, d))


MaskLike = Union[None, Callable, SeamBand, BoxMask, dict, tuple, list]


def resolve_mask(mask: MaskLike) -> Optional[Callable]:
    """None, a callable p -> factor, a SeamBand/BoxMask, a box {"min","max","falloff"} / (min, max[, falloff]),
    or a list of those (combined by the minimum)."""
    if mask is None:
        return None
    if isinstance(mask, dict):
        return BoxMask(mask["min"], mask["max"], mask.get("falloff", 0.5))
    if isinstance(mask, (tuple, list)):
        if len(mask) in (2, 3) and all(isinstance(m, (tuple, list)) and len(m) == 3 for m in mask[:2]) and \
                (len(mask) == 2 or isinstance(mask[2], (int, float))):
            return BoxMask(mask[0], mask[1], mask[2] if len(mask) == 3 else 0.5)
        parts = [resolve_mask(m) for m in mask]
        parts = [m for m in parts if m is not None]
        return (lambda p: min(m(p) for m in parts)) if parts else None
    if callable(mask):
        return mask
    raise TypeError(f"unsupported mask {mask!r}")


def mask_value(mask: MaskLike, points: Iterable) -> float:
    """Minimum of the mask over points (1 without a mask)."""
    m = resolve_mask(mask)
    if m is None:
        return 1.0
    vals = [m(tuple(p)) for p in points]
    return min(vals) if vals else 1.0


# ---------------------------------------------------------------------------------------------------------------
# Baking (Blender)
# ---------------------------------------------------------------------------------------------------------------

def _loop_frames(loop_frames: Optional[int]) -> int:
    if loop_frames:
        return int(loop_frames)
    from . import scene_io
    return scene_io.current().loop_frames


def iter_fcurves(id_data):
    """F-curves of an ID's assigned action (slotted actions of Blender >= 4.4)."""
    ad = getattr(id_data, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    from bpy_extras import anim_utils
    cb = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
    return list(cb.fcurves) if cb is not None else []


def _fcurve(id_data, data_path: str, index: int):
    """F-curve of a property, created by inserting a key at frame 0. Blender may store the path in another
    spelling (a node socket by index rather than by name), so a newly created curve is matched first."""
    before = {(fc.data_path, fc.array_index) for fc in iter_fcurves(id_data)}
    id_data.keyframe_insert(data_path=data_path, index=index, frame=0)
    want = max(index, 0)
    curves = iter_fcurves(id_data)
    for fc in curves:
        if fc.data_path == data_path and fc.array_index == want:
            return fc
    for fc in curves:
        if (fc.data_path, fc.array_index) not in before and fc.array_index == want:
            return fc
    target = id_data.path_resolve(data_path, False)
    for fc in curves:
        try:
            if fc.array_index == want and id_data.path_resolve(fc.data_path, False) == target:
                return fc
        except ValueError:
            continue
    raise RuntimeError(f"no F-curve for {data_path}[{index}] on {id_data!r}")


def bake(id_data, data_path: str, values, *, index: int = -1, loop_frames: Optional[int] = None) -> list:
    """Bake a periodic property: `values` is a callable frame -> value (scalar or tuple) or a list of N values.

    Keys at frames 0..N (key N = key 0), linear, Cycles modifier. Returns the F-curves.
    """
    n = _loop_frames(loop_frames)
    if callable(values):
        vals = [values(f) for f in range(n)]
    else:
        vals = list(values)[:n]
        if len(vals) != n:
            raise ValueError(f"expected {n} values, got {len(vals)}")
    vals.append(vals[0])
    is_vec = isinstance(vals[0], (tuple, list)) or (hasattr(vals[0], "__len__") and not isinstance(vals[0], str))
    comps = range(len(vals[0])) if is_vec and index < 0 else [index if index >= 0 else -1]
    curves = []
    for c in comps:
        series = [v[c] for v in vals] if is_vec and index < 0 else [v[index] if is_vec else v for v in vals]
        fc = _fcurve(id_data, data_path, c)
        kp = fc.keyframe_points
        if len(kp) > 1:
            for _ in range(len(kp) - 1):
                kp.remove(kp[-1])
        kp.add(len(series) - 1)
        co = []
        for f, v in enumerate(series):
            co.extend((float(f), float(v)))
        kp.foreach_set("co", co)
        kp.foreach_set("interpolation", [bpy.types.Keyframe.bl_rna.properties["interpolation"]
                                         .enum_items["LINEAR"].value] * len(series))
        fc.update()
        if not any(m.type == "CYCLES" for m in fc.modifiers):
            fc.modifiers.new("CYCLES")
        curves.append(fc)
    return curves


def world_points(obj, local_points: Optional[Iterable] = None):
    """World positions of local points (default: bounding-box corners and centre)."""
    bpy.context.view_layer.update()
    mw = obj.matrix_world
    if local_points is None:
        corners = [Vector(c) for c in obj.bound_box] if obj.type in {"MESH", "CURVE"} else [Vector((0, 0, 0))]
        centre = sum(corners, Vector((0, 0, 0))) / len(corners)
        local_points = corners + [centre]
    return [tuple(mw @ Vector(p)) for p in local_points]


def object_mask(obj, mask: MaskLike) -> float:
    return mask_value(mask, world_points(obj))


# ---------------------------------------------------------------------------------------------------------------
# Wind on vertices: travelling waves as pairs of shape keys in quadrature
# ---------------------------------------------------------------------------------------------------------------

def _ensure_basis(obj):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    return obj.data.shape_keys


def wind_shape_keys(obj, *, amplitude_m: float, direction=(0.0, 1.0, 0.0), weight: Optional[Callable] = None,
                    weights: Optional[Sequence[float]] = None,
                    wave_axis=(1.0, 0.0, 0.0), wavelength_m: float = 2.0, period_s: float = 3.0,
                    harmonics: int = 2, gust: float = 0.3, seed: int = 0, mask: MaskLike = None,
                    name: str = "wind", loop_frames: Optional[int] = None, fps: Optional[float] = None) -> list:
    """Periodic wind on a mesh: displacement(v, t) = A w(v) m(v) sum_h a_h sin(w_h t - k_h x(v) + psi_h) dir.

    - `direction`, `wave_axis`: object-space vectors (displacement direction, travel direction of the wave).
    - `weight(co_local) -> float` and / or `weights` (one value per vertex): amplitude weight per vertex
      (e.g. distance below a flag's attachment).
    - Each harmonic h has whole cycles per loop (period close to period_s / h) and makes two shape keys
      ("<name>_c<h>", "<name>_s<h>") whose values are baked sin / cos of the time phase times a periodic gust
      envelope `1 + gust * periodic_noise`: exactly periodic. The mask damps per vertex (world position).
    Returns the created shape keys.
    """
    from . import scene_io
    n = _loop_frames(loop_frames)
    fps = fps or scene_io.current().fps
    m = resolve_mask(mask)
    keys = _ensure_basis(obj)
    me = obj.data
    bpy.context.view_layer.update()
    mw = obj.matrix_world
    d = Vector(direction).normalized()
    ax = Vector(wave_axis).normalized() if Vector(wave_axis).length > 0 else Vector((1, 0, 0))
    rest = [v.co.copy() for v in me.vertices]
    if weights is not None and len(weights) != len(rest):
        raise ValueError("weights: one value per vertex")
    w = [(weight(tuple(co)) if weight else 1.0) * (weights[i] if weights is not None else 1.0)
         * (m(tuple(mw @ co)) if m else 1.0) for i, co in enumerate(rest)]
    rnd = random.Random(seed * 31 + 5)
    base_cycles = cycles_per_loop(n, period_s * fps)
    created = []
    for h in range(1, max(1, harmonics) + 1):
        cyc = base_cycles * h + (rnd.randint(0, 1) if h > 1 else 0)
        amp = amplitude_m / (h ** 1.3)
        k = TWO_PI * h / max(1e-6, wavelength_m)
        psi = rnd.uniform(0, TWO_PI)
        kc = obj.shape_key_add(name=f"{name}_c{h}", from_mix=False)
        ks = obj.shape_key_add(name=f"{name}_s{h}", from_mix=False)
        for kb in (kc, ks):
            kb.slider_min = -2.0
            kb.slider_max = 2.0
        co_c, co_s = [], []
        for co, wv in zip(rest, w):
            ph = k * co.dot(ax) - psi
            pc = co + d * (wv * amp * math.cos(ph))
            ps = co - d * (wv * amp * math.sin(ph))
            co_c.extend(pc)
            co_s.extend(ps)
        kc.data.foreach_set("co", co_c)
        ks.data.foreach_set("co", co_s)
        gseed = seed * 17 + h

        def env(f, gseed=gseed):
            return 1.0 + gust * periodic_noise(f, n, gseed, radius=1.2, octaves=2)

        bake(keys, f'key_blocks["{kc.name}"].value',
             lambda f, cyc=cyc, env=env: env(f) * math.sin(cyc * phase(f, n)), loop_frames=n)
        bake(keys, f'key_blocks["{ks.name}"].value',
             lambda f, cyc=cyc, env=env: env(f) * math.cos(cyc * phase(f, n)), loop_frames=n)
        created += [kc, ks]
    me.update()
    return created


def flap_shape_key(obj, displaced_co: Callable, *, period_s: float = 0.4, name: str = "flap",
                   loop_frames: Optional[int] = None, fps: Optional[float] = None, amplitude: float = 1.0,
                   phase0: float = 0.0):
    """One shape key (rest -> displaced_co(co)) with a baked value sin(whole cycles) (wing beats, ripples)."""
    from . import scene_io
    n = _loop_frames(loop_frames)
    fps = fps or scene_io.current().fps
    keys = _ensure_basis(obj)
    kb = obj.shape_key_add(name=name, from_mix=False)
    kb.slider_min, kb.slider_max = -2.0, 2.0
    flat = []
    for v in obj.data.vertices:
        flat.extend(displaced_co(tuple(v.co)))
    kb.data.foreach_set("co", flat)
    cyc = cycles_per_loop(n, period_s * fps)
    bake(keys, f'key_blocks["{kb.name}"].value',
         lambda f: amplitude * math.sin(cyc * phase(f, n) + phase0), loop_frames=n)
    return kb


# ---------------------------------------------------------------------------------------------------------------
# Rigid motion, lights, paths
# ---------------------------------------------------------------------------------------------------------------

def sway_rotation(obj, *, axis: int = 0, amplitude_deg: float = 2.0, period_s: float = 4.0, harmonics: int = 2,
                  noise: float = 0.3, seed: int = 0, mask: MaskLike = None, loop_frames: Optional[int] = None,
                  fps: Optional[float] = None) -> list:
    """Rigid periodic sway of an object about one of its Euler axes around its origin (hanging lanterns, signs,
    trees as a whole). Amplitude damped by the mask over the object's bounding box."""
    from . import scene_io
    n = _loop_frames(loop_frames)
    fps = fps or scene_io.current().fps
    damp = object_mask(obj, mask)
    rnd = random.Random(seed * 13 + 3)
    base = cycles_per_loop(n, period_s * fps)
    terms = [(base * h, 1.0 / h ** 1.5, rnd.uniform(0, TWO_PI)) for h in range(1, max(1, harmonics) + 1)]
    norm = sum(t[1] for t in terms)
    rest = obj.rotation_euler[axis]
    amp = math.radians(amplitude_deg) * damp

    def value(f):
        s = periodic_sines(f, n, terms) / norm
        s += noise * periodic_noise(f, n, seed, radius=1.5)
        return rest + amp * s / (1.0 + noise)

    return bake(obj, "rotation_euler", value, index=axis, loop_frames=n)


def light_flicker(light_obj, *, amount: float = 0.08, speed: float = 3.0, seed: int = 0, mask: MaskLike = None,
                  influence_radius_m: float = 2.0, emissive_materials: Sequence = (),
                  loop_frames: Optional[int] = None) -> list:
    """Gentle periodic flicker of a lamp's energy (and of the Emission Strength of `emissive_materials`).

    The amount is damped by the mask at the lamp and at +-influence_radius_m around it, since the light it casts
    reaches surfaces there. Never use it on KEY_LIGHT.
    """
    from . import KEY_LIGHT_NAME
    if light_obj.name == KEY_LIGHT_NAME:
        raise ValueError("KEY_LIGHT is owned by the relight: do not animate it")
    n = _loop_frames(loop_frames)
    c = Vector(world_points(light_obj, [(0, 0, 0)])[0])
    r = influence_radius_m
    probes = [c] + [c + Vector(o) * r for o in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    damp = mask_value(mask, [tuple(p) for p in probes])
    a = amount * damp
    curves = []
    base = light_obj.data.energy

    def factor(f):
        return 1.0 + a * periodic_noise(f, n, seed, radius=speed, octaves=3)

    curves += bake(light_obj.data, "energy", lambda f: base * factor(f), loop_frames=n)
    for mat in emissive_materials:
        bsdf = next((nd for nd in mat.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        s0 = bsdf.inputs["Emission Strength"].default_value
        path = f'nodes["{bsdf.name}"].inputs["Emission Strength"].default_value'
        curves += bake(mat.node_tree, path, lambda f, s0=s0: s0 * factor(f), loop_frames=n)
    return curves


def loop_path(obj, *, center, radii=(6.0, 2.0, 1.0), cycles: int = 1, seed: int = 0, bank_deg: float = 15.0,
              mask: MaskLike = None, loop_frames: Optional[int] = None) -> list:
    """Closed periodic flight path (figure-of-eight Lissajous around `center`, whole cycles per loop) with the
    object yawed along its velocity and banked in turns (distant birds). Radii are damped by the mask."""
    n = _loop_frames(loop_frames)
    rnd = random.Random(seed * 101 + 9)
    p1, p2, p3 = (rnd.uniform(0, TWO_PI) for _ in range(3))
    cx, cy, cz = center
    pts = []
    for f in range(0, n, max(1, n // 24)):
        a = cycles * phase(f, n)
        pts.append((cx + radii[0] * math.sin(a + p1), cy + radii[1] * math.sin(2 * a + p2),
                    cz + radii[2] * math.sin(a + p3)))
    damp = mask_value(mask, pts)
    rx, ry, rz = (r * damp for r in radii)

    def pos(f):
        a = cycles * phase(f, n)
        return (cx + rx * math.sin(a + p1), cy + ry * math.sin(2 * a + p2), cz + rz * math.sin(a + p3))

    def vel(f):
        a = cycles * phase(f, n)
        return (rx * math.cos(a + p1), 2 * ry * math.cos(2 * a + p2), rz * math.cos(a + p3))

    def rot(f):
        vx, vy, vz = vel(f)
        yaw = math.atan2(vy, vx) - math.pi / 2       # local +y forward
        a = cycles * phase(f, n)
        turn = -math.sin(2 * a + p2) * math.sin(a + p1)
        pitch = math.atan2(vz, math.hypot(vx, vy) + 1e-9)
        return (pitch, math.radians(bank_deg) * turn, yaw)

    # unwrap the yaw so linear interpolation never spins through 2*pi between frames
    rots = [rot(f) for f in range(n)]
    unwrapped = [rots[0]]
    for r in rots[1:]:
        prev = unwrapped[-1][2]
        yaw = r[2] + TWO_PI * round((prev - r[2]) / TWO_PI)
        unwrapped.append((r[0], r[1], yaw))
    if damp <= 0.0:
        obj.location = pos(0)
        obj.rotation_euler = rots[0]
        return []
    curves = bake(obj, "location", pos, loop_frames=n)
    curves += bake(obj, "rotation_euler", unwrapped, loop_frames=n)
    return curves
