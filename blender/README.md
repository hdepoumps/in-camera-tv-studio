# Blender backdrops

Final backdrops are full 3D scenes rendered by Blender (ARCHITECTURE.md §11-13). Everything that runs **inside**
Blender lives in `blender/vs_blender/` (Blender's Python cannot import `studio`):

| Module | Role |
| --- | --- |
| `vs_blender/job.py`, `camera.py`, `relight.py`, `io_utils.py` | render / build jobs sent by `studio.render.blender.BlenderEngine` |
| `vs_blender/toolkit/` | procedural library used by the scene build scripts (this document) |

Tested with Blender 5.3.0 (Cycles CPU and EEVEE, `BLENDER_EEVEE`; written against the 5.2 LTS APIs). Set the
executable in `config/local.yaml` (`render.blender.executable`).

## Writing a scene build script

Each Blender scene has a `build.py` next to its `scene.json` (`"blender": {"build": "build.py", "blend":
"scene.blend", "loop_frames": 250, "fps": 25, ...}`). It recreates `scene.blend` from code, so scenes stay
reproducible and reviewable. It runs inside Blender with `blender/` on `sys.path`, either through
`vs_blender/job.py` (build mode; the job saves the .blend) or by hand:

```
blender -b --factory-startup --python-exit-code 1 --python scenes/<id>/build.py -- --config cfg.json --out scenes/<id>/scene.blend
```

`cfg.json` is the studio configuration dumped to JSON (`Config.model_dump(mode="json")`, optionally wrapped as
`{"config": ..., "scene": <scene.json>, "loop_frames": ..., "fps": ...}`). Without it the toolkit falls back to
the reference-rig values (`scene_io.HAND_RUN_DEFAULTS`) and warns.

```python
import math
from vs_blender.toolkit import scene_io, sky, architecture as A, props as P, animation as AN, pixal3d

cfg, out = scene_io.load_build_args()
frame = scene_io.new_scene(cfg)               # metres, Standard view transform, frames 0..loop_frames-1
calm = AN.SeamBand.from_frame(frame)          # wedge of rays around the seam (animation.seam_calm_band_px)

sky.daylight_rig(frame, azimuth_deg=35, elevation_deg=30, temperature_k=5200)   # KEY_LIGHT, sky, clouds, fill
A.street(frame, start_y=-3.0)
A.facade(frame, location=(-3.4, 8.0, None), rotation_z=math.pi / 2, shutters="mixed", seed=1)    # faces +x
A.facade(frame, location=(3.4, 7.0, None), rotation_z=-math.pi / 2, seed=2,
         colors={"timber": "#4f8a5e", "shutters": "#4f8a5e"})                                     # faces -x
A.facade(frame, location=(0.0, 22.0, None), seed=3)                                              # faces the camera
P.bunting((-3.3, 6.0, 3.2), (3.3, 7.0, 3.3), mask=calm)
P.lantern((2.6, 5.0, 2.8), mask=calm)
pixal3d.import_glb("models/bench.glb", 0.9, (1.5, 4.0, frame.floor_z), (0, 0, math.radians(-20)))

if out:
    scene_io.save_blend(out)
```

Check it quickly with `scene_io.render_preview("preview.png")` (assumed camera, portrait),
`checks.luminance_report(path)`, `checks.state_closure()` and `checks.render_loop_closure(folder)`.

## Conventions

- **Axes**: Blender world `(x, y, z) = (X_tv, -Z_tv, Y_tv)`, metres. The panel is the plane `y = 0`, the backdrop
  is at `y > 0`, the camera at `y < 0`, the floor at `z = frame.floor_z = -(active_bottom_height + h/2)`.
  `frame.camera_center` is the assumed camera centre (setup assumptions); `frame.seam_edge()` the panel's top edge.
- **Builders** (`architecture`: `arena_tiers`, `facade`, `street`, `hemicycle`, `tribune`, `room_shell`; `props`:
  `bunting`, `flag`, `banner`, `lantern`, `string_lights`, `potted_plant`, `tree`, `chair`, `music_stand`, `drum`,
  `brass`, `birds`) return a root Empty; `location` / `rotation_z` place it. Facades face `-y` before rotation;
  arcs (arena, hemicycle) use theta = 0 towards `+y`, positive towards `+x`. Colours are encoded sRGB hex
  (`colors={...}`); any material can be replaced (`mats={...}`).
- **Materials** (`materials`): plaster, stone, sandstone, brick, roof_tiles, painted_wood, oiled_wood (optional
  floor planks), fabric / velvet, painted_metal, cobblestones, sand, foliage (leaf cards), glass, emissive, flat.
  Object coordinates in metres, deterministic `seed`. Every reachable base colour is a convex mix of the palette
  stored on the material (`vs_palette`), each lifted to `L* >= scenes.min_lstar`: no dark albedo by construction.
- **No large dark areas**: aim for L* >= 45 on large surfaces (the panel reflects the room in dark areas). Shaded
  sides of saturated colours (reds, greens) can still fall below 30: keep a fill light opposite the key
  (`sky.fill_light`, included in `daylight_rig`) and check renders with `checks.luminance_report`.
- **No coplanar overlapping faces**: two surfaces in the same plane (a street slab on a sand disk, two boxes
  sharing a face) render black in shadowed areas. Leave a millimetre or end one surface behind the other.
- **Matte, believable scale, no people**: instruments and chairs are silhouettes without musicians.

## Periodic animation rules

- Every motion has the loop period `loop_frames` (N): whole numbers of cycles per loop (`animation.cycles_per_loop`,
  `periodic_sines`) or noise sampled on a circle in time (`animation.periodic_noise`). Frame N equals frame 0.
- Motion is **baked to keyframes** at frames 0..N (key N = key 0, linear, Cycles F-modifier): no Python drivers, so
  the .blend animates identically in the render process (auto-exec off). Use `animation.bake(id, path, fn)` for
  anything custom.
- Helpers: `wind_shape_keys` (travelling waves as pairs of shape keys in quadrature: flags, bunting, foliage),
  `flap_shape_key`, `sway_rotation` (rigid pendulum / sway), `light_flicker` (lamp energy and emission strength),
  `loop_path` (closed flight paths), `sky.clouds` (cross-faded drift: field(t) = (1 - t/N) A(q + vt) + (t/N)
  A(q + v(t - N)); keep the drift per loop <= 0.25 cloud size).
- Slow ambient motion only: flags, bunting, foliage, clouds, light flicker, distant birds. Cycles renders use a
  static seed (`use_animated_seed = False`) so noise does not flicker between frames.

## Seam calm band

Near the seam (the panel's top edge seen from the camera) image motion and light changes must stay tiny
(`animation.seam_max_motion_px_per_frame`, `seam_max_luma_change_per_frame`, checked by
`studio.render.loops.check_seam_motion`). Every animation helper takes `mask=`: a function of a world point
returning a factor in [0, 1] (0 = frozen) applied to its amplitude (per vertex for shape keys).

- `AN.SeamBand.from_frame(frame)`: the wedge of rays from the camera centre within `seam_calm_band_px` of the
  plane through the camera centre and the seam line, fading to full motion at `falloff` (3) times that angle;
  `direction_factor(d)` does the same for sky directions (clouds are static there).
- `AN.BoxMask(lo, hi, falloff_m)`, a tuple `(lo, hi[, falloff])`, a dict `{"min", "max", "falloff"}`, any
  callable, or a list of them (minimum).

The band is built from the assumed camera pose; keep moving things clearly away from it rather than relying on
the fade.

## Relight rig (ARCHITECTURE.md §13)

`vs_blender/relight.py` changes the backdrop light after the room measurement. The toolkit authors:

- `KEY_LIGHT`: one SUN lamp (`sky.key_light`), local +Z towards the light, custom properties
  `authored_strength` (object and data), `authored_direction_tv` (TV frame, towards the light),
  `authored_temperature_k`, `authored_color`. Energy = `authored_strength × blackbody gain` with a max-normalised
  blackbody colour, the relight's own formula, so applying the authored parameters changes nothing. Never animate
  it.
- World: Background node `WORLD_BACKGROUND`, world custom properties `authored_strength`, `authored_color`
  (linear); sky gradient / physical sky / clouds upstream of it. Never animate its strength.
- Fill / bounce / interior lamps: `relight_role = "ambient"` and `authored_strength` (they should follow the
  ambient multiplier).
- `scene.json` → `"relight": {"key_light": "KEY_LIGHT", "world": true, "azimuth_range_deg": [...], ...}`.

## Pixal3D props

`pixal3d.import_glb(path, target_height_m, location, rotation, decimate_ratio=None, *, name=None, coll=None,
min_lstar=None, max_metallic=0.2, min_roughness=0.5, straighten=True, ...)` imports a `.glb` (glTF Y-up
→ Blender Z-up: the same rotation as TV → Blender, a model facing glTF +Z faces the camera), bakes its transforms
(object scale 1), scales it to the target height with its bottom centre at `location`, optionally decimates it,
and fixes its materials (base colour lifted to L* >= `min_lstar`, default `scenes.min_lstar` = 30, metallic <= 0.2, roughness >= 0.5, no emission). A
missing file gives a light box / cylinder of the same height (`vs_fallback = True`), so scenes build before their
props are generated (`scenes/pixal3d_props.py`; never start a generation unasked).

`straighten=True` (default) first turns the model about the vertical axis so that its footprint is square to the
axes, longest side along X (`footprint_yaw`, minimum-area rectangle; the yaw is stored in `vs_straighten_yaw`):
a single-view Pixal3D model keeps the pose of its source photo, usually a three-quarter view. Front and back stay
ambiguous (pass `rotation`). Pass `straighten=False` for a model generated from a straight front view (multi-view
generation) or whose footprint is deeper than wide, which would be turned 90 degrees.

Single-view generations can invent hidden geometry (a stalk behind a flat panel, a second copy of a gate behind
the first) or keep the photo's tilt; check `apercu.png` and fix the model before using it (cut to a slab around
the front plane, rotate back to plumb), and note the fix next to the model.

## Tests

`tests/test_blender_toolkit.py` runs Blender headless (skipped when it is missing): one build process with every
builder family, then a second process that reopens the saved .blend without the toolkit; it checks the loop
closure (state and a Cycles render: frame N = frame 0), the relight properties, material palettes, the seam
masks, the hex → PNG colour path and a glb round trip.
