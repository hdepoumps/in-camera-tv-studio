# `cartes-hemicycle-gallery` — Hemicycle from the gallery

Status: **draft**: procedural toolkit architecture with three Pixal3D props (seat, pendant lamp, gallery parapet).

| File | Role |
| --- | --- |
| `scene.json` | gallery mockup (three.js primitives, 35 objects / 37 primitives) and the `blender` section |
| `build.py` | recreates `scene.blend` inside Blender (toolkit `blender/vs_blender/toolkit`) |
| `scene.blend` | built file (built with `load_config(use_local=False)`) |
| `preview.png` | camera view 1080 × 1920 rendered by `BlenderEngine` (Cycles `final` preset, window scale 0.6), pinhole, no blur |
| `tv_preview.png` | TV view of the same render, downscaled to 1920 × 1080 |

## Idea

Cartes sur Table, neutral political information. An "impossible" seat for a short video: the presenter sits in a
gallery of an empty parliament chamber. Generic hemicycle inspired by a national assembly, not a replica: about 30 m
wide (11 rows, radius 4 to 15 m, 0.45 m rise), light oak desks, light terracotta-rose velvet seats (no dark red),
lavender aisle carpets, cream stone and plaster, a colonnade in the upper gallery, a glowing glass roof (laylight)
with a light iron frame. No people, no flags, no emblems, no text.

## Viewpoint (why the rostrum side)

The camera looks horizontally with a narrow field (±9.6° wide, ±16.7° high; the table hides everything below about
−13°). From a public gallery at the back of the arc, the tiers and the rostrum all lie more than 20° below the
horizon: the frame would only show the far wall. So the presenter's gallery is on the **rostrum side** (above and
behind the president's desk, which is below the frame), and the tiers **rise in front** towards the opposite public
gallery — the classic view of a hemicycle, with the horizon at lens height.

Layout (Blender axes, metres): hemicycle centre at y = 3, its floor 3.6 m below the presenter's gallery
(z = −4.6); opposite gallery floor at z = 2.45, its parapet about 21 m from the camera; wall top / ceiling ring at
z = 5.6; glass roof radius 16 m.

Composition at the assumed pose (camera 1.15 m high, 2.35 m from the panel):

- near layer: the presenter's own gallery parapet (cream stone, lavender velvet rail), top at about −6.5°;
- far layer: seven rows of desks and seats (−6° to +3.5°), wood panelling under the opposite gallery;
- **seam (+7.6°, row 532)**: on the plain cream parapet of the opposite gallery (fascia + parapet + coping span
  z 2.20 – 3.55 at 21 m, i.e. about ±0.65 m around the seam ray); the seam band holds no edge, no motion;
- head top at row 607 (about 32 % from the top), seam at 28 %: the head and shoulders stand against the parapet
  and the top rows (caption area L* std ≈ 10.7);
- extension: coping, colonnade with lavender drapes, entablature, then the glass roof with its frame and two
  opaline pendant lamps (well above the seam band, off the caption axis).

**Pose sensitivity**: the seam point is 21 m away, so it moves about 7.8 times the camera height change: the
parapet keeps the seam for about ±4 cm of camera height (the band of ±60 px needs about ±0.39 m of the ±0.65 m).
With a different rig height, move `Z_GALLERY` (build.py) and the mockup together.

## Light and relighting

- `KEY_LIGHT`: sun through the glass roof, azimuth −30° (from the upper left, camera side), elevation 50°,
  5200 K, strength 2.2, soft (6° disc: light diffused by the roof). Ring light on the left. The roof, its frame,
  the lamps and the dust do not cast shadows (calm light on the tiers and the seam).
- World: plain sky colour (strength 0.5) seen through the roof; the closed chamber never shows the world to the
  camera. A plain colour also keeps `vs_blender.relight` on its working path (see contract gaps).
- Glowing roof: emission seen by the camera only (not by diffuse / glossy rays), so the daylight is carried by the
  relightable world, the sun and the toolkit's skylight area lamp (`relight_role = "ambient"`), not counted twice.
- Interior fills: concealed strips under the opposite gallery and in the upper gallery (`ambient`).
- `blender.relight`: azimuth −60° to 60°, elevation 30° to 75°, 4300 – 6200 K. Checked renders (Cycles, small):
  key off, key ×2, ambient 0 / ×2, (60°, 30°, 4300 K), (−60°, 75°, 6200 K): camera mean L* 57 – 81, at most
  0.04 % of the image below L* 30, seam ΔL* ≤ 3.5.

## Life (seamless loop: 250 frames, 25 fps, frame 250 = frame 0)

- Daylight: the roof glow and a small daylight lamp (`DAYLIGHT_DRIFT`, `relight_role = "fixed"`) breathe together,
  ±4 % (one smooth noise sampled on a circle in time). KEY_LIGHT and the world strength are never animated.
- Two pendant lamps: flicker ±3 % (lamp energy and globe emission), sway 0.25°.
- Lavender drapes of the upper gallery stirred by a draft (3 cm travelling waves, top edge fixed).
- 30 dust motes drifting slowly between the galleries (1 to 7 m behind the panel), none in the seam band.

Measured (EEVEE, window scale 0.5): frame 250 vs frame 0 max difference 0.00096 (window, 16-bit); seam band motion
≤ 0.002 px / frame and luminance change ≤ 0.00006 / frame (limits 0.5 px and 0.004), wrap pair included;
`checks.state_closure` exact (126 animated channels).

## Timings (AMD RX 9070 XT, Blender 5.3)

| Step | Time |
| --- | --- |
| build (`build.py`) | about 1.3 s (plus Blender start-up) |
| `draft` (EEVEE 32, full window 3880 × 3305) | 4 – 15 s per frame (first frame compiles shaders) |
| `preview` (EEVEE 8, scale 0.25) | about 2 s per frame |
| `final` (Cycles 256 + denoise, HIP) | 35 s at scale 0.25, 80 – 115 s at scale 0.6; 334 s at full scale |

A full loop with the `final` preset at full scale would take about 23 h (250 × 334 s): too long for a
pre-shoot preparation. Options: `draft` (EEVEE, about 30 – 60 min for the loop), or a lighter Cycles preset
(64 samples + denoise, roughly a quarter of the time); the near field is static except the dust, so most of the
picture could also be rendered once and only the moving parts composited (not implemented).

## Photorealism gaps (honest list)

- The seats are a Pixal3D armchair (multi-view generation) instanced at every place; the desks are still the
  toolkit's curved panels with a flat top and the rows plain steps: no microphones, no voting consoles, no carpet
  pattern, no mouldings on the panelling.
- Materials are procedural (wood grain, plaster, stone, velvet sheen) with light colours by construction; no
  texture maps, no wear, no fabric pile. Everything reads as clean and slightly toy-like at full resolution.
- The roof is a glowing panel with a light iron frame, not real glass with the sky behind; the colonnade has plain
  capitals; the coffered ceiling ring is flat.
- Lighting is soft and front-lit (by design: no dark areas for the TV), so contrast and depth cues are weaker than
  in a real chamber; the upper gallery back wall stays a little grey (L* ≈ 60).
- The presenter's parapet is close to the panel (0.45 m) and large in the TV view (its lower 40 %), mostly hidden by
  the table and the presenter on camera.
- EEVEE drafts use screen-space ray tracing: slightly flatter than Cycles in the recesses.

## Pixal3D props

Slots in `scene.json` (briefs there; `src` set by `scenes/pixal3d_props.py`, then `build.py` uses the model):

| Slot | Target height | Use in `build.py` |
| --- | --- | --- |
| `seat` | 1.10 m | replaces the toolkit seats (the toolkit desks stay): one shared-mesh instance per place, on the toolkit's seat grid with the desk-in-front rule of `_remove_orphan_seats` (applied in `_seat_instances`), facing the rostrum; imported without `straighten` (the model comes from a straight front view), narrowed to 0.62 m (seat pitch), matte (roughness 0.85), no shadow casting and albedo floor L* 50 (the backrest fold went below L* 30 on the TV). Generated with the multi-view workflow of `../modeles-3d` (front by Flux, side and back views by Qwen, checked), not by `pixal3d_props.py` |
| `pendant-lamp` | 2.35 m (the Blender height follows the hook under the roof, about 2.37 m) | replaces the procedural lamp bodies (no shadows, same flicker and sway); an emissive shell fitted on the model's globe gives back the glow that the matte import removes |
| `gallery-railing` | 0.81 m | levelled along its length (the model came out about 1° off), one module centred on the camera axis, stretched along x to `RAILING_MODEL_SPAN` (3.2 m, beyond what both views see); the procedural parapet continues on both sides |

Model fixes made outside the generator (files in `../modeles-3d/modeles/<name>/`, with a note there): the pendant
lamp came out tilted by 19.7° as a whole and was rotated back (plumb); the seat texture had green and near-black
patches, recoloured to the velvet hue.

Not a slot (never in the frame from this viewpoint, so the checker would flag it): an optional
`models/rostrum.glb` (height 1.9 m) replaces the toolkit rostrum. Brief: "Speaker's rostrum of a parliament
chamber: panelled light-oak lectern on a low platform in front of a raised presidential desk, cream stone base, no
emblem, no text; single object, whole in the frame, plain neutral background, flat lighting, three-quarter view,
light matte colours."

## Toolkit notes (worked around in build.py)

- `architecture.hemicycle` caps the glass roof with an opaque glowing disc that blocks the sun: removed, and the roof
  glass / mullions get `visible_shadow = False`.
- It cuts desks and seats at the aisles with the same linear margin at different radii, leaving a seat beside each
  desk-run end: those seats are removed (`_remove_orphan_seats`).
- It hangs small balusters under the gallery slab edge, just below the seam band: removed.

Known gap: the three.js gallery mockup loads the generated models as they are (no straightening, stretching or
seat grid), so with the models present its seat and parapet do not match the Blender layout; the Blender previews
are the reference.
