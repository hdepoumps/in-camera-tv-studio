# fanfa-arena-balcony — notes

Status: **draft** (procedural toolkit geometry with four Pixal3D props: railing ornament, lantern, drape, barrier gate). Blender scene: `build.py` →
`scene.blend`; gallery mockup: the three.js fields of `scene.json`; previews: `preview.png` (camera view,
1080 × 1920, draft preset, frame 0, no overlay) and `tv_preview.png` (TV image, downscaled to 1920 × 1080).

## What it shows

A festival day, seen from a balcony box at the top of the stands of a south-west France bullring. It is
inspired by the Plumaçon arenas of Mont-de-Marsan but is not a replica.

- **Near layer** (1 m behind the panel):
  - a cream wrought-iron railing with scroll panels, gold finials and a terracotta tile floor;
  - a red and gold festival drape hung over the left part of the railing;
  - a gilded post lantern right of the head.
- **Overhead**: three strings of red / cream / gold / white pennants (0.6, 2.3 and 6 m behind the panel). They fill
  the top ~11 % of the frame.
- **Mid and far layer**: a 50 m sand ring with painted circles, 34 m from the camera to the ring centre. Across it:
  - the far side of the ring, 59–74 m away: the red barrier with its gold rail and a double gate, the callejón wall
    with small banners, 12 light-ochre tiers with aisle stairs, and festive banners hanging from the gallery parapet;
  - above them, a white arcaded gallery under a terracotta roof, with flags on tall masts.
- **Background**: plane trees (80–110 m), the town's rooftops peeking above the arena roof (120–150 m), a sunny
  physical sky with soft clouds, and a few distant birds.
- **No people**: the stands are empty and dressed with banners.

### Composition

All elevations are seen from the assumed eye (`setup_assumptions`; the camera is 7 m above the sand):

| Element | Elevation |
| --- | --- |
| Seam (top edge of the TV) | +7.6° (row ≈ 532) |
| Head top | +6.3° |
| Far roof ridge | +4.1° |
| Gallery band | +3.2° to +0.2° |
| Tiers | +0.2° to −4.8° |
| Far barrier | −5.5° |
| Railing top | −2.6° (shoulder line) |

- The head sits in front of the arcade and the roof.
- The caption area above the head and the whole seam band are plain sky (mockup checker: head-zone L* std 7.4,
  seam ΔL* p95 2.9).
- Only static, thin flag masts and the tree crowns cross the seam, both near the image edges.
- Above the seam the extension continues with sky, the masts and their flags, the tree crowns at the edges, the
  pennants and the birds.

### Life

The loop is 250 frames at 25 fps, and every motion is exactly periodic (key 250 = key 0). The following move:

- the pennants (2.5 s travelling wave);
- the banners (breathing); the Pixal3D drape is static (the procedural stand-in breathes);
- the flags (1.6 s);
- the plane trees (sway and leaf flutter);
- the clouds (cross-faded drift of 0.1 cloud size per loop);
- the birds (closed flight paths);
- a faint flicker of the lantern glass on the procedural stand-in only (the Pixal3D lantern is static).

Everything uses the toolkit's `SeamBand` mask:

- the clouds are static in the band;
- the moving objects are kept above about +11° (pennants, flags, birds) or below about +4° (banners);
- the tree crowns that cross the band are frozen there.

### Light

| Light | Setup |
| --- | --- |
| `KEY_LIGHT` | Sun at azimuth −35°, elevation 38°, 5200 K, strength 1.7 (never animated) |
| Sky | Physical sky mixed over a light gradient, world strength 0.85 |
| `SKY_FILL` | Shadowless sun from the opposite side (az +40°, el 50°), ambient role |
| `SAND_BOUNCE` | Warm shadowless sun from below (az 0°, el −12°), ambient role |

- The two shadowless suns stand in for the sky and the sunlit sand. An area fill near the camera would not reach
  60–70 m.
- `KEY_LIGHT` is relit within azimuth −70..70°, elevation 15..60° and 3800..5800 K (`scene.json` →
  `blender.relight`).

## Checks (assumed pose)

| Check | Result |
| --- | --- |
| Draft render, camera view | mean L* 79.7, p01 52.3, 0.0 % below L* 30 |
| Draft render, TV image | mean L* 75.9, p01 51.6, 0.0 % below L* 30 |
| Cycles `final` frame (scale 0.5) | camera 0.007 %, TV 0.04 % below L* 30 (the inner shade of the tree crowns; it was 0.4 % before the crowns were thinned and lightened) |
| Seam band, preview preset, whole loop (250 pairs, wrap included) | max motion 0.035 px/frame (threshold 0.5), max mean \|ΔY\| 6.0e-5/frame (threshold 0.004) |
| Loop wrap, preview preset | step 249 → 0: mean \|ΔY\| 6.0e-4, the median step is 6.4e-4 |
| Relight at the range corners (preview preset) | az +70° / el 15° / 3800 K, az −70° / el 60° / 5800 K, and key ×0.7 with ambient ×0.6: camera mean L* 74.5 / 76.6 / 67.8, 0 % below L* 30 in both views |
| Loop closure, preview preset | frame 250 vs frame 0: mean \|ΔY\| 7.5e-5, "identical" mode OK; median step between frames 5.6e-4 |
| Loop closure, state (`checks.state_closure`) | 0.0 difference on 211 animated channels |
| Material palettes | every palette L* ≥ 30; the lowest is the red fabric at 34.9 |

The mockup passes `scenes/check_scenes.py` with no error and no warning.

## Timings

Measured on the AMD RX 9070 XT. Other agents may have been using the GPU at the same time.

The extended window is 3880 × 3305 px at scale 1: the active area plus 926 rows above the panel.

| Preset | Settings | Seconds per frame | Full loop (250 frames) |
| --- | --- | --- | --- |
| `preview` | EEVEE, 8 samples, scale 0.25, 970 × 826 | 0.44–0.66 (first frames 1.8–8.5 s while the shaders compile) | ≈ 2–3 min |
| `draft` | EEVEE, 32 samples, scale 1.0 | 3.8 (5.2 for the first two frames) | ≈ 16 min |
| `final` | Cycles HIP, 256 samples, denoised, scale 1.0 | 110–125 (one frame at scale 0.5 took 105 s; that run overlapped other GPU work) | ≈ 8 h: more than `render.blender.timeout_s` (7200 s) for one job |

Building the scene takes about 2 s of Python inside Blender, plus Blender start-up.

Cycles renders look better than EEVEE ones: its global illumination warms the gallery with the sand bounce, which
EEVEE's fast GI renders greyer.

## Missing for photorealism

- **Pixal3D props**: the four slots are generated (table below); the procedural stand-ins only remain as the
  fallback when a model is missing.
- **Stands**:
  - real seat geometry: seat lips, numbered sections, vomitories, handrails on the aisles;
  - weathering and stains on the tiers;
  - a balustrade with turned balusters on the gallery instead of the plain parapet;
  - wooden ceiling beams and wall lanterns inside the gallery;
  - a more varied roof edge (gutters, ridge tiles).
- **Sand**: rake marks, footprints from the morning, the painted lines slightly irregular.
- **Materials**: scanned PBR textures (lime plaster, sandstone, terracotta tiles) instead of procedural noise, and
  micro-detail on the iron.
- **Vegetation**: plane trees with real branching and alpha-textured leaf clusters (the crowns are leaf cards now),
  shrubs at the foot of the walls.
- **Town**: real facades and Roman-tile roofs with chimneys and antennas, a bell tower for a landmark. These are
  generic blocks now.
- **Atmosphere**: aerial perspective (light haze that grows with the 60–150 m distances) and a slightly softer sun
  disc in the sky texture.
- **Cloth**: a baked, cross-faded cloth simulation for the flags (shape-key waves today) and for the Pixal3D drape,
  which is static.
- **Final quality**: the Cycles `final` preset, exposure checked on the real TV LUT.

## Pixal3D props

These are the gltf slots of `scene.json`. Each has a brief, `target_height_m` and a fallback. `build.py` imports
`models/<id>.glb` when the slot's `src` is set, and otherwise builds the procedural stand-in.

| Slot | Target height | Where | Brief (short) |
| --- | --- | --- | --- |
| `railing-ornament` | 0.5 m | three scroll panels in the railing | wrought-iron rosette ring with four C-scrolls and gold balls, cream paint, flat panel |
| `lantern` | 0.45 m with its own pedestal (`LANTERN_MODEL_H`; the procedural stand-in is 0.36 m; 0.60 m put the finial into the seam band) | post lantern on the railing, right of the head | gilded iron post lantern, hexagonal frosted glass body, pointed cap with ball finial |
| `banner` | 0.66 m (static model, no shadow casting, albedo floor L* 45 so that its deep folds stay light on the TV) | drape over the left part of the railing | red cloth with a wide gold border and fringe, soft folds |
| `barrier-door` | 1.4 m | double gate in the far barrier (θ = −16°) | two red plank leaves with gold frames and iron hinges |

`lantern` and `banner` matter most: they are close to the camera and in the frame. The gate is about 57 m away,
mostly hidden by the presenter's shoulders, and seen mainly on the TV.

Other useful generations, not yet slots:

- small iron wall lanterns for the gallery columns;
- a bell tower for the town skyline;
- potted geraniums for the balcony corners.

Never start a generation without asking (`scenes/pixal3d_props.py`).

## Implementation notes

- **Clean save**: `build.py --out` saves with `bpy.data.libraries.write` (the scene and its dependencies).
  `wm.save_as_mainfile` writes file-browser state that contains the user's home folder, and this file is public.
  Blender prints "Library file, loading empty scene" when it opens the file, but the file's only scene is the
  active one and renders identically.
- **Relight tint**: `vs_blender/relight.apply_world` fails on Blender 5.3: it addresses the sockets of a new Mix
  node as `"Factor_Float"` / `"A_Color"` / `"B_Color"`. So `build.py` inserts its own `VS_AMBIENT_TINT` group node,
  whose sockets carry those names, between the sky and the world Background.
- **Ambient lamps**: `relight.py` currently scales only `KEY_LIGHT` and the world. `SKY_FILL` and `SAND_BOUNCE`
  carry `relight_role = "ambient"` but are not yet multiplied by `ambient_intensity`. The sky texture's sun
  direction also stays at its authored direction.

## Rebuild and render

```
blender -b --factory-startup --python-exit-code 1 --python scenes/fanfa-arena-balcony/build.py -- \
    --out scenes/fanfa-arena-balcony/scene.blend [--preview quick.png] [--report report.json]
```

`studio.render.blender.BlenderEngine` builds `scene.blend` itself when it is missing.

- The build always reads the sibling `scene.json` (`loop_frames`, `fps`).
- It refuses to build a scene whose loop length does not match.
- Without a `--config` it uses the toolkit's hand-run reference-rig values, as the engine's build job passes no
  configuration.

Model fixes made outside the generator (files in `../modeles-3d/modeles/<name>/`, with a note there): the single-view
generations of the railing ornament (a long invented stalk behind the rosette) and of the barrier gate (a second
gate behind the first, joined by a strip of ground) were cut to a thin slab around their front plane.
