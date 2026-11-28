# Scene format (`scenes/<id>/scene.json`)

A scene is the virtual backdrop shown on the TV **and** rendered above it as the set extension. Both views are
rendered by the same engine (`web/src/shared/scene.ts`) from the same file, so the seam can be invisible.
The TypeScript types are in `web/src/shared/scene-types.ts` (the reference: this document explains them).
Run `scenes/check_scenes.py` after every change.

## Frame and units

- **TV frame** (ARCHITECTURE.md §1): metres, origin at the **centre of the TV active area**, X to the right (as seen
  from the camera), Y up, Z out of the screen towards the camera. Right-handed.
- The panel is the plane Z = 0. **Everything in a scene is behind it: Z ≤ 0** (the checker rejects anything in front).
- Reference rig (`config/studio.yaml`): active area 1.660 × 0.934 m, its bottom 0.53 m above the floor, so the
  **floor is at Y = −0.997** and the top edge of the screen (the **seam**) at Y = +0.467. The camera sits about
  1.15 m above the floor (Y ≈ +0.153) and D ≈ 2.35 m from the screen (presenter 2.0 m from the camera, 0.35 m from
  the screen). At the panel plane the camera sees about 0.79 × 1.41 m: nothing beside the TV, but **≈ 0.4 m above
  it** (more at depth: about +1.9 m at Z = −3.3 m, +3.9 m at Z = −10 m).
- Angles in degrees, Euler order XYZ (three.js), applied as R = Rx · Ry · Rz.
- Colours: **encoded sRGB hex** `"#rrggbb"`.

## Top-level fields

| Field | Type | Meaning |
| --- | --- | --- |
| `version` | `1` | Format version. |
| `id` | string | kebab-case, equal to the folder name; prefixed by the brand (`cartes-`, `fanfa-`). |
| `name` | string | English name (UI key). |
| `brand` | `"cartes"`, `"fanfa"`, `"neutral"` | Groups the gallery list. |
| `description` | string | English, one sentence. |
| `translations` | `{"fr": {"name", "description"}}` | UI translations of name and description (the gallery shows them with the FR switch). |
| `palette` | `{name: hex}` | The colours the scene is built from (shown with their L* in the gallery; checked like surfaces, as warnings). |
| `background` | object | What rays that hit nothing see (sky, far wall). See below. |
| `lights` | list | Baked lighting of the backdrop. See below. |
| `key_light` | object | Where the backdrop's main light comes **from**: places the ring light on set. |
| `objects` | list | Primitives, gltf slots and groups. |
| `constraints` | `{"min_lstar": number}` | Optional, raises the L* threshold of this scene above `scenes.min_lstar`. Every scene here uses 35. |
| `notes` | list of strings | Design notes (English). |

### `background`

- `{"type": "color", "top": hex}`: flat colour.
- `{"type": "gradient", "top": hex, "bottom": hex}`: a function of the **ray direction**, identical in the TV view and
  the camera view (so it is seamless by construction): with `elevation = asin(d_y)` of the unit ray in the TV frame,
  `s = clamp((elevation_deg + 30) / 60, 0, 1)` and colour = `mix(bottom, top, s)` interpolated in **encoded sRGB**.
  Depth = `render.infinite_depth_m`. Below −30° the colour is `bottom`, above +30° it is `top`.

### `lights`

Physical three.js lights (r155+ conventions, no shadows):

| `type` | Fields |
| --- | --- |
| `ambient` | `color`, `intensity` |
| `hemisphere` | `color` (sky), `ground_color`, `intensity` |
| `directional` | `color`, `intensity`, `direction`: the direction the light **travels towards** (e.g. `[0.5, -0.5, -0.71]` = from the upper left front) |
| `point` | `color`, `intensity`, `position`, optional `range` |

A lit matte surface comes out roughly as `albedo · E / π` (E = sum of the irradiances), so with the usual pair
(hemisphere ≈ 1.8 + directional ≈ 1.4) a front-facing surface keeps about 70 to 80 % of its linear albedo.

### `key_light`

`{"direction": [x, y, z], "color_temperature_k": K, "description": "..."}`.
`direction` is a **unit vector pointing towards the source** (the opposite of a directional light's `direction`).
X < 0 means the light comes from the left as seen from the camera: the ring light goes on the **left**. It must agree
with the strongest directional light (checked within 30°). Colour temperature between 3200 and 5600 K.

## Objects

Common fields: `id` (unique in the scene, including group children and fallbacks), `type`, optional `name`
(English), `position` (object centre, metres), optional `rotation_deg`, optional `material`, optional `blur`
(false = always sharp, rare).

| `type` | Fields | Notes |
| --- | --- | --- |
| `box` | `size: [w, h, d]` | Along X, Y, Z before rotation. |
| `plane` | `size: [w, h]` | Normal +Z before rotation; rendered double-sided. Floor: `rotation_deg: [-90, 0, 0]`. |
| `cylinder` | `radius` (bottom), optional `radius_top`, `height`, optional `segments` | Along Y. `radius_top: 0` = cone; `segments: 3` + `radius: 0` = a triangular pennant. A disc: height 0.01 and `rotation_deg: [90, 0, 0]`. |
| `sphere` | `radius` | |
| `image` | `src` (relative to the scene folder), `size: [w, h]` | sRGB image on a plane. |
| `text` | `text`, `letter_height` (m), optional `font`, `weight`, `color`, optional `background` | Use only for brand names; no political or editorial wording. |
| `gltf` | `src`, `fallback`, optional `target_height_m`, `scale`, `pixal3d` | A slot for a future Pixal3D model, see below. |
| `group` | `children` | Children are in the group's local frame. |

### `material`

`color` (hex, required), `lit` (default true; false = the colour is shown as is, "baked", e.g. a bright window or
sky panel), `roughness` (default 0.9, matte), `metalness` (default 0), `emissive` + `emissive_intensity` (lamps),
`texture` (sRGB image relative to the scene folder) + `repeat`, `opacity` (avoid: the checker treats every surface
as opaque). Keep everything **matte** (roughness ≥ 0.8, metalness 0): the panel shows the backdrop, it must not
look glossy.

### `gltf` slots (Pixal3D)

```json
{
  "id": "globe", "type": "gltf", "name": "antique globe", "position": [-0.74, 0.453, -3.09],
  "src": null, "target_height_m": 0.4,
  "fallback": [ {"id": "globe-sphere", "type": "sphere", "position": [0, 0.05, 0], "radius": 0.13, "material": {"color": "#ece2cc"}} ],
  "pixal3d": {"brief": "Antique desk globe ...; single object, whole in the frame, ...", "faces": 150000, "texture": 4096}
}
```

- `src`: `.glb` path relative to the scene folder (`models/<object>.glb`), or `null` until the model exists.
- `fallback`: one primitive or a list, **in the slot's local frame** (they move with `position` / `rotation_deg` and
  are not rescaled). Shown while `src` is null or unreadable; it is also what the checker ray-casts.
- `target_height_m`: the model is rescaled to this height (takes precedence over `scale`) and the centre of its
  bounding box is placed at `position`.
- `pixal3d.brief`: the source image to make: **a single object, whole in the frame, plain neutral background, flat
  lighting, three-quarter view**, light and matte colours. `faces` (150 000 is plenty for a blurred prop),
  `texture` (default 4096) and `resolution` (default 1536) are passed to the generator.
- `scenes/pixal3d_props.py` lists the slots into `scenes/props_to_generate.md` and, on request, generates one model and
  sets `src`.

## `blender` (animated Blender backdrops, optional)

With this section the studio renders the scene with Blender as a seamless loop (ARCHITECTURE.md §11-12); the fields
above stay for the gallery mockup and the live previews. Typed as `BlenderSection` in `web/src/shared/scene-types.ts`.

| Field | Meaning |
| --- | --- |
| `blend` | `.blend` file relative to the scene folder (built by `build` when missing). Never commit `.blend1` files. |
| `build` | script run inside Blender (with `blender/` on `sys.path`) that recreates the `.blend` from the toolkit. The build job carries the studio configuration (`config`), read by `vs_blender.toolkit.scene_io.load_build_args`. |
| `loop_frames`, `fps` | seamless loop length (1 = static backdrop) and frame rate. Loop index i = Blender frame `frame_start + i`; frame `frame_start + loop_frames` must equal frame `frame_start`. |
| `relight` | `key_light` (name of the sun lamp, not animated), `world` (ambient adjustable), optional `azimuth_range_deg`, `elevation_range_deg`, `color_temperature_range_k`, `intensity_range` (multiplier range, default [0.5, 2.0]); a missing range is unconstrained. |
| `preview` | camera-view preview rendered by Blender at the assumed pose of `setup_assumptions` (full camera frame, any resolution with the same framing): the gallery draws its overlays on it. |
| `status` | `blockout`, `draft` or `final`. |
| `test_points`, `test_planes`, `world` | test-only inline objects (emissive spheres and planes, world colour); a scene without `.blend` or `build` but with them is rendered from an empty scene. |

## Backdrop rules (checked by `scenes/check_scenes.py`)

The TV reflects the room in its dark areas, so a backdrop must stay **matte, mid to light and warm**:

- every surface colour, text background and background colour has **L* ≥ the scene threshold**
  (`max(scenes.min_lstar, constraints.min_lstar)`, i.e. 35 for the scenes here; aim for ≥ 45);
  palette entries and text letters below it are warnings (small details only);
- estimated rendered views (camera and TV): mean L* ≥ `scenes.min_mean_lstar` (error) and ≥ 55 (design target,
  warning); less than `scenes.max_dark_fraction` (1 %) of the image below `scenes.min_lstar`; no notable surface
  (≥ 0.5 % of a view) whose median rendered L* is below the scene threshold;
- **extension band**: every camera ray that passes above the TV must hit an object or a background that is light
  enough; content should reach at least 1 m above the top of the active area;
- **seam**: low contrast across the top edge of the TV (ΔL* ≤ 20 over ±30 px), preferably on a continuous surface;
- **captions**: the area around the head and shoulders (central half of the columns, from half way between the image
  top and the head top down to the shoulder line) stays calm (L* standard deviation ≤ 12): TikTok captions go there;
- **props in the frame**: each gltf slot's share of the camera frame and of the TV image is measured; a slot visible in
  neither view is a warning, a slot only on the TV (outside the ≈ 0.8 m of the TV width that the camera sees) is
  reported as low priority (it never reaches the video);
- the bottom of the screen is hidden by the table: put nothing important there;
- horizon at lens height, realistic scale, depth layers (near −0.3 to −1 m, mid −1 to −3 m, far −3 to −10 m) so that
  parallax and depth blur are believable;
- at most about 70 primitives per scene (fallbacks included).

The checker's extra thresholds (design mean, seam, captions, primitive budget, colour temperature, key light angle)
are defaults in `check_scenes.py` (`CHECK_DEFAULTS`); once `ScenesConfig` (`studio/contracts.py`) declares a field of
the same name, the value from `config/studio.yaml` takes precedence.

## Translations

`name` and `description` are English; their French versions go in `translations.fr`. Object names, notes and
Pixal3D briefs are working notes and stay English. Text drawn **inside** a scene is scene content, not UI: keep it to
brand names.
