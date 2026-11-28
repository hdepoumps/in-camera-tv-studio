# Scenes

Backdrop proposals for the "cards on the table" format: the presenter sits at a table facing the camera, the TV
behind them shows the backdrop rendered from the camera's viewpoint, and the part of the image above the TV is the
rendered **set extension**. These first proposals are deliberately simple (primitives only) so that they can be
judged before real 3D props are made with Pixal3D.

- Format: [`FORMAT.md`](FORMAT.md). Types: `web/src/shared/scene-types.ts`.
- Look at them: `cd web && npm run dev`, then open `/gallery.html` (camera view with the seam, the presenter and the
  table, TV view, luminance check, sliders for the presenter-to-screen gap and the camera height, EN / FR switch).
- Check them: `.venv\Scripts\python.exe scenes\check_scenes.py [ids] [--detail] [--preview DIR]` (structure,
  L* of every colour, estimated rendered luminance, extension band, seam, caption area; `--preview` writes estimated
  camera / TV view PNGs without a browser).
- Props to model: [`props_to_generate.md`](props_to_generate.md), written by `scenes\pixal3d_props.py`, which can
  also run one Pixal3D generation and wire the model in (`--generate SCENE/OBJECT --image PATH [--dry-run]`).

## Common rules

- **No large dark area.** The TV reflects the room in its blacks: every surface is at L* ≥ 35 (most are above 60),
  the estimated mean L* of the camera view is between 70 and 85, nothing notable goes below L* 30. The brand darks
  (Cartes violet #4b2a7f, ink #3a342a, Fanfa red #9b151e) are replaced by lighter siblings (#6d4ba3, #c84446) or kept
  out of the backdrop.
- **Real geometry.** TV frame in metres; floor at Y = −0.997; horizon at lens height (Y ≈ +0.153); depth layers near
  (−0.3 to −1 m), mid (−1 to −3 m) and far (−3 to −10 m).
- **Above the TV.** The camera sees ≈ 0.4 m above the screen at the panel plane and much more at depth: every scene
  has a believable continuation there (top of shelves, beams, upper tiers, pennants, tree crowns), and the seam falls
  on a low-contrast, continuous area (measured ΔL* across the seam ≈ 0 at the reference pose).
- **Captions.** The area around the head and shoulders, at the top centre of the screen, stays calm (the checker
  measures the L* spread there, from half way above the head down to the shoulder line).
- **Props in the frame.** The camera only sees about 0.8 m of the TV's width: a prop placed beside that is shown on the
  TV but never reaches the video. `props_to_generate.md` says which props are in the frame; generate those first.
- **Bottom of the screen.** Hidden by the table: nothing important there.
- **Light.** Baked, warm, matte; `key_light` says where it comes from, which is where the ring light goes.

Measurements below are the checker's estimates at the reference pose (camera 1.15 m high, presenter 2.0 m from the
camera and 0.35 m from the screen); the gallery's real renders agree within about 0.5 L*.

## Cartes sur Table (neutral political information)

Editorial constraints: neutral, no polemic, no real people, no party colours, no flags or symbols; "for" and
"against" always given equal weight. Palette: paper #efe9dd / #f1ebdd, white cards, violet #6d4ba3, soft violet
#9c7fd6, lavenders #d9c7ff / #c7b0f7, warm greys #d8d0c0 / #c2b8a4 / #8c8371.

### `cartes-bright-library` — Bright library

- **Intent**: a calm, credible place of knowledge: light oak bookcases with lavender and cream book blocks around a
  bright arched window centred behind the presenter.
- **Why it fits**: reading, sources, documentation, which is what the app is about; the window gives a light, quiet
  area right behind the head.
- **Above the TV**: the top of the arched window, the upper shelves and their cornices, then the cornice of the room.
- **Light**: afternoon light from an off-frame window on the left, 4300 K: **ring light on the left**, about 35°.
- **Props (Pixal3D)**: library ladder (2.4 m), antique globe (0.4 m), potted fiddle-leaf fig (1.1 m).
- **Measures**: camera mean L* 78, TV 74, extension 100 % covered, caption-area std 9.
- **Risks**: the shelves are busy on the TV (fine, they are blurred and mostly behind the presenter); the plant on the
  left is a large sage-green mass in the fallback; keep the Pixal3D plant light (no deep green shadows). With a camera 25 cm higher the seam reaches a shelf board (ΔL* 34).

### `cartes-reading-room` — Reading room

- **Intent**: a paper-toned reading room with a large pin board of framed cards, lavender and greige headers
  alternating in equal numbers, two opaline pendants and a reading corner.
- **Why it fits**: literally "cards on the table": the board echoes the app's cards; the equal alternation keeps the
  for / against balance; no lettering.
- **Above the TV**: the top row of the board (with the two centre cards left out so the caption area stays calm),
  the high moulding, the pendants hanging into the frame on both sides, the ceiling.
- **Light**: soft light from a skylight off-frame on the right, 4500 K: **ring light on the right**, about 35°.
- **Props (Pixal3D)**: two opaline pendants (0.35 m); lavender reading armchair (0.9 m) and reading floor lamp (1.5 m)
  are on the TV only, outside the camera frame: low priority.
- **Measures**: camera mean L* 77, TV 76, extension 100 % covered, caption-area std 6.
- **Risks**: with a much higher camera the seam moves onto the card edges (ΔL* up to 20 at +25 cm); the brand name is
  not drawn on the board on purpose (it belongs to the video overlay).

### `cartes-lavender-studio` — Lavender studio

- **Intent**: an abstract, very clean studio: a lavender gradient with large blank cards floating at several depths,
  and a strictly symmetric pair of giant cards.
- **Why it fits**: the most "graphic" proposal, closest to the app's UI; the symmetric pair says "two sides, same
  weight" without any word; the gradient is seamless by construction (same function of the ray direction on the TV and
  in the extension).
- **Above the TV**: the gradient, the tops of the giant cards, the magnifying glass (top left) and the balance scale
  (top right) floating among near cards at the corners; the centre above the head
  shows only the gradient.
- **Light**: soft studio light high on the left, 5000 K: **ring light on the left**, about 35°.
- **Props (Pixal3D)**: desk magnifying glass (0.45 m), two-pan balance scale with level pans (0.6 m).
- **Measures**: camera mean L* 85, TV 84, extension 74 % objects + 26 % light gradient, caption-area std 5.
- **Risks**: floating cards can read as "slides"; tilts were softened to stay calm. The near cards (−0.6 m) are
  strongly blurred on set, which is the point (parallax), but check that they do not distract.

### `cartes-stylized-hemicycle` — Stylized hemicycle

- **Intent**: a stylized assembly: five rows of light wood tiers on an arc, a lavender central aisle that continues
  the presenter's vertical axis, a cream wall; no seats, no people, no symbols.
- **Why it fits**: evokes the National Assembly votes the app reports on, without depicting the real chamber, its
  members or any party colour.
- **Above the TV**: the upper tiers and the aisle, then the cream wall with the wall clock hung low on the left (the
  lavender frieze and the columns higher up only show with a much higher camera).
- **Light**: overhead light from a glass roof, stronger on the right, 4800 K: **ring light on the right**, about 35°.
- **Props (Pixal3D)**: institutional wall clock (0.7 m); speaker's lectern without logo (1.2 m) is on the TV only,
  outside the camera frame: low priority.
- **Measures**: camera mean L* 76, TV 74, extension 100 % covered, caption-area std 2 (the calmest).
- **Risks**: the lavender aisle right behind the head is a strong vertical; if it competes with the face, make it
  greige. Do not add anything that could be read as a party colour or emblem.

## Fanfa (festivals of south-west France)

Palette: cream #fcf3dc, gold #efc457, red #e8433f and a lightened Basque red #c84446 (the brand's #9b151e is too dark
for the panel), white. Festive but never dark: no night scenes, no black bottles or wrought iron, no crowds.

### `fanfa-festive-street` — Festive street

- **Intent**: a narrow old-town street in the Basque style (Petit Bayonne): white facades with red half-timbering,
  red and gold shutters, cream net curtains, red / white / gold pennants overhead, a low house with a golden shopfront
  at the end of the street.
- **Why it fits**: the feria atmosphere in one image; the street perspective gives depth behind the presenter.
- **Above the TV**: three strings of triangular pennants at different depths (strong parallax), the facades and
  balconies, the golden sky above the end house in the centre.
- **Light**: late-morning sun along the street from the right, 5200 K: **ring light on the right**, about 35°.
- **Props (Pixal3D)**: Basque wooden balcony (1.0 m), wall lantern (0.5 m, on the right wall far down the street);
  the geranium window box (0.35 m) is seen edge-on and barely shows: low priority.
- **Measures**: camera mean L* 78, TV 79, extension 70 % objects + 30 % light sky, caption-area std 9.
- **Risks**: the most contrasted scene (red timbering on white); with a much higher camera the seam crosses a red beam
  (ΔL* 37 at +25 cm): keep the camera near the reference height or move the beam. The timbering uses an even
  lighter red (#d6584f) so that the beams facing away from the sun still render above L* 38.

### `fanfa-sunny-arena` — Sunny arena

- **Intent**: a bullring seen from the sand: a red barrier 3.6 m behind the panel, sandy ochre tiers rising behind it,
  an arcaded gallery open on a golden sky, festival flags. Architecture only: no bullfight, no animal, no people.
- **Why it fits**: the arenas of Bayonne, Dax and Mont-de-Marsan are the heart of the ferias; the barrier is the
  brand red.
- **Above the TV**: the upper tiers (regular, low-contrast bands: an ideal seam), the bottom of the arcaded gallery
  and the two flags rising from the stands into the top corners of the frame.
- **Light**: low late-afternoon sun from the left, 4000 K: **ring light on the left**, about 35°.
- **Props (Pixal3D)**: two flagpoles with festival flags (2.2 m), jar of carnations on the barrier at the left edge of
  the frame (0.45 m); the arena door (2.0 m) is on the TV only, outside the camera frame: low priority.
- **Measures**: camera mean L* 70, TV 62 (the lowest, because of the red barrier), extension 100 % covered,
  caption-area std 11 (the barrier's gold rail runs at chin height behind the presenter).
- **Risks**: a large saturated red area behind the presenter's torso (L* 50, compliant but dominant); if it is too
  much, lower the barrier or move it back. Arenas are a sensitive subject for part of the audience: the scene shows
  the place only.

### `fanfa-bodega` — Bodega

- **Intent**: a feria bodega: lime-washed walls, a low ceiling with light beams, a bright arched doorway behind the
  presenter, red scarves and golden lanterns on the sides, a counter with cream and terracotta jugs, a barrel, a
  "Bodega" sign.
- **Why it fits**: the convivial side of the ferias, close and warm, at "table" scale.
- **Above the TV**: the top of the bright arch, the lanterns and scarves on both sides, the main beam and the ceiling
  beams receding into the extension.
- **Light**: warm light from the lanterns and a street door on the left, 3400 K (the warmest): **ring light on the
  left**, about 35°.
- **Props (Pixal3D)**: two golden lanterns (0.4 m); the oak barrel (0.9 m) is on the TV only, outside the camera
  frame: low priority.
- **Measures**: camera mean L* 83, TV 81, extension 100 % covered, caption-area std 5.
- **Risks**: the main beam is close to the top of the frame: with a lower camera the seam lands on its edge
  (ΔL* 47 at −25 cm). The 3400 K warmth must be matched by the ring light (or graded).

### `fanfa-banda-bandstand` — Banda bandstand

- **Intent**: a white and gold bandstand under plane trees, offset to the right, a string of lights, a lamppost, a
  bench, light facades far away: a square in the golden light of the end of the afternoon, before the banda plays.
- **Why it fits**: bandas are the soundtrack of the ferias; an outdoor, airy alternative to the street.
- **Above the TV**: the golden bandstand roof on the right, the string of lights, the crowns of the nearby plane trees
  spilling over the top of the frame, the sky in the centre.
- **Light**: low late-afternoon sun from the left, 3800 K: **ring light on the left**, about 35°.
- **Props (Pixal3D)**: the whole bandstand (4.4 m, the biggest model, 19 % of the frame), old lamppost (3.2 m); the
  park bench (0.85 m) is on the TV only, outside the camera frame: low priority.
- **Measures**: camera mean L* 79, TV 77, extension 86 % objects + 14 % light sky, caption-area std 7.
- **Risks**: the underside of the bandstand roof is a mustard gold (L* ≈ 60) in the fallback; the lamppost shaft is a
  strong vertical on the left edge of the frame; with a lower camera the seam meets the string of lights (ΔL* 25 at −25 cm).
