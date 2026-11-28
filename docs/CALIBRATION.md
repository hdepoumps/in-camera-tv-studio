# Calibration: what is measured, and how

The calibration makes the extension (rendered above the TV) and the filmed TV look like one image. It measures the
geometry, the colour, the blur and the grain on the camera stream itself, the same stream that is recorded. This page
explains each pattern and the maths behind it. The binding conventions (frames, pixel convention, colour model,
API) are in [ARCHITECTURE.md](../ARCHITECTURE.md); every threshold quoted here comes from `config/studio.yaml`.

## Conventions in two lines

- **TV frame**: metres, origin at the centre of the lit area, X right (seen from the camera), Y up, Z towards the
  camera; the panel is Z = 0 and the backdrop is behind it (Z < 0).
- **Pixels**: OpenCV convention for TV and camera, integer = pixel centre, so the top edge of the lit area is TV row
  v = −0.5. Images are RGB, encoded sRGB unless a name says linear.

## The sequences

**Empty-set calibration** (presenter out of frame, probe at the head position), in display order:

| Pattern | Measures | Criterion | Pass if |
| --- | --- | --- | --- |
| White flash (id 0) | Start of the sequence | | |
| Geometry markers | Camera pose, seam, probe position, panel blur | `geometry`, `placement` | reprojection ≤ `geometry.max_reprojection_error_px` (2 px) with ≥ `geometry.min_markers` (4) markers; panel blur ≥ `thresholds.tv_blur_min_px` (2 TV px) |
| Grey flats 18 % and 50 % | Uniformity gain map, noise, lit edge | `seam_edge` | \|lit edge − seam\| ≤ `geometry.max_seam_edge_offset_px` (1 px) |
| Flicker test (grey, many frames) | Backlight PWM bands | `flicker` | amplitude < `thresholds.flicker_amplitude_max` (0.008) |
| Fine lines, horizontal and vertical | Moire | `moire` | score < `thresholds.moire_score_max` (0.15) |
| Colour patch pages | 3D LUT, seam correction, ΔE | `delta_e_mean`, `delta_e_max`, `delta_e_top_band` | mean < 2, max < 4, top band mean < 2 (ΔE2000) |
| Grey ramp (33 steps) | Grey axis of the LUT | (part of the LUT) | |
| Black screen | Reflections; black reference | `reflections` | no localised blotch |
| White flash (id 0) | End of the sequence | | |

After the geometry pattern the rest of the sequence is regenerated: patches are placed only inside the part of the
panel the camera sees (about the middle 0.8 m of its width, since the camera is in portrait) and outside the zone the
probe hides (a sphere of `hardware.probe.exclusion_radius_m` and its stand down to the floor). The bottom quarter of
the screen (`patterns.hidden_bottom_fraction`) is assumed hidden by the table and carries nothing.

**Backdrop** (after the empty set, and again after seating): `seam_match`.

**Seating**: `head_margin`, `tv_bottom_hidden`.

**Short recalibration** (presenter seated): fine lines (`moire_presenter`), 50 % flat (`stray_light`), top-band
patches (`delta_e_top_band_presenter`), black (`blacks`), plus exposure advice.

### Synchronisation

Every pattern carries its id as an ArUco code (`patterns.codes`, dictionary `DICT_4X4_250`) drawn in two slots near
the top centre of the screen, clear of the probe. A pattern's frames are those where the code is read, after the TV
acknowledged the display and `patterns.settle_time_s` passed; `patterns.frames_per_pattern` (8) frames are averaged.
The flicker pattern is filmed for longer; the black pattern is accepted without reading its code, which is hard to read
on black. The
code areas are excluded from every measurement. Pattern backgrounds are mid grey, never black, because the panel
reflects the room in its blacks.

## Lens (ChArUco, once)

The TV shows a ChArUco board (`patterns.charuco`) and the camera is moved by hand. Views are kept only when they
differ enough from those already kept (position, spread and orientation of the detected markers). OpenCV's ChArUco
calibration then gives the pinhole matrix and the distortion:

```
K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]      dist = [k1, k2, p1, p2, k3]
```

and the RMS reprojection error. Without it, the estimate `fx = fy = focal_px_estimate · height / 1920` with the
principal point at the image centre and no distortion is used.

## Pose

The geometry pattern is a grid of ArUco markers (`patterns.geometry_markers`, 6 × 4) whose TV-pixel corners are known
exactly (`studio/patterns/layout.py`), so their positions in metres on the panel are known:

```
X = (u − (W − 1)/2) · pitch_x        Y = ((H − 1)/2 − v) · pitch_y        Z = 0
pitch = active_area_m / resolution_px
```

Detected corners are refined in linear light (sub-pixel square-corner fit), then `solvePnP` with (K, dist) solves

```
X_cam = R · X_tv + t        camera centre in the TV frame: C = −Rᵀ t
```

A few markers hidden by the probe or the table are normal. The reported angles describe the TV as seen by the camera,
with n = R·(0, 0, 1) and a = R·(1, 0, 0): yaw = atan2(n_x, −n_z), pitch = asin(−n_y), roll = atan2(a_y, a_x), all 0 when
the camera faces the panel squarely. From the pose, the homography `H_tv_to_cam` maps TV pixels to undistorted camera
pixels; it is how every patch is found in the camera image.

## Seam and extension mask

The seam is the projection, with distortion, of the top edge of the lit area (Y = +h/2, Z = 0) into the camera image,
extended across the full image width. The extension mask is 1 above the seam and 0 below, with:

- an inset of `compositing.seam_inset_px` (6 px): the boundary is moved below the edge to hide the bezel;
- a smoothstep feather of `compositing.seam_feather_px` (6 px) centred on the boundary.

Per frame the compositor only computes

```
output = frame · (1 − m) + clip(plate + grain) · m
```

**Lit-edge check** (`seam_edge`). The pose cannot see HDMI overscan: a uniform zoom of the picture is absorbed as a
change of scale. So the physically lit edge is measured: D = light(flat 50 %) − light(black), in linear light, where
the room, the wall and the bezel cancel out. In every column the edge is where D crosses half of the panel level,
with sub-pixel interpolation. The median offset from the computed seam must stay within 1 px.

## Probe and placement

The 360 camera stands where the presenter's head will be, with a printed marker (`hardware.probe.marker`). Its pose
gives the camera-to-presenter distance d_s (the **focus distance**) and the presenter-to-screen gap g, before anyone
sits down. The **panel blur** (diameter in TV pixels) that hides moire is the thin-lens circle of confusion of the
panel seen with focus on the presenter:

```
b_TV = f · g / (N · (d_s − f) · p_TV)
```

with f the equivalent focal length, N the equivalent f-number and p_TV the TV pixel pitch. On the reference rig
(f = 60 mm, N = 6.3, d_s = 2 m, p_TV = 0.432 mm) this is about g / 88 mm, so 2 TV pixels need g ≈ 18 cm and 3 need
g ≈ 26 cm. The `placement` criterion requires `thresholds.tv_blur_min_px` (2) and the console tells you how far to move
the chair otherwise. The Setup Calculator uses the same formulas, plus the projection of the head on the TV plane and
the seam row for a level camera:

```
y_TV(h) = c + (h − c) · D / d_s          y_seam_px = c_y − f_y · (top_of_screen − c) / D
```

(c = camera height, h = head-top height, D = d_s + g.)

## Blur

One Gaussian convention is used end to end (`studio.geometry.optics.BlurModel`). A real object at camera depth Z is
recorded with a Gaussian of

```
σ(Z) = √( (k · c(Z))² + σ_pix² )      camera pixels
c(Z) = f² · |Z − S| / (N · Z · (S − f))   thin-lens circle of confusion, converted to pixels with fx / f
```

with S the focus distance, k the sigma per circle-of-confusion diameter (1/4 for a uniform disc,
`render.blur_sigma_per_coc`) and σ_pix the photosite and demosaicing blur (`render.pixel_sigma_px`).

The calibration **measures** two of these:

- **S**, the camera depth of the probe marker (it stands where the head will be). Without the probe, the
  assumption `setup_assumptions.camera_to_presenter_m` is used and the console says so.
- **k**, from the blur of the panel itself. Each geometry marker is a black square on a white quiet zone; its outer
  edges are straight, sharp on the TV and at known positions once the pose is known. Around each edge, every camera
  pixel is a sample of an edge-spread function (slanted-edge principle), fitted in linear light by

  ```
  v(d) = a + b · Φ((d − d0) / σ)
  ```

  The median σ over the usable edges is the panel blur as the camera records it; solving σ(D) for k (D = depth of the
  panel at the seam) calibrates the model. k also absorbs an f-number different from the configured one. A value
  outside `render.blur_sigma_per_coc_range` is rejected and the configured k is kept.

The two renders then get different blurs:

- **TV image**: the panel is already blurred by the lens, so only the difference is added, converted to TV pixels:
  `σ_render(Z) = √(σ(Z)² − σ(D)²)` (0 when negative). The TV view is rendered with a guard band of
  `render.tv_guard_sigmas` × the largest added blur on every side, blurred, then cropped, so that the blur near the TV
  edges gets the light of the scene beyond them.
- **Extension plate**: the full σ(Z).

The depth blur itself (`studio.render.post`) works in linear light on `render.blur_layers` depth layers, composed back
to front with normalised convolution, so that a sharp object in front of a blurred background does not bleed into it.

## Colour

### The model

What the camera records at raw pixel p when the TV is sent the encoded sRGB value x is modelled as

```
camera(p, x) = LUT( S( enc( G_in(p) · dec(x) ) ) )
```

- dec / enc: sRGB decode / encode;
- **G_in(p)**: the uniformity gain, per channel (lens vignetting, panel non-uniformity and tint). It multiplies the
  **light**, before the camera's non-linear curve; a gain applied to camera-encoded values would be wrong in the
  highlights. G = 1 at the reference centre;
- **LUT**: the 3D LUT of the reference centre, "backdrop -> TV -> camera", 33³ (`color.lut_size`);
- **S**: the seam correction, per channel `enc(a · dec(x)^γ)`. Near its top edge the panel is seen under another
  vertical angle than at its centre, with another gamma and tint, and the seam is exactly there.

### Uniformity gain map

Measured on the filmed 18 % and 50 % flats. The log of the gain is fitted per channel by a smooth 2D polynomial
(Legendre basis, robust Tukey reweighting) over the visible panel, then evaluated over the whole image, including the
band above the TV where the extension goes. The maps of the flats are combined.

### 3D LUT

The patch pages show a 9 × 9 × 9 grid (`color.patch_grid`, 729 colours) plus repeats along the top edge
(`color.top_band_repeats`), and a 33-step grey ramp. Each patch is mapped through the pose into the raw camera image,
reduced to its inner square and averaged robustly over the kept frames.

The LUT is a lattice regression: the unknowns are the node values, each sample is the trilinear combination of its 8
nodes, with second-order smoothness:

```
minimise  (1/Σw) Σ w · (A f − y)²  +  λ ∫ | Hess f · hd² |² dV
```

with λ = `color.lut_smoothing` and hd the patch-grid step, so that λ does not depend on the number of samples or on
the LUT size.

The fit runs in two passes. First the gain maps are taken in the sRGB-decoded domain and a LUT is fitted on the
normalised patches: a first estimate of the centre response. Then the flats are seen again through the inverse of that
response on the grey axis (`light_from_camera`), which gives G_in in the light domain, and the LUT is fitted on
`camera = LUT(enc(G_in · dec(sent)))`.

### Seam correction

(a, γ) per channel are fitted on the patches repeated along the top edge, pulled towards identity by
`color.seam_correction_prior`. The extension plate uses it.

### ΔE criteria

ΔE is CIEDE2000 (encoded sRGB -> XYZ D65 -> Lab). It is **cross-validated**: 20 % of the patches, stratified between
the top band and the rest, are kept out of a separate fit and predicted by it. The criteria use these held-out
patches; the LUT that is stored is then fitted on all the patches:

- `delta_e_mean` < `thresholds.delta_e_mean_max` (2.0);
- `delta_e_max` < `thresholds.delta_e_max` (4.0);
- `delta_e_top_band` (held-out top-band patches, with the seam correction) < 2.0.

### Plate chain

The extension plate is computed once per calibration and backdrop:

```
camera-view render (sRGB, pinhole) -> linear -> full depth blur σ(Z) -> sRGB -> lens distortion (remap)
  -> × G_in (on the light) -> seam correction S -> LUT        (+ grain per frame, in the compositor)
```

G_in is measured on the raw camera image, so it is applied after the distortion remap.

## Noise and grain

On the frames of the 50 % flat: the per-channel temporal standard deviation as a function of the encoded level, and
its spatial correlation. The grain added to the extension is Gaussian, correlated by a Gaussian kernel of the
measured width and renormalised to keep the measured sigma; measurement and generation use the same kernel, so they
stay consistent. Grain is precomputed for a pool of frames and cycled.

## Flicker

With a rolling shutter, a pulse-width-modulated backlight gives horizontal bands, fixed or rolling. On a grey flat
filmed for a few seconds: the mean row profile over the panel, normalised, slow trend removed, then an FFT along the
rows, both on the frame-to-frame variation (rolling bands) and on the mean profile (fixed bands). The relative
amplitude (half peak-to-peak) must stay under 0.008. The fix is the shutter speed (1/50 at 50 Hz) and the display
refresh rate.

## Moire

The fine-line patterns (1 to 2 TV-pixel lines, horizontal and vertical) come out uniform when the panel blur is large
enough; otherwise the TV pixel grid beats against the sensor grid. Each is divided by a flat of the same level (removes
vignetting), in linear light, band-passed, and the score is the relative standard deviation over the panel. The worst
orientation counts; it must stay under 0.15. With the presenter seated it is measured again on the visible part of the
screen around them (`moire_presenter`), which is more reliable than the computed blur.

## Blacks and reflections

- **Empty set** (`reflections`): with the ring light on, the uniform black level is the room reflected by the panel.
  It is part of what the LUT measured, so the filmed TV and the extension stay matched. Only localised blotches fail:
  a lamp or a bright object reflected in the panel. That black image is stored as the reference.
- **Presenter seated** (`blacks`): the black is filmed again and compared with the empty-set reference, outside the
  presenter's silhouette. The lift must stay under `thresholds.black_lift_max` (0.03, camera-encoded): otherwise the
  ring light reaches the screen.
- **Stray light** (`stray_light`): the 50 % flat now against the empty-set one, robust median, in the part of the
  screen the presenter cannot hide (above the head). ΔE2000 < `thresholds.light_drift_delta_e` (2.0).

The presenter's silhouette is found where the panel stopped responding: where the flat-minus-black contrast dropped
below half of its empty-set value.

## Seam match (closed loop)

The plate covers the whole camera image, including the TV area under the seam, where it is a direct prediction of
what the camera records of the filmed backdrop. So every model error (focus distance, panel blur, gain domain, colour
non-uniformity, overscan) shows up as a difference between the two in a band of rows just below the seam
(`compositing.seam_check_band_px`, 10 to 40 px, outside the feather and the presenter). `seam_match` passes when:

- the mean ΔE2000 < 2.0 and its 95th percentile < 4.0;
- the sharpness ratio (high-pass amplitude of the filmed TV over that of the plate, camera noise removed) lies between
  1 / 1.3 and 1.3 (`thresholds.seam_sharpness_ratio_max`), when the backdrop has enough detail there to measure it.

It runs once the backdrop is first shown (empty set) and again after seating.

## Animated backdrops: which plate for which frame

An animated backdrop is a seamless loop: the TV page plays `tv_loop.mp4` and the compositor holds one extension plate
per loop frame (`plates.npy`). For a camera frame captured at time t it needs the loop frame that was **on the TV when
the frame was exposed**:

- **Display-to-capture latency** d, measured during the empty-set calibration: for each pattern with a code, the
  server time of the TV's `tv.shown` against the server time of the first camera frame showing that code;
  d = median − half a frame period (the image appears at a random point of the frame period). Both times are on the
  server clock (frame times go through the frame-clock map, which includes the frame transport delay, so it
  cancels). Stored with the calibration (`display_latency`). In simulation it comes out at (3 + 0.5) / 25 = 0.14 s for
  a 3-frame display latency, as expected.
- **Clock model**: the TV page sends `tv.ping {page_time_ms}` every 2 s and `tv.loop_frame {index, page_time_ms}`
  every 0.5 s, `page_time_ms` being the presentation time of that frame. The server maps the page clock to its own
  (lower envelope of receive − send, drift estimated after 10 s) and fits n(t) = a + b·t to the loop reports.
- **Prediction**: index = floor(n(server(t) − d)) mod N.
- **Refinement**: the filmed TV area (1/8 resolution, presenter excluded) is compared with the expected appearance of
  the candidates ±`animation.sync_search_frames`, with a robust cost (median colour offset removed, differences
  clipped) and 10 % hysteresis; a persistent offset is folded back into the prediction.

Validated in simulation (`tests/test_end_to_end_animated.py`): 8-frame loop starting 0.37 frame after a camera frame
(the prediction alone is then one frame late half of the time), TV page clock offset by 8642 s and 50 ppm fast,
3-frame latency: the plate index is exact on 48 of 48 measured frames, the wrap included, and the composite stays
within mean ΔE2000 0.76 below and 1.30 above the seam at every loop phase (static backdrop: 0.62 / 0.99). Not yet
checked with a real TV page and camera.

## TV light transport and relighting

The light on the presenter = the room + the TV, and the TV's share changes with the backdrop. With the 360 camera at
the head position the software captures one HDR with the TV black (the room alone) and one per white zone of a 3 × 2
grid at level 0.75 (plus full white for the additivity check). Zone k's transport is T_k = HDR_k − HDR_black. For a
backdrop image I, the predicted head lighting is room + g · Σ_k (mean linear value of I in zone k / dec(0.75)) · T_k,
dec(0.75) = 0.521 being the linear value of the zone level; g corrects brightness limiting when the zones do not add
up to full white. From it the relighting solver sets the backdrop's key light (direction and colour temperature of the
measured key light, within the scene's ranges) and its intensity (the TV backlight on the presenter stays between 0.25
and 1 × the key-side room light), with a few low-resolution Blender previews. The lighting test compares measured and
predicted lighting per backdrop (direction of the net light vector, intensity, colour temperature, per-zone residual).

## Presenter checks

- `head_margin`: head top − seam y, at the face's column, ≥ `thresholds.head_margin_px` (40 px). The face is detected
  with MediaPipe if installed, else OpenCV's Haar cascade, and the top of the skull is extrapolated cautiously above
  the face box.
- `tv_bottom_hidden`: the band just above the bottom edge of the TV is compared with the expected TV image; a low
  correlation means the table hides it.

## During the take

- **Camera moved**: phase correlation between the reference frame (taken at **Shoot**) and the current frame, over
  the fixed area above the TV; a shift over `thresholds.camera_drift_px` (1.5 px) raises the alert. Checked about once
  a second.
- **Head over the seam**: the face check, about every two seconds.
- **Light changed**: the drift monitor can compare a grey card placed in the real set against the reference
  (ΔE2000 > `thresholds.light_drift_delta_e`), but no grey-card area is configured yet, so this check does not run.

## Green light

The calibration is **ready** when every criterion passes. The light is:

- **red** when a blocking criterion fails: `geometry`, `seam_edge`, `delta_e_mean`, `delta_e_max`,
  `delta_e_top_band`, `seam_match`;
- **orange** when another criterion fails;
- **green** when all pass.

## What is stored

`data/calibrations/<YYYYMMDD-HHMMSS>/calibration.json` (model `Calibration` in `studio/contracts.py`, version 2) and
`data/calibrations/latest.json`, with the large arrays as sibling files: `lut.npy` and `lut.cube`, `gain.npy`,
`seam_correction.npy`, `mask.npy`, `tv_mask.npy`, `reference.npy`, `black_reference.npy` (plus PNG previews). The
`optics` block holds the focus distance, the panel distance, k and where each came from (measured or assumed). A
calibration made by an older version is ignored and must be redone. The lens calibration is
`data/calibrations/camera.json`.

## How it was validated

In the virtual studio only (`studio.simulation`), which has its own projection, optics and colour model and imports
none of the estimators. The simulated world departs from the configuration where the estimators must measure: the
camera stands 25 to 35 cm closer than assumed, the true f-number is 0.8 × the configured one, the panel has a per-channel
tint and a gamma shift towards its top edge, and HDMI overscan can be switched on. The end-to-end test requires the
camera centre within 5 mm and the angles within 0.2° of the truth, the seam within 1 px, the probe within 1 cm, a
cross-validated ΔE2000 below 2, the green light, and a composite that matches the expected camera view in 40 px bands
on both sides of the seam (mean ΔE2000 < 2, no colour step, the same detail within a factor 1.25).
`tests/test_end_to_end_animated.py` does the same with an animated loop (see "Animated backdrops" above) and checks
that a one-frame loop through the video path reproduces the static plate (mean difference under 1 code).

Known limit: the static colour-step requirement (< 0.6) holds for the test's noise seed 0 (0.48) but not for every
seed: with seed 1 the same chain gives 0.93 (bias above the seam +0.8 L*). The cause is not identified yet.
