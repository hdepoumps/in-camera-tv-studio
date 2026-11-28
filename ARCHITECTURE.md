# Architecture and contracts

This file pins the conventions shared by every module. A module that departs from them breaks the seam.
Every hardware value or threshold comes from `config/studio.yaml` (loaded by `studio.config.load_config()`).

## 0. Principle

A presenter sits in front of a TV that shows a backdrop rendered from the **exact viewpoint of a fixed camera**
(in-camera virtual production, like LED-wall stages). The camera frames higher than the TV: the part of the image
above the TV's top edge is cut and replaced by the continuation of the same backdrop, rendered by the computer
(**set extension**, no green screen, no keying). Before each shoot the PC shows calibration patterns on the TV,
the camera films them, and the software measures geometry, colour, blur and grain so that the junction (the
**seam**) between the filmed TV and the extension is invisible. A "ready to shoot" signal validates everything.

## 1. Coordinate frames

### TV frame (world frame)
- Units: **metres**. Origin: **centre of the TV active area**.
- **X** to the right (as seen from the camera), **Y** up, **Z** out of the screen towards the camera. Right-handed.
- The panel is the plane Z = 0. The virtual backdrop is behind it: **Z < 0**. The camera is at Z > 0.
- The floor is at `Y_floor = -(active_bottom_height_m + active_height / 2)`.
- **Single pixel convention (TV and camera): OpenCV's**, integer coordinate = pixel centre; pixel k covers
  [k − 0.5, k + 0.5]. A numpy slice `[a:b]` therefore covers [a − 0.5, b − 0.5].
- TV pixel (u, v): origin top-left, u to the right, v down.
  `X = (u - (W-1)/2) * pitch_x`, `Y = ((H-1)/2 - v) * pitch_y`, with `pitch = active_area_m / resolution_px`.
  The top edge of the active area is at v = −0.5 (Y = +h/2). Functions: `studio.geometry.frames.tv_px_to_m`,
  `tv_m_to_px`.

### Camera frame (OpenCV convention)
- x right in the image, y down, z forward (optical axis).
- Pose: `X_cam = R · X_tv + t` (`solvePnP` convention, Rodrigues `rvec`). Camera centre in the TV frame: `C = -Rᵀ t`.
- `PoseResult.angles_deg` (`studio.geometry.pose.pose_angles`), the TV as seen by the camera, with n = R·(0, 0, 1) and
  a = R·(1, 0, 0): yaw = atan2(n_x, −n_z), pitch = asin(−n_y), roll = atan2(a_y, a_x); all 0 when facing the panel;
  roll > 0 when the TV top edge goes down to the right (same sign as `Seam.tilt_deg`).
- Relay path: the laptop sends frames as the camera delivers them; the main PC (`RelaySource`) applies
  `capture.relay.rotation_deg` (default `hardware.camera.stream_rotation_deg`).
- Image: origin top-left, **portrait 1080 × 1920** (width × height). A source that delivers landscape applies
  `hardware.camera.stream_rotation_deg` before returning the frame.

### Camera model (one for the whole project)
- Pinhole `K = [[fx,0,cx],[0,fy,cy],[0,0,1]]` + OpenCV distortion `[k1,k2,p1,p2,k3]`, image size.
  Estimated camera (before ChArUco): `fx = fy = focal_px_estimate · height/1920`, `cx = (width−1)/2`, `cy = (height−1)/2`.
- Renders (TV view and extension) are **pinhole without distortion**; distortion is applied afterwards to the
  extension plate with `cv2.remap` (Python) to match the raw camera image.
- `H_tv_to_cam`: homography from TV pixels to **undistorted** camera pixels (same K).
- Rendered depth: **z in the camera frame**, metres (positive forward); background / sky = `render.infinite_depth_m`.
- WebGL side (three.js): the centre of OpenCV pixel u is at window coordinate u + 0.5, hence
  `x_ndc = (2·(u + 0.5) / width) − 1` and `y_ndc = 1 − (2·(v + 0.5) / height)`. The projection matrix built from K must
  satisfy this exactly (unit test in `web/src/shared/camera.test.ts`).
- "Assumed" pose (no calibration: gallery, calculator): camera at `C = (0, c − (active_bottom + h/2), D)` in the TV
  frame (c = camera height, D = camera → screen distance), looking horizontally towards −Z: `R = diag(1, −1, −1)`,
  `t = −R·C`, `rvec = [π, 0, 0]`.

### TV view and camera view (one engine, one eye)
- **TV view**: 3840 × 2160 image of what the TV must show. Eye = camera centre C, window = active-area rectangle
  (off-axis projection, Kooima's "generalized perspective projection"). TV pixel (u, v) shows the scene point seen
  from C through the panel point (X, Y, 0). For the backdrop it is rendered with a **guard band** of `margin_px` TV
  pixels on every side (same pitch: render pixel (u, v) = TV pixel (u − m, v − m); `margin_px` =
  `render.tv_guard_sigmas` × the largest added blur), blurred, then cropped: the blur near the TV edges gets the
  light of the scene beyond them, like the plate. `studio.render.planar.ray_matrix(..., margin_px)` and
  `createTVViewCamera(pose, tv, near, far, marginPx)` implement it identically; the live preview uses no margin.
- **Camera view**: 1080 × 1920 image rendered with K, R, t (pinhole). Used for the extension (above the seam).
- **Gradient background** (`background.type = "gradient"`): a function of the ray direction, identical in both views:
  `s = clamp((elevation_deg + 30) / 60, 0, 1)` with `elevation = asin(d_y)` of the unit ray in the TV frame,
  colour = `mix(bottom, top, s)` interpolated in encoded sRGB, depth = `infinite_depth_m`.
- Both views are rendered by the **same engine** (three.js in the browser, `web/src/shared/`) from the **same scene
  file**. `studio/render/planar.py` is its Python reference for planar/box scenes (tests, simulation).

## 2. Colour

- 8-bit or 16-bit images on disk and on the network: **encoded sRGB**. Linear only if the name ends in `_lin` or EXR/HDR.
- In Python: numpy arrays in **RGB** (never BGR outside OpenCV I/O calls, wrapped in `studio.image_io`), `uint8` or
  `float32` in [0, 1].
- **Colour model of the seam** (`studio.color.model`): what the camera records at raw pixel p of a TV signal x is
  `LUT(S(enc(G_in(p) · dec(x))))`, dec / enc = sRGB decode / encode.
  - **Uniformity gain map** `G_in(x, y)`, (H, W, 3), one smooth fit per channel (lens vignetting, panel
    non-uniformity and tint), multiplicative **on the light, before the camera curve** (a gain applied to
    camera-encoded values is wrong in the highlights), relative to the reference centre (G = 1 there), extrapolated
    to the whole image (band above the TV included). Measured on the filmed flats seen through the inverse of the
    centre response on the grey axis (`light_from_camera(lut)`), the response being first estimated with a gain in
    the sRGB-decoded domain.
  - **3D LUT "backdrop → TV → camera"** of the reference centre: input = the gain-corrected signal
    `enc(G_in · dec(x))`, output = encoded RGB as the camera records it. Size 33, array `(33, 33, 33, 3)` indexed
    `[r, g, b]`. `.cube` export: standard order (R varies fastest).
  - **Seam correction** S, per channel `enc(a · dec(x)^γ)` (array `seam_correction` (2, 3): a, γ), fitted on the
    patches repeated along the top edge: near its top the panel is seen under another vertical angle (gamma) and
    tint than at its centre. Pulled towards identity by `color.seam_correction_prior`. The plate uses it.
- ΔE: CIEDE2000 on encoded sRGB → XYZ D65 → Lab.
- **Blur model** (`studio.geometry.optics.BlurModel`, one sigma convention end to end): a real object at camera depth
  Z is recorded with a Gaussian of σ(Z) = √((k · c(Z))² + σ_pix²) camera pixels; c(Z) = thin-lens circle of
  confusion with the configured focal length and f-number, focus S; k = sigma per CoC diameter (d/4 for a uniform
  disc, `render.blur_sigma_per_coc`), σ_pix = `render.pixel_sigma_px`. The calibration MEASURES S (camera z of the
  probe marker, which stands where the presenter's head will be) and k (Gaussian edge fitted to the outer edges of
  the geometry markers: the panel blur, `studio.geometry.psf`; k also absorbs an f-number different from the
  configured one). The panel distance D is the camera z of the panel at the seam. Stored in `Calibration.optics`.
- Extension plate chain: camera-view render (sRGB) → linear → full depth blur σ(Z) → sRGB → distortion → ×
  G_in (light) → seam correction → LUT → grain (per frame, in the compositor). Blender window renders (§11-12) blur
  on the WINDOW before the warp instead (`studio.render.loops.window_blur_chain`, §12). G_in is measured on the RAW camera
  image, so it is applied after the distortion remap (the LUT is point-wise).
- Blacks: during the empty calibration the uniform black level is the room reflected by the panel (the LUT includes
  it); only localised reflections fail (criterion `reflections`). That black is stored (`black_reference`) and the
  recalibration, presenter seated, measures the lift brought by the ring light against it (criterion `blacks`,
  `thresholds.black_lift_max`), outside the presenter's silhouette.
- TV image chain: TV-view render with guard band (sRGB) → linear → added blur σ_render(Z) = √(σ(Z)² − σ(D)²)
  converted to TV pixels (what the lens does not add itself) → crop → sRGB → (optional display correction) → uint8.
- Checks of the seam: the **lit top edge** of the panel is located on flat minus black (50 % crossing in linear
  light) and compared with the computed seam (criterion `seam_edge`, `geometry.max_seam_edge_offset_px`: HDMI
  overscan or a pixel-to-panel offset is invisible to the pose); once the backdrop is shown (empty set, and again
  after seating, outside the presenter) the filmed TV is compared with the plate in the band
  `compositing.seam_check_band_px` below the seam (`studio.analysis.seam_check`: mean and p95 ΔE2000, Lab bias,
  sharpness ratio; criterion `seam_match`, blocking).

## 3. Frame path (a single one)

```
Camera ──USB UVC──▶ laptop (relay/) ──▶ main PC (studio/)
                     │ analysis before compression      │ single ingest: studio.capture.create_source(cfg)
                     │ (codes, moire, flicker, body)    │   - relay: JPEG over WebSocket /ws/stream (built-in path)
                     │ → /ws/relay (JSON)               │   - opencv: OBS virtual camera fed by NDI
                     └ JPEG → /ws/stream                │   - file / simulation
                                                        ├─▶ calibration (LUT fitted on THIS stream)
                                                        ├─▶ Python compositor (mask + plate + grain)
                                                        ├─▶ ffmpeg recorder (final video)
                                                        └─▶ /stream/preview.mjpg (camera return on the laptop)
Main PC ──HDMI──▶ TV: page web/tv.html full screen (patterns, backdrop, render service)
```

- Calibration and recording read the **same source**, on the main PC, in Python. Real mode never reads the
  simulator: `capture.source: simulation` is refused at start-up (`python -m studio serve` without `--simulation`).
- The frame size is checked against `hardware.camera.resolution_px` before any pattern (and in `relay.hello`).
- Stream watchdog: no frame for `capture.stream_timeout_s` while shooting (or in the seating / probe / lens waits)
  gives a blocking `stream_lost` alert and a red light; `wait_for_pattern` keeps a frame clock robust to jumps
  (relay restart) with a wall-clock cap. `RelaySource` keeps `Frame.t` monotonic (new epoch when the relay clock
  restarts) and measures the delivered frame rate; the relay reopens the camera after
  `reopen_after_failed_reads` failed reads, measures the delivered rate (`relay.hello.measured_fps`) and stops,
  logging an ERROR, when the server refuses the stream (close code 4003).
- Recording (`studio.compositing.Recorder`): constant frame rate on the frame clock (`write(image, t)`: gaps are
  filled with the previous frame up to `recording.max_gap_fill_s`, early frames dropped; counted and reported),
  written directly in `recording.folder` as a fragmented MP4 `<name>.recording.mp4` (one fragment per keyframe,
  `recording.keyframe_interval_s`: a crash loses at most that), remuxed into `<name>.mp4` (+faststart, audio) at a
  clean stop; the server waits for it at shutdown. Audio is captured ON THE MAIN PC (the relay carries no audio)
  and shifted at mux time by `recording.audio.offset_s` (delay of the picture). "Video saved" is announced only when
  the file exists; recorder failures and notices reach the pilot.
- Camera and backdrop are fixed: the extension plate is computed **once** per calibration. Per frame only
  `output = frame·(1−m) + (plate + grain)·m` remains.
- The browser never reads NDI: it only displays (TV, laptop) and renders the 3D scene on request.

## 4. Patterns and synchronisation

- Patterns are generated in Python (`studio.patterns`), RGB uint8 3840 × 2160, served as PNG by `/api/patterns/{id}.png`.
- Pattern background: mid grey (`patterns.neutral_background`), never black except the "black" pattern.
- Every pattern carries a **code**: ArUco marker `patterns.codes.dictionary`, id = pattern id (0–249), placed in the top
  row of the geometry grid, in the two gaps between columns nearest to the centre that stay clear of the probe
  (`studio.patterns.layout.code_slots`): the bottom of the TV is hidden by the table, the centre by the probe, and the
  portrait camera only sees the middle ≈ 0.8 m of the panel width. One readable code is enough. The code areas
  (`reserved_rects` + one quiet zone) are excluded from every measurement mask.
- A **flash** (90 % white flat, code id 0) opens and closes the sequence. The final backdrop is shown with id −1 (no code).
- The bottom of the screen (`patterns.hidden_bottom_fraction`) is assumed hidden by the table during calibration:
  no patch and no code is placed there.
- Once the geometry pattern gave the pose, the rest of the sequence is regenerated with `visible_tv_px` = the part of
  the panel the camera sees (image border projected onto the panel) and `exclusion_tv_px` = the probe zone (sphere
  of `hardware.probe.exclusion_radius_m` and its stand, `stand_radius_m`, down to the floor): every patch is measured.
- Pattern kinds with special acquisition: `flicker` is filmed for `meta["n_frames"]` frames; `black` is waited for
  without requiring its code (`code_required=False`).
- Geometry markers (`patterns.geometry_markers`) form a grid covering the screen; occlusion of a few markers (probe,
  table) is normal. Their layout is **defined once** in `studio/patterns/layout.py`.
- The 360° probe carries the marker `hardware.probe.marker` (different dictionary).
- Pattern metadata (`Pattern.meta`): patches → `meta["patches"] = [{"center_px": [u, v], "half_side_px": float,
  "rgb": [r, g, b] (encoded sRGB 0..1 sent to the TV), "index": int, "top_band": bool}]`; flat → `meta["rgb"]`;
  moire → `meta["period_px"]`, `meta["orientation"]` (`"h"`, `"v"`); geometry → `meta["markers"]` (list of `TVMarker`).

## 5. Python API (signatures to respect)

Shared data models live in `studio/contracts.py` (pydantic / dataclasses). Do not duplicate them.

| Module | Public functions |
| --- | --- |
| `studio.config` | `load_config(path=None, overrides=None, use_local=True) -> Config`, `project_path(cfg, rel)` |
| `studio.image_io` | `read_image`, `write_image`, `to_float`, `to_uint8`, `srgb_to_linear`, `linear_to_srgb` |
| `studio.i18n` | `tr(text, locale="en", **params) -> str` (English text is the key; catalogs in `locales/<locale>.json`) |
| `studio.patterns.layout` | `geometry_markers(cfg)`, `code_slots(cfg)`, `charuco_board(cfg)`, `reserved_rects(cfg)`, `dictionary(name)`, `quiet_zone_px` |
| `studio.patterns` (generators, catalog) | `empty_calibration_sequence(cfg, exclusion_tv_px=None, visible_tv_px=None) -> list[Pattern]`, `recalibration_sequence(cfg, zones=None, *, exclusion_tv_px=None, visible_tv_px=None)`, generators `geometry_pattern`, `charuco_pattern`, `flat`, `moire_pattern`, `patch_pages`, `gray_ramp`, `black`, `flash`, `export_patterns(cfg, folder)` |
| `studio.patterns.codes` | `add_code(image, id, cfg)`, `read_code(camera_image, cfg) -> int or None` |
| `studio.capture` | `OpenCVSource`, `FileSource`, `RelaySource`, `create_source(cfg, **kw)`, `wait_for_pattern(source, pattern_id, cfg, n_frames=None, timeout=None, code_required=True) -> list[Frame]` |
| `studio.geometry.frames` | `tv_px_to_m`, `tv_m_to_px`, `active_area_corners_m(cfg)`, `bezel_corners_m(cfg)` |
| `studio.geometry.camera` | `estimated_camera(cfg) -> CameraModel`, `calibrate_charuco(images, cfg) -> (CameraModel, rms)` |
| `studio.geometry.pose` | `detect_tv_markers(image, cfg)` (corners re-located in linear light by `refine_square_corners`), `pose_angles(R)`, `estimate_tv_pose(detections, camera, cfg) -> PoseResult`, `project_tv_points(points_m, camera, pose) -> Nx2` |
| `studio.geometry.seam` | `compute_seam(camera, pose, cfg) -> Seam`, `extension_mask(seam, camera, cfg) -> float32 HxW` |
| `studio.geometry.optics` | `tv_blur_px(gap_m, cfg, camera_to_presenter_m=None)`, `coc_camera_px(distance_m, focus_m, cfg, camera=None)`, `render_blur_tv_px(...)`, `extension_blur_camera_px(...)`, `BlurModel`, `blur_model(cfg, camera=None, pose=None, optics=None) -> BlurModel`, `panel_depth_at_seam(pose, cfg)`, `sigma_per_coc_from_panel(...)` |
| `studio.geometry.psf` | `measure_panel_blur(image, markers, camera, pose, cfg, valid_mask=None, to_light=None) -> PanelBlur or None` |
| `studio.geometry.edge` | `lit_edge_offset(flat_image, black_image, seam, to_light=None) -> EdgeMeasurement or None` |
| `studio.geometry.calculator` | `compute(assumptions, cfg, camera=None, locale="en") -> SetupResult` (instructions translated), `setup_instructions(assumptions, cfg, camera=None) -> list[Instruction]`, `pose_from_assumptions(assumptions, cfg) -> (CameraModel, TVPose)` |
| `studio.geometry.probe` | `locate_probe(image, camera, pose, cfg) -> ProbePosition or None`, `placement_instructions(position, cfg, camera_to_tv_m=None) -> list[Instruction]` (exclusion zone = probe sphere and its stand) |
| `studio.geometry.body` | `analyze_body(image, seam, camera, pose, cfg, expected_tv_image=None) -> BodyAnalysis` (MediaPipe if installed, else OpenCV; `expected_tv_image` is a CAMERA-space image of the expected TV content) |
| `studio.color.patches` | `extract_patches(camera_images, pattern, camera, H_tv_to_cam, cfg, exclusion_cam=None) -> (values Nx3, valid N)` |
| `studio.color.lut` | `fit_lut(inputs, outputs, cfg, weights=None)`, `apply_lut(image, lut)`, `write_cube`, `read_cube`, `normalize_by_gain` |
| `studio.color.delta_e` | `delta_e_2000(rgb_a, rgb_b)`, `stats(de)` |
| `studio.color.uniformity` | `gain_map(flat_image, valid_mask, cfg, per_channel=False, to_light=None)`, `combine(maps)` |
| `studio.color.model` | `light_from_camera(lut)`, `with_gain(x, gain)`, `fit_seam_correction(x_in, measured, lut, cfg)`, `apply_seam_correction(x, params)`, `predict_camera(lut, sent, gains, seam=None)` |
| `studio.color.noise` | `measure_noise(frames, mask, cfg) -> NoiseModel`, `generate_grain(shape, model, reference_image, seed)` |
| `studio.analysis.flicker` | `analyze(frames, mask, cfg) -> FlickerResult` |
| `studio.analysis.moire` | `analyze(pattern_image, reference_image, mask, cfg) -> MoireResult` |
| `studio.analysis.blacks` | `analyze(black_image, mask, cfg, reference_image=None) -> BlackResult` |
| `studio.analysis.drift` | `DriftMonitor(reference, fixed_mask, gray_card_roi, cfg).check(image) -> DriftState` |
| `studio.analysis.exposure` | `exposure_advice(image, roi, cfg) -> list[Instruction]` |
| `studio.lighting.hdr` | `merge_brackets(images_or_paths, exposure_times_s) -> float32`, `write_hdr(path, hdr)` |
| `studio.lighting.analysis` | `analyze_hdri(hdr, cfg) -> LightingAnalysis` |
| `studio.lighting.advice` | `ring_light_advice(analysis, backdrop_light, cfg) -> Instruction` |
| `studio.lighting.tv_light` | `transport_capture_images(cfg)`, `build_transport(hdr_by_name, cfg, *, save=True, folder=None) -> (TVLightTransport, arrays)`, `load_transport(cfg, path=None)`, `save_transport(...)`, `predict_hdr(arrays, tv_image, cfg, brightness_limiting=True)`, `additivity_report(...)`, `presenter_irradiance(hdr, cfg)`, `check_handedness(zones, names, cfg)` |
| `studio.lighting.relight` | `solve(room_hdr, transport_arrays_or_pair, scene, cfg, render_tv_preview=None) -> RelightParams`, `solve_with_details(...)`, `authored_params(scene)`, `angles_deg(d)` |
| `studio.lighting.validation` | `FolderHDRProvider(cfg, folder, notify=None)`, `run_lighting_test(cfg, display, provider, items, arrays, ...) -> report`, `compare`, `evaluate`, `builtin_test_images(cfg)`, `simulator_head_provider(studio)` |
| `studio.lighting.session_flow` | `LightingFlow(cfg, display, provider, notify, mode=)`: `capture_room_and_transport(save=True)`, `compute_relight(scene, render_tv_preview=None)`, `validate(scenes, tv_image_for=None)` |
| `studio.render.planar` | `render_planar_scene(scene, camera, pose, view, cfg, width=None, height=None, *, folder=None, margin_px=0) -> (rgb float, depth float32)` |
| `studio.render.post` | `apply_depth_blur(rgb, depth, blur_px_for_depth, cfg) -> rgb` |
| `studio.render.plate` | `build_tv_image(rgb_tv, depth_tv, cfg, *, camera, pose, blur_model=None, margin_px=0, ...) -> uint8`, `build_extension_plate(rgb_cam, depth_cam, cfg, *, camera, lut, gain, mask, blur_model=None, pose=None, seam_correction=None, ...) -> Plate` |
| `studio.analysis.seam_check` | `check_seam(frames, plate_rgb, seam, cfg, exclude=None) -> SeamCheck or None`, `seam_check_ok(result, cfg)` |
| `studio.render.engines` | `PlanarEngine(cfg)`, `BrowserEngine(send, cfg=None)` (both implement `RenderEngine`) |
| `studio.render.window` | `window_geometry(camera, pose, cfg, margin_px=0) -> WindowGeometry`, `window_camera(...)`, `tv_image_from_window(...)`, `camera_view_from_window(...)`, `camera_depth_from_window(...)`, `depth_from_position(position, pose, cfg)`, `render_planar_window(scene, pose, geometry, cfg, *, folder=None, size=None)` (pure-Python reference) |
| `studio.render.blender` | `BlenderEngine(cfg)`: `available()`, `ensure_blend(id)`, `render_window_sequence(...) -> SequenceResult`, `load_window_frame(result, i)`, `render(...)` (`RenderEngine`); `read_exr(path)`, `read_position_exr(path)`, `find_blender(cfg)` |
| `studio.render.loops` | `post_window_sequence(result, CalibrationArtifacts, cfg, workers=None, ...) -> PreparedBackdrop`, `encode_tv_loop(frames, path, fps, cfg)`, `decode_video(path)`, `check_seam_motion(...)`, `check_loop_closure(...)`, `find_reusable_render(...)`, `window_blur_chain(...)`, `chroma_round_trip(rgb_u8, full_range, phase)`, `render_parallax_px(...)`, `pose_reusable(...)`, `relight_reusable(a, b, cfg)` |
| `studio.orchestrator.sync` | `ClockModel`, `FrameClockMap`, `LoopClock`, `display_to_capture_latency(samples, fps)`, `PlateIndexSelector(frames, fps, cfg, *, loop_clock, frame_clock, latency_s, thumbs, thumb_mask, exclusion, now)` |
| `studio.compositing` | `Compositor(plate, cfg, noise_model=None, seed=0).compose(frame) -> uint8`, `Recorder(path, width, height, fps, cfg).write(image, t=None)`, `PreviewStream` |
| `studio.simulation` | `VirtualStudio(cfg, truth=None, seed=0)` (also `play_loop(frames, fps, start_time=None, *, pattern_id)`, `last_loop_index`, `tv_loop_frame(t)`, `ping_exchange(t)`, `capture_hdr_at_head(width)`, `capture_brackets(...)`), `SimulatedSource(studio)`, `SimulatedDisplay(studio)` |
| `studio.orchestrator` | `create_app(cfg, mode) -> FastAPI`, `Session`, `CalibrationSequence(..., blender_engine=None, clock=None)`, `Storage`, `Distributor`; `tv.SimulatedLoopDisplay(studio, cfg)` (simulation display that plays loops and stands for the TV page clock) |

Interfaces exchanged with the orchestrator (protocols in `studio/contracts.py`):
- `FrameSource`: `open()`, `read() -> Frame or None`, `close()`.
- `Display`: `async show(image_rgb_uint8, pattern_id) -> None` (returns once the TV acknowledged the display).
  Real: TV page over `/ws/tv`. Simulated: `SimulatedDisplay`.
- `RenderEngine`: `async render(scene_id, view, camera, pose, margin_px=0) -> (rgb float, depth)` (`margin_px`: TV-view
  guard band). Real: TV page (`render.request`).
  Reference: `studio.render.planar`.
- Optional display capabilities (TV page and `SimulatedLoopDisplay`): `async play_loop(url, frames, fps, first_image=None)
  -> loop id` (BACKDROP_ID when what the camera films is a still frame 0), `async idle()`, `loop_clock` (a `LoopClock`),
  and `server_time()` (the server clock of the acknowledgements; in simulation the studio frame clock, which
  `CalibrationSequence` then uses for the display-to-capture latency and the frame receive times).

## 6. Scene format (`scenes/<id>/scene.json`)

Described in `scenes/FORMAT.md` and typed in `web/src/shared/scene-types.ts`. Fixed points:
- coordinates in metres in the **TV frame**; the backdrop is at Z < 0; the extension sees what is above the TV, so every
  scene has content up to at least 1 m above the top of the active area;
- colours as encoded sRGB hex; no large area below `scenes.min_lstar` (panel reflections);
- primitive objects (`box`, `plane`, `cylinder`, `sphere`, `image`, `text`, `group`) and `gltf` slots (future Pixal3D
  models), each with a primitive `fallback` shown while the model does not exist;
- `key_light.direction` is used to place the ring light (same side).

## 7. WebSocket and HTTP protocol

Types in `web/src/shared/protocol.ts` (browser side) and `studio/contracts.py` / `studio/orchestrator` (Python side).
All messages are JSON `{ "type": "...", ... }`.

- `/ws/tv` (TV page) — server → TV: `tv.show_image {id, url}`, `tv.show_scene {scene_id, camera, pose, tv}`,
  `tv.idle {}`, `render.request {job_id, scene_id, view, camera, pose, tv, width, height}`,
  `tv.play_loop {id, url, frames, fps}`, `tv.pong {page_time_ms, server_time}`;
  TV → server: `tv.ready {width, height, dpr, fullscreen}`, `tv.shown {id, page_time_ms}` (`page_time_ms`: the frame
  that presented the image, `performance.now()`), `render.done {job_id}` (the result is sent as
  POST `/api/render/{job_id}`: PNG colour + little-endian float32 depth), `error {message}`,
  `tv.loop_frame {id, index, media_time, page_time_ms}`, `tv.ping {page_time_ms}` (§12). Every `page_time_ms` of
  `tv.shown` / `tv.loop_frame` is a PRESENTATION time (one time reference): `expectedDisplayTime` for the `<video>`
  loop, and for what the page draws in a requestAnimationFrame callback (patterns, the WebCodecs loop) the rAF time
  plus one measured vsync (`presentationTimeMs`, `web/src/tv/loop-sync.ts`).
- `/ws/pilot` (laptop) — server → pilot: `state {...}`, `instruction {text, level, step}` (already translated to
  the session locale, initially `ui.locale`), `light {color}`, `alert {code, text}`, `measurements {...}`,
  `ready_to_shoot {}`; pilot → server: `command {name, args}`. Blocking alerts are tracked by code
  (`Session.active_alerts`): when their cause is gone (TV page back full screen with the backdrop, stream back,
  relay back, camera format right again) the alert is cleared (`alert.clear` event), and once none is left the
  session returns to its state before the alerts and to the light requested before them. Commands: `calibrate_lens`, `capture_lighting`,
  `lighting_test {scenes?}`, `calibrate`, `recalibrate`, `shoot`, `stop`, `select_scene {scene_id}`, `confirm_step {key}`,
  `check {key: "battery" | "sd_card", value: bool}`, `set_locale {locale}` (re-sends the state and the last
  instruction in that language), `cancel` (stops the running long action: its waits return, a Blender render or a
  post-processing pool is stopped, our own processes only; never a take, use `stop`). While a take records, every
  long command (`calibrate_lens`, `calibrate`, `recalibrate`, `select_scene`, `capture_lighting`, `lighting_test`)
  is refused, by the pilot and again by `CalibrationSequence` (what the TV shows is recorded); a blocking alert
  during a take does not widen the allowed transitions.
  `render.request` carries `margin_px` (TV view guard band; width / height = resolution + 2 × margin).
  One TV page at a time: a second `/ws/tv` connection is closed with code 4002 (the page retries slowly), unless it
  connects with `?takeover=1` (key T on the TV page): the replaced page is closed with code 4001 and does not
  reconnect. On every `tv.ready` the server sends the last display message again (a reloaded page shows the
  backdrop again). Before showing a pattern the server checks `tv.ready`: width × height = `hardware.tv.resolution_px`
  and dpr = 1 (full screen, no scaling), else a translated instruction. The same check runs on EVERY `tv.ready`
  (`TVLink.on_ready`): a page that comes back without full screen while a backdrop is shown or an action runs raises
  the alert `tv_not_ready` (blocking during an action or a take) instead of the reconnection notice. The TV page
  never shows its warning banner over a pattern, a backdrop or a loop (only on its idle screen): it reports it to
  the server (`error`). Kiosk mode (`chrome --kiosk --start-fullscreen`) keeps the full screen across reloads. The TV link state is published in the
  `tv` measurement; a disconnection during a calibration or a take is a blocking alert.
- `/ws/relay` (laptop relay) → server: `relay.hello {camera, resolution, fps, measured_fps}` (sent again when the
  delivered resolution or rate changes; checked against the configuration), `relay.analysis {index, t, results}`.
  The relay state is published in the `relay` measurement (`connected`).
- `/ws/stream`: binary frames = 8-byte header (little-endian uint32 index, uint32 ms) + JPEG. Refused with close
  code 4003 when `capture.source` is not `relay` (the relay stops instead of reconnecting).
- **Access key** (`studio.orchestrator.access`): every `/api/*`, `/ws/*`, `/stream/*` and `/scene-files/*` request
  needs the key of the server (`network.require_token`): cookie `studio_token` (HttpOnly, SameSite=Strict), query
  `?token=` or header `X-Studio-Token`. `python -m studio serve` prints the page addresses with `?token=...`;
  opening one sets the cookie and redirects to the address without it; the relay keeps it in the query of its URLs
  (`--server "http://IP:8765/?token=..."`). The key is random, kept in `network.token_file` (`data/`, not
  committed) across restarts, or fixed by `network.access_token`. A request whose `Origin` is not the server's own
  (or one of `network.allowed_origins`, the Vite dev server) is refused (HTTP 403, WebSocket close 4401 before
  accept), and POST `/api/command` requires `Content-Type: application/json` (no cross-site "simple" request).
- `capture_lighting`: with `{paths, times}` merges and analyses one bracket set (ring-light advice); with
  `{transport: true, folder?}` (default in simulation) measures the room + TV light transport (§13), solves the
  relighting of the selected Blender scene and prepares that backdrop again when a calibration exists.
- HTTP: `/api/state`, `/api/config`, `/api/scenes`, `/api/scenes/{id}`, `/api/calculator`, `/api/command`,
  `/api/patterns/{id}.png` (also the lighting images, ids 1000 + i and 1100 + i), `/api/tv/current.png`,
  `/api/backdrops/{scene}/{stamp}/{tv_loop.mp4 | tv_frame0.png}` (HTTP range requests: 206), `/api/render/{job_id}`,
  `/api/lighting/brackets`,
  `/api/i18n/{locale}`, `/stream/preview.mjpg`, static `/scene-files/` (scenes folder).
  POST `/api/lighting/brackets`: multipart, one `files` part per image (in order) and an optional `times` field
  (without it, the exposure times are read from the EXIF of the photos: upload button of the pilot page) (JSON list of
  exposure times in seconds), at most `network.max_upload_mb` (413 above, 411 without Content-Length). While a TV
  light capture waits for a burst (`FolderHDRProvider.waiting_for`), the photos are written into its folder and the
  answer is `{assigned_to: <capture name>, folder, files}`; otherwise (or with `purpose=ring_light`) they are merged
  and analysed for the ring-light advice (`assigned_to: null`).
  Pages: `/tv`, `/pilot`, `/calculator`, `/gallery`.

## 8. Stored calibration

`data/calibrations/<YYYYMMDD-HHMMSS>/calibration.json` + `data/calibrations/latest.json`, model `Calibration` of
`studio/contracts.py` (version 2: input-domain per-channel gain, seam correction, measured optics; an older
calibration is ignored and must be redone). Large arrays (LUT, gain map, seam correction, mask, plate) are sibling
files (`.npy`, `.cube`, `.png`) referenced by relative path. `optics`: focus_m, tv_distance_m, sigma_per_coc and their
sources, measured panel blur; `seam_edge_offset_px`: lit edge minus computed seam.

## 9. Simulation

`studio.simulation` is a virtual studio **independent from the estimators**: its own projection, its own ground truth
(pose, K, distortion, non-linear colour transform with channel crosstalk, blur, vignetting, noise, optional flicker
bands, latency in frames). The simulated world departs from the configuration where the estimators must measure:
the camera stands 25-35 cm closer than `setup_assumptions` (focus distance), the true f-number is 0.8 × the
configured one, the panel has a per-channel tint and a viewing-angle gamma shift towards its top edge, and an
optional HDMI overscan (`GroundTruth.overscan`). It must import neither `studio.geometry`, `studio.color`, `studio.render`,
`studio.analysis` nor `studio.capture` (only `studio.config`, `studio.contracts`, `studio.image_io`,
`studio.patterns.layout`).
The end-to-end test `tests/test_end_to_end.py` (lens calibration by moving the simulated camera, full empty
calibration with the probe in place, backdrop on `tests/scenes/e2e-planar`, two recalibrations) requires: camera
centre ≤ 5 mm and angles ≤ 0.2° from the truth, seam ≤ 1 px, probe ≤ 1 cm, cross-validated LUT ΔE2000 < 2, green light;
the composite (filmed TV + extension) against `VirtualStudio.expected_camera_view` gives a mean ΔE2000 < 2 in 40 px bands
just below and just above the seam, with no colour step (< 0.6) between them, and the same detail (edge energy of a
striped wall just behind the panel, within a factor 1.25) on both sides and against reality; the recalibration with the
presenter seated passes `seam_match`; the ring light lighting the screen is caught by the recalibration.

## 10. Language

All code, identifiers, comments, docs and default UI text are **English** (public repository). Presenter-facing strings
go through `studio.i18n.tr()` (Python) and `t()` from `web/src/shared/i18n.ts` (web); translations in `locales/*.json`
(`locales/fr.json` for shared strings, `locales/fr/<module>.json` per module). `tools/check_i18n.py` (run by
`tests/test_i18n.py`) lists the English strings of the code and reports missing, unused and inconsistent French
entries.

## 11. Realistic backdrops rendered with Blender

Final backdrops are full 3D scenes rendered by **Blender** (Cycles on the AMD GPU through HIP, or EEVEE for fast
drafts). three.js stays for mockups, the gallery and live previews. Blender's Python cannot import `studio`
(no numpy/opencv/pydantic guarantees): everything that runs INSIDE Blender lives in the top-level package
`blender/vs_blender/` and receives its inputs as a JSON job file.

### Axes
- Blender world `(x, y, z) = (X_tv, −Z_tv, Y_tv)`: a proper rotation, identical to Blender's glTF Y-up → Z-up import,
  so Pixal3D `.glb` props import with the same convention. The panel is the Blender plane `y = 0`, the backdrop is at
  `y > 0`, the camera at `y < 0`, the floor at `z = Y_floor`. Scenes are authored directly in metres in this frame.

### One render per frame: the extended window
Both views share the same eye C, so Blender renders **one image per frame**: an off-axis view from C through an
**extended window** of the panel plane Z = 0, sampled at the TV pixel pitch (`WindowGeometry` in `studio/contracts.py`).
The window is the bounding box of (active area ∪ footprint of the camera frustum on Z = 0) plus a guard margin
(`render.tv_guard_sigmas` × the largest blur sigma, in TV pixels); it extends above the panel to cover everything the
camera sees above the TV. Then, in Python (`studio.render.window`):
- the **TV image** is the crop of the window to the active area (plus the margin used by the blur);
- the **camera view** is the window warped by `H_tv_to_cam` (window pixel → TV pixel by the integer offset (u0, v0)),
  then distorted — exact, because every ray from C crosses the plane Z = 0 (objects in front of the plane included);
- depth per pixel comes from the position pass: `z = (R·X_tv + t)_z`.
Both sides of the seam therefore come from the same samples (no EEVEE screen-space, denoising or sampling differences
between two frusta). The three.js engine keeps its two renders for live previews.

### Blender camera (must be verified numerically by a test render)
- Blender camera at C, axes aligned with the TV frame (looking towards −Z_tv: Blender camera +X = X_tv, +Y = Y_tv,
  −Z = −Z_tv), resolution = window size, focal length, sensor fit and `shift_x/shift_y` chosen so that window pixel
  (i, j) (OpenCV convention) sees the TV-plane point of TV pixel (i + u0, j + v0) (off-axis projection by lens shift).
- **Mandatory test** (`tests/test_blender_cameras.py`, skipped if Blender is missing): render tiny emissive spheres at
  known 3D points and compare their centroids to the TV-plane intersection of the ray from C (window pixels) AND, after
  the warp, to `studio.geometry.pose.project_tv_points` (camera pixels): ≤ 0.1 px.
- Blender depth of field is OFF: blur is applied in Python (`studio.render.post`), with the same model on both sides of
  the seam. Colour management: view transform "Standard", look None, exposure 0, gamma 1, sRGB display; colour saved as
  16-bit PNG (encoded sRGB). Geometry is read from the **Position pass** (world coordinates, OpenEXR float32); Python
  converts it to the TV frame and computes the camera depth `z = (R·X_tv + t)_z` (background: `render.infinite_depth_m`).
  The installed OpenCV 5.1 wheel has no OpenEXR codec at all: position passes are read by
  `studio.render.blender.read_exr` / `read_position_exr` (scanline EXR, NONE/RLE/ZIPS/ZIP, HALF/FLOAT), never by
  `cv2.imread`. EEVEE (presets `draft`, `preview`) stores the pass in half floats (about 0.25 mm near the panel, 4 mm
  at 5.5 m); Cycles stores float32 (0.002 mm). The world background is exactly (0, 0, 0) in the pass.
- Tested with **Blender 5.3.0** only (the 4.x compositor branch of `vs_blender.io_utils` is untested); engine ids
  `BLENDER_EEVEE` and `CYCLES` (HIP on the AMD GPU).
- Python side: `studio.render.blender.BlenderEngine(cfg)`:
  `render_window_sequence(scene_id, camera, pose, frames=None, preset="draft"|"final"|"preview", relight=None)
  -> SequenceResult` (renders the extended window, frames default to the scene loop) and `render(...)` (the
  `RenderEngine` protocol: frame 0, returned as the requested view through `studio.render.window`). Executable, device
  and presets come from `render.blender`. Blender processes are started with `subprocess` and only those processes are
  ever stopped (never by name: the presenter may have Blender or ComfyUI open). `render.blender.timeout_s` is an
  inactivity timeout (no output from Blender for that long), not a cap on long loops; a preset may set its own
  `timeout_s` (draft / preview: minutes). `BlenderEngine.cancel()` (pilot `cancel`, server shutdown) stops the
  running job at once (its own process only).

## 12. Animated backdrops (seamless loops)

- A scene may declare a Blender section in `scene.json`:
  `"blender": {"blend": "scene.blend", "build": "build.py", "loop_frames": 250, "fps": 25,
  "relight": {"key_light": "KEY_LIGHT", "world": true, "azimuth_range_deg": [-60, 60], "elevation_range_deg": [10, 60]},
  "preview": "preview.png"}`.
  `build.py` (run inside Blender with `blender/` on `sys.path`) recreates `scene.blend` from the toolkit, so scenes stay
  reproducible and reviewable as code. The three.js fields of the scene remain for the gallery mockup.
- **Seamless loops**: every animation is periodic with period `loop_frames` (procedural periodic motion: sums of
  sines, noise sampled on a circle in time; no non-periodic simulation unless baked and cross-faded). Frame
  `loop_frames` equals frame 0. Loop index i is the Blender frame `scene.frame_start + i`, so build scripts key their
  loops on `frame_start .. frame_start + loop_frames`.
- **Motion rules**: no people. Slow ambient motion (flags, bunting, foliage, clouds, light flicker, distant birds).
  In a band of `animation.seam_calm_band_px` camera pixels around the seam, the image motion between consecutive frames
  stays ≤ `animation.seam_max_motion_px_per_frame` (checked by `studio.render.loops.check_seam_motion`).
- **Preparation** after a calibration (`CalibrationSequence.prepare_backdrop`): render the window sequence
  (Blender, one image per frame), post-process each frame (in parallel processes) (`window_blur_chain`, one blurred
  window for both sides of the seam: the added blur σ_add(Z) on the whole window with ONE depth-layer partition,
  quantised to 8 bits; TV image = its crop; extension = the same window through the video's chroma path
  (`chroma_round_trip`: 4:2:0 2 × 2 means, bilinear centre-sited upsampling, blocks on TV pixel (0, 0)), then the
  panel blur σ_panel as a uniform Gaussian in TV pixels, so that the window is band-limited BEFORE the camera
  samples it (no aliasing above the seam only), then the warp, distortion, gain, seam correction, LUT) and store
  `data/backdrops/<scene>/<calibration-stamp>/`: `tv_loop.mp4` (TV view, played by the TV page), `plates.npy`
  (uint8 memmap `(N, rows, width, 3)` covering the rows where the extension mask is non-zero and, below them, down to
  the seam band `compositing.seam_check_band_px` used by the closed-loop seam check; `mask_rows.npy` is 0 there),
  `thumbs.npy` / `thumb_mask.npy` (expected filmed-TV thumbnails for the sync refinement), `plates_meta.json` (row
  offset, fps, frames, pose used, timings, seam-motion and closure reports). A static backdrop is a loop of one frame
  (same code path; `tests/test_end_to_end_animated.py` checks it reproduces the static plate).
  Render folders: `<backdrops>/<scene>/renders/<stamp>-<id>-<preset>/` (`job.json`, `blender.log`, `sequence.json`,
  `frame_<i>.png` 16-bit sRGB, `frame_<i>_position.exr`).
- **Reuse**: a window render depends on the camera centre only (not on the rotation: the window must still contain
  the camera field, checked apart), and the seam does not depend on it (TV image and plate come from the same
  render). It is reused when the parallax of the centre shift is within `animation.reuse_max_parallax_px`
  (`studio.render.loops.render_parallax_px`: worst displacement, in TV pixels, of the scene seen through the window
  border, for depths from 2 cm behind the panel to infinity, divided by the camera blur at that depth, at least
  1 px) and its relighting is within `animation.relight_reuse_angle_deg` / `relight_reuse_cct_k` /
  `relight_reuse_intensity_rel` of the wanted one (never an exact quantised key). The TV loop is reused with the same
  parallax test; the plates need the exact pose. When a render is not reused the console says how far the nearest
  one is. A new "measured" relighting within those tolerances of the loop on the TV keeps that loop. Window renders
  are pruned after each render: `animation.keep_renders` most recent per scene, plus those a prepared backdrop uses;
  a render is refused before it starts when the disk cannot hold it (about 5 bytes per window pixel per frame).
- **Video colour path**: the LUT is measured with PNG patterns, so the TV video must be colour-transparent:
  `studio.render.loops.encode_tv_loop` converts RGB → Y'CbCr in numpy (BT.709 matrix, exact rounding, 4:2:0 from
  2 × 2 means; swscale doubled the error), H.264 yuv420p, full range, BT.709 primaries and matrix, transfer tagged
  `iec61966-2-1` (sRGB: a colour-managed browser applies no tone change), centre chroma, no B-frames, one GOP per
  loop; round-trip test (encode → decode with ffmpeg honouring the tags → mean ΔE2000 < 0.5 on the patch grid).
  The browser side is checked on the rig with `tv.html?selftest=video&url=…/tv_loop.mp4&png=…/tv_frame0.png`.
  The chroma loss of 4:2:0 cannot be measured by the LUT (flat patches): the extension gets the same loss
  (`chroma_round_trip`, assumed bilinear centre-sited upsampling in the browser; `decode_video`, which the simulator
  shows, uses the same filter, within one code value). Option `animation.patterns_via_video` displays
  the calibration patterns through the same video path when needed.
- **Playback and sync**: server → TV `tv.play_loop {id, url, frames, fps}` (pixel-exact, looping);
  TV → server `tv.loop_frame {id, index, media_time, page_time_ms}` about every 0.5 s (from
  `requestVideoFrameCallback`) plus a clock ping `tv.ping {page_time_ms}` / server → TV `tv.pong {page_time_ms, server_time}`.
  `page_time_ms` is `performance.now()` (ms) for both; in `tv.loop_frame` it is the PRESENTATION time of frame
  `index` (`expectedDisplayTime`; the rAF time in the WebCodecs fallback). Loop ids are negative and new for every
  start (−1001, −1002…), so late reports of a previous loop are ignored; the start is acknowledged by `tv.shown {id}` or
  the first `tv.loop_frame {id}`. A `tv.play_loop` sent again for the same url / frames / fps (every `tv.ready`) does
  not restart the video: the page adopts the new id and reports at once. The server only uses the one-way `tv.ping`
  receive times (lower envelope).
  The server keeps a clock model (page time ↔ server time, loop index ↔ time). For each camera frame the compositor
  uses the plate of the loop index displayed at `capture_time − display_to_capture_latency` (latency measured during
  calibration from code appearance times: `tv.shown` presentation time through the page clock model, against the
  server time of the first frame showing the code), refined by matching the filmed TV area (low resolution) against the expected
  TV appearance of the candidate frames in a ±`animation.sync_search_frames` window. The latency is stored as the
  calibration array `display_latency` ([latency_s, spread_s, count]); it includes one frame-transport delay, which
  `FrameClockMap` includes too (they cancel). Patterns and loop frames report the same time reference (presentation
  time, §7), so the latency measured on the patterns applies to the loop. Per-frame sync check while shooting
  (`PlateIndexSelector.sync_report`): the histogram of (matched − predicted) loop index over every refined frame; a
  share of non-zero offsets above `animation.sync_max_offset_share` (after 50 frames) raises the `plate_sync` notice
  (a fractional-frame bias is never folded into the correction).
- **Simulation**: `studio.orchestrator.tv.SimulatedLoopDisplay` decodes `tv_loop.mp4` and plays it in the virtual
  studio (`VirtualStudio.play_loop`, loops up to `SIM_LOOP_MAX_FRAMES` = 50 frames; longer ones are filmed as a still
  frame 0), and delivers the simulated page's `tv.ping` / `tv.loop_frame` messages at their arrival time on the studio
  clock, which is the server clock in simulation. `tests/test_end_to_end_animated.py` runs the whole chain on an
  8-frame loop (plate index exact on every frame, the wrap included).

## 13. Light: room + TV, relighting

- Lighting capture at the head position = HDR brackets of the 360° probe (folder mode; SDK later). Equirect
  handedness `lighting.mirror` (default true: a standard export, longitude growing towards the viewer's right, −X
  when the centre faces the camera); every transport checks it (the left column of zones must light from −X:
  `tv_light.check_handedness`) and refuses mirrored captures with the value to set; the transport stores the value
  it was checked with (`equirect_mirror`) and is not loaded with another one. The simulator synthesises the standard
  export handedness.
- Folder mode (`FolderHDRProvider`): for each capture, the files already there are ignored; a burst is used once
  complete (`lighting.aeb_brackets` photos, 0 = the count of the first burst) and unchanged for
  `lighting.burst_settle_s`, and not when its EXIF capture time is before the TV showed the image (camera clock
  offset bounded by the first capture); timeout `lighting.capture_timeout_s`. The pilot's upload and the relay's
  `--x5-folder` uploads reach it (§7). A failed capture reaches the pilot (step detail + alert) and the captures
  already merged are kept: the next `capture_lighting {transport: true}` resumes at the first missing image
  (`restart: true` starts again).
- The **TV is a light source** that changes with the backdrop. TV light transport is measured with captures while the TV
  shows black (room only), then white at level `lighting.tv_zone_level` in each zone of a `lighting.tv_zones` grid.
  `T_k = HDR_k − HDR_black` (linear, clipped ≥ 0), `room = HDR_black`. Stored as `TVLightTransport`
  (`data/lighting/<stamp>/transport.npz` + JSON).
- **Prediction** for a TV image I (decoded to linear): `HDR_pred = room + g · Σ_k (mean_lin(I in zone k) / dec(level)) · T_k`
  (per channel; dec(level) = the linear value of the encoded zone level, 0.521 for 0.75), then `analyze_hdri(HDR_pred)`;
  also the irradiance on the presenter (front / back / top / left / right; left = −X and right = +X as seen from the
  camera).
- **Brightness limiting** (ABL): additivity ratio = (full_white − black) / Σ_k (HDR_k − black) integrated over the
  sphere; below `ADDITIVITY_MIN_RATIO` = 0.9 the panel limits its power: g(APL) = min(1, ratio / APL) (constant-power
  law, `abl_max_apl` in transport.npz) and an alert is sent. The full-white capture is at the zone level, so a limit
  that only starts above that picture level is not detected (simulated: none detected with a limit at 55 % of full
  white, the sky test image then over-predicts the TV light by 13 %).
- **Orchestrator**: pilot command `capture_lighting {transport: true}` → `CalibrationSequence.capture_tv_light`
  (black, the 3 × 2 zones and full white on the TV with display ids 1000 + i, one HDR each; simulation: the virtual
  studio's own head HDRI, stored under `<lighting_folder>/simulation/`), then the relighting of the selected Blender
  scene, kept in `CalibrationSequence.relight` and passed to `render_window_sequence` by `prepare_backdrop` (solved again
  for another scene). Command `lighting_test {scenes?}` → `CalibrationSequence.lighting_test` (display ids 1100 + i).
- **Relighting** (room → backdrop): `studio.lighting.relight.solve(room, transport, scene, cfg) -> RelightParams`
  (key light direction in the TV frame, colour temperature, intensity, ambient colour/intensity). The backdrop key light
  follows the measured key light on the presenter (the ring light), within the scene's allowed range
  (`blender.relight` limits in the scene). Fixed-point iterations (backdrop → TV light → presenter light), at most
  `lighting.relight_iterations`, using low-resolution previews. Applied inside Blender through the scene's `KEY_LIGHT`
  object and world (`blender/vs_blender/relight.py`).
- The reverse advice (backdrop → room: where to put the ring light) stays available (`studio.lighting.advice`).
- **Validation protocol** `python -m studio lighting-test --scenes A,B,C`: shows each backdrop on the TV, asks for a
  probe capture (folder mode), compares measured and predicted lighting (direction error, intensity ratio, CCT
  difference, per-zone residual) against `lighting.test_thresholds`, writes `data/lighting/tests/<stamp>/report.md`.
- The simulator synthesises the head-position HDRI itself (room lights + TV as an area light emitting the displayed
  image), independently of `studio.lighting`.
