# In-camera TV studio

**LED-wall virtual production, scaled down to a living-room TV and a pocket camera.** A 75" TV shows a 3D backdrop
rendered from the camera's exact viewpoint, and the area above the TV is filled live with the rest of the same set.
No green screen, no keying, made for vertical (9:16) short videos.

<table>
  <tr>
    <td align="center" width="28%"><img src="scenes/fanfa-arena-balcony/preview.png" alt="Camera view of the arena balcony backdrop, 9:16"></td>
    <td align="center" width="28%"><img src="scenes/cartes-hemicycle-gallery/preview.png" alt="Camera view of the hemicycle gallery backdrop, 9:16"></td>
    <td align="center"><img src="scenes/fanfa-arena-balcony/tv_preview.png" alt="TV image of the arena balcony backdrop, 16:9"></td>
  </tr>
  <tr>
    <td align="center"><sub>Camera view, festival set</sub></td>
    <td align="center"><sub>Camera view, civic set</sub></td>
    <td align="center"><sub>What the TV shows (festival set)</sub></td>
  </tr>
</table>

**Highlights**

- **Automatic calibration through the camera**: patterns shown on the TV are filmed and measured for geometry, colour
  (3D LUT), blur and grain, so the junction between the filmed TV and the rendered extension disappears.
- **Animated 3D sets**: Blender scenes rendered as seamless loops; the compositor matches every camera frame with the
  loop frame that was on screen.
- **The TV as a light source**: its light on the presenter is measured so the backdrop lighting follows the room.
- **Tested without hardware**: a simulated studio, independent from the estimators, validates the whole pipeline end
  to end.
- **Full stack**: Python (OpenCV, colour-science, FastAPI), a laptop relay, and TypeScript web pages (React, three.js)
  with a French / English interface.

## Overview

In-camera virtual production on a consumer TV, for vertical (9:16) short videos.

The presenter sits at a table in front of a 75" TV. The TV shows a backdrop rendered from the exact viewpoint of a
fixed camera, the way LED-wall stages work. The camera frames higher than the TV. The part of the image above the
TV's top edge is cut out and replaced, live, by the rest of the same backdrop rendered by the computer. This is the
**set extension**: no green screen and no keying. Before each shoot the software shows calibration patterns on the TV,
films them through the camera and measures geometry, colour, blur and grain. The goal is to make the junction between
the filmed TV and the extension (the **seam**) invisible. A green light tells the presenter they can start recording.

The camera is fixed, so there is no tracking and no heavy real-time engine. The backdrop is rendered once per
calibration, and per frame the compositor only blends the camera image with a precomputed plate.

Final backdrops are **animated 3D scenes rendered by Blender** as seamless loops (flags, foliage, clouds; never
people): the TV plays the loop as a video and the compositor picks, for every camera frame, the extension plate of the
loop frame that was on the TV. The TV is also measured as a **light source** on the presenter, so the backdrop's own
lighting can follow the room.

The first two use cases are a festival app (Fanfa, south-west France) and a neutral political-information app
(Cartes sur Table). Their backdrop proposals are in [`scenes/`](scenes/README.md).

> **Status: validated in simulation only.** Every part of the pipeline runs end to end against a virtual studio
> (`studio.simulation`) that is independent from the estimators. Nothing has run on the real TV, camera or network
> yet. See [Project status](#project-status) and [docs/HARDWARE_TESTS.md](docs/HARDWARE_TESTS.md).

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Reference hardware and other hardware](#reference-hardware-and-other-hardware)
- [Install](#install)
- [Quick start in simulation](#quick-start-in-simulation)
- [The four pages and the EN / FR switch](#the-four-pages-and-the-en--fr-switch)
- [Command reference](#command-reference)
- [Tests](#tests)
- [Project status](#project-status)
- [Documentation](#documentation)
- [License](#license)

## How it works

Three machines take part, plus the TV:

- **The camera** films the presenter and the TV in portrait (1080 × 1920, 25 fps) as a USB webcam (UVC).
- **The laptop** sits in front of the presenter. It runs the relay (`python -m relay`), which reads the camera, runs a
  few quick analyses on the raw frames before compression and sends the frames to the main PC. Its browser shows the
  pilot console (`/pilot`): instructions, the camera return, the status light and the commands.
- **The main PC** runs the orchestrator (`python -m studio serve`). It drives the TV over HDMI, runs the calibration,
  composites the live image and records the final video. The TV page (`/tv`) is a full-screen browser window on the
  HDMI output.

### Frame path

There is a single frame path. Calibration and recording read the same stream on the main PC, so the colour LUT is
measured on exactly what ends up in the video.

```
                       +----------------------------- laptop -----------------------------+
 camera --USB UVC-->   | relay (python -m relay)                                          |
 (portrait 1080x1920)  |   raw frame -> quick analysis (pattern code, flicker, moire)     |
                       |              -> /ws/relay  (JSON results)                        | ----+
                       |   raw frame -> JPEG -> /ws/stream (binary frames)                | ----+
                       | browser /pilot <-- /ws/pilot (state, instructions, light)        | <---+
                       |                <-- /stream/preview.mjpg (camera return)          | <---+
                       +------------------------------------------------------------------+    |
                                                                                               | network (1 Gb/s)
                       +---------------------------- main PC -----------------------------+    |
                       | orchestrator (python -m studio serve)                            | <---+
                       |   single ingest: studio.capture.create_source(cfg)               |
                       |     relay (default) | opencv (e.g. OBS virtual camera) | file    |
                       |       |                                                          |
                       |       +--> calibration (patterns, pose, LUT, blur, noise)        |
                       |       +--> compositor: out = frame*(1-m) + (plate+grain)*m       |
                       |       +--> recorder (ffmpeg, fragmented MP4) -> data/recordings  |
                       |       +--> camera return -> /stream/preview.mjpg                 |
                       |                                                                  |
                       | browser /tv, full screen <-- /ws/tv (patterns, backdrop,         |
                       |                              3D render requests)                 |
                       +------------------------------------------------------------------+
                                                        | HDMI, 3840x2160 @ 50 Hz
                                                        v
                                                       TV --(light)--> camera (closes the loop)
```

The TV shows a pattern, the camera films it, the relay forwards it and the main PC measures it. Every pattern carries
an ArUco code, so the software knows which frame belongs to which pattern despite the network delay.

### What the calibration produces

- **Geometry**: the pose of the camera relative to the TV, found from markers shown on the panel, which gives the exact
  seam line in the image.
- **Colour**: a 3D LUT "backdrop -> TV -> camera", a per-channel uniformity gain map and a correction for the top band
  of the panel near the seam. With these the rendered extension looks like the filmed TV.
- **Blur**: the focus distance and the panel blur. The backdrop on the TV gets only the depth blur the lens does not
  add itself, and the extension gets the full blur.
- **Grain**: the camera noise, reproduced on the extension.
- **Checks**: flicker, moire, reflections, washed-out blacks, head margin and a closed-loop comparison of the filmed
  backdrop with the plate just below the seam.
- **Sync** (animated backdrops): the display-to-capture latency, so that each camera frame gets the plate of the loop
  frame it filmed.

Then, per scene:

- **Animated backdrop** (scenes with a `blender` section): Blender renders one extended window per loop frame from the
  calibrated camera centre (both the TV view and the extension come from the same render), Python post-processes every
  frame in parallel (TV image with the added blur, extension plate with the full blur, LUT, gain and distortion) and
  encodes the TV loop video (`data/backdrops/<scene>/<calibration>/`).
- **TV light transport** (optional, 360 camera): room + TV light at the head position, used to relight the backdrop
  and to check the predicted lighting (`lighting-test`).

The full method and its maths are in [docs/CALIBRATION.md](docs/CALIBRATION.md). The contracts (coordinate frames,
pixel convention, colour model, protocol, API) are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Reference hardware and other hardware

`config/studio.yaml` is currently tuned for this rig:

| Role | Reference device | Used for |
| --- | --- | --- |
| TV | Xiaomi TV S Pro Mini LED 75" (2026), landscape | Backdrop and patterns, 3840 × 2160 over HDMI, 50 Hz |
| Camera | DJI Osmo Pocket 4P, 3x lens (60 mm equivalent), UVC webcam mode | Portrait 1080 × 1920, 25 fps, 1/50 shutter |
| Light probe | Insta360 X5 with a printed ArUco marker | HDR brackets at the head position; its marker gives the presenter's distance |
| Main PC | Desktop PC with an AMD GPU (no CUDA needed or used) | Orchestrator, TV output, compositing, recording |
| Laptop | Any Windows laptop on the same network | Relay and pilot console |
| Key light | Ring light at a fixed colour temperature | Lights the presenter from the side of the backdrop's key light |
| Sound | Wireless microphone, receiver on the main PC | Optional (`recording.audio`) |

### Adapting `config/studio.yaml` to other hardware

Every hardware value and every green-light threshold lives in `config/studio.yaml`. Values marked "unverified" in the
file are assumptions that the calibration measures or replaces where it can. A few operational defaults that do not
depend on the hardware stay in code, each in one named place: the sequence timeouts and counts (`DEFAULT_PARAMS` in
`studio/orchestrator/sequence.py`), the relay settings (`RelaySettings` in `relay/relay.py`, overridable under
`capture.relay`), the lighting analysis (`LightingSettings` in `studio/lighting/__init__.py`), the exposure advice
(`DEFAULTS` in `studio/analysis/exposure.py`) and the scene checker (`CHECK_DEFAULTS` in `scenes/check_scenes.py`).

Put machine-specific changes in `config/local.yaml` rather than editing the shared file. It is not committed, has the
same structure and is merged recursively over `studio.yaml`. For example:

```yaml
# config/local.yaml
ui:
  locale: fr                      # French on-set instructions
hardware:
  tv:
    active_bottom_height_m: 0.55  # measured at install
```

You can also point at another file with `python -m studio --config path/to/file.yaml ...`.

What to change for another rig:

| Section | Keys | Notes |
| --- | --- | --- |
| `hardware.tv` | `resolution_px`, `active_area_m`, `bezel_m`, `refresh_hz` | `active_area_m` is the lit area, not the diagonal: take it from the panel datasheet and check it with a tape. The pose and the seam depend on it directly. |
| `hardware.tv` | `active_bottom_height_m` | Height of the bottom of the lit area above the floor, measured at install. |
| `hardware.camera` | `resolution_px`, `fps`, `shutter_s` | Must match what the camera really delivers. The server checks the frame size and the measured frame rate and raises a blocking alert otherwise. |
| `hardware.camera` | `focal_mm_equiv`, `aperture_equiv`, `sensor_diagonal_equiv_mm` | Full-frame equivalents. They seed the blur model; the calibration then measures the panel blur. |
| `hardware.camera` | `focal_px_estimate` | Focal length in pixels at the configured resolution. It is only used until the lens is calibrated with ChArUco. |
| `hardware.camera` | `stream_rotation_deg` | Rotation that turns the delivered stream into portrait (0, 90, 180, 270). Apply it on one side only (see `relay/relay.py`). |
| `hardware.probe` | `marker`, `exclusion_radius_m`, `stand_radius_m` | The printed marker (dictionary, id, side in metres) and the area the probe hides. |
| `capture` | `source`, `opencv`, `relay`, `stream_timeout_s` | `relay` (built in) or `opencv` (any capture device on the main PC, for example an OBS virtual camera) or `file`. |
| `setup_assumptions` | heights and distances | Starting point for the Setup Calculator and the gallery. The calibration measures the real ones. |
| `network` | `host`, `port` | Address the orchestrator listens on (default `0.0.0.0:8765`). |
| `thresholds` | all | Green-light criteria. See [docs/CALIBRATION.md](docs/CALIBRATION.md) before you change one. |

Things the code assumes whatever the hardware:

- the TV is in landscape and the camera stream is in portrait;
- the presenter's head stays below the top edge of the TV (the seam), and the bottom of the TV is hidden by the table;
- the camera supports fixed manual exposure, white balance and focus in webcam mode. Without that, no LUT can hold
  (see [docs/HARDWARE_TESTS.md](docs/HARDWARE_TESTS.md)).

Before buying or placing anything, run the Setup Calculator (`/calculator` or `python -m studio calculator`) with your
numbers.

## Install

Developed on Windows 11 with Python 3.13 and Node.js. Commands are written for PowerShell, from the repository root.

1. **Python** 3.12 or later, in a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -e .[tests]
   ```

   Optional extras: `pip install -e .[body]` (MediaPipe face detection; an OpenCV fallback is used otherwise) and
   `pip install -e .[audio]` (sound capture on the main PC).

2. **ffmpeg** on the `PATH` of the main PC, for the final recording (H.264, crash-safe fragmented MP4, audio) and the
   TV loop videos of animated backdrops. Without it the recorder falls back to OpenCV (no colour tags, no audio, not
   crash-safe) and animated backdrops cannot be prepared.

   **Blender 5.x** (5.3.0 tested) for the animated backdrops, with its full path in `config/local.yaml`
   (`render.blender.executable`, see [docs/SETUP.md](docs/SETUP.md)). Cycles uses the AMD GPU through HIP
   (`render.blender.device`). Without Blender, scenes are rendered by the planar reference engine or the TV page.

3. **Web pages** (TV page, pilot console, calculator, gallery), built once and served by the Python server:

   ```powershell
   cd web; npm install; npm run build; cd ..
   ```

   Run `npm run build` again after changing anything in `web/` or adding a scene: the gallery bundles the scenes at
   build time.

The laptop needs the same repository and Python environment for the relay (`python -m relay`). It does not need the
web build.

## Quick start in simulation

The simulator replaces the camera, the TV and the room with a virtual studio, so you can run everything on one PC
without any hardware.

**1. A full calibration in the terminal** (no browser), then a backdrop:

```powershell
python -m studio calibrate --simulation --scene cartes-bright-library
```

This prints the progress pattern by pattern, then the verdict criterion by criterion, and writes the calibration to
`data/calibrations/<date>/`. It takes about a minute. The exit code is 0 when the result is "ready to shoot".

**2. The whole session from the pilot console:**

```powershell
python -m studio serve --simulation
```

Open the `http://localhost:8765/pilot?token=...` address the server prints (the access key is then remembered by
the browser; a **SIMULATION** badge shows in the header), then:

1. choose a scene in the **Scene** list. If a calibration is already stored (after step 1 above, for example), the
   backdrop is rendered right away: wait until the "Final backdrop on the TV" step is done;
2. press **Calibrate**. The console runs the empty-set calibration, renders the backdrop, "removes" the virtual probe,
   "seats" a virtual presenter and runs the short recalibration, which ends on the green light;
3. press **Shoot**, then **Stop**. The video is written to `data/recordings/`.

The virtual presenter is not a detectable person, so the head-margin criterion shows "not measured" in simulation.

**3. Animated backdrop and lighting in simulation:** in the same console, choose a scene with a Blender section
(`fanfa-arena-balcony`, `cartes-hemicycle-gallery`; Blender must be set in `config/local.yaml`, see
[docs/SETUP.md](docs/SETUP.md)) and press **Calibrate**: the console shows the render and preparation progress, then the
virtual studio plays the loop (loops up to 50 frames; longer ones are filmed as their first frame in simulation).
**Measure the TV light** and **Lighting test** run against the virtual studio's own head HDRI. Without the server:
`python -m studio light-transport --simulation` and `python -m studio lighting-test --simulation`.

**4. The Setup Calculator and the gallery:** open `http://localhost:8765/calculator` and
`http://localhost:8765/gallery`, or run `python -m studio calculator --gap 0.35 --distance 2.0`.

For a real session, see [docs/SETUP.md](docs/SETUP.md) and [docs/SESSION.md](docs/SESSION.md).

## The four pages and the EN / FR switch

The orchestrator serves four pages (from `web/dist`, so build them first):

| Page | Where it runs | What it does |
| --- | --- | --- |
| `/tv` | Main PC, full screen on the TV's HDMI output | Shows the patterns and the backdrop, and renders the 3D scene on request for the calibration (three.js). Keys: **F** full screen, **D** diagnostics panel, **L** switch EN / FR, **T** take over from another open TV page. |
| `/pilot` | Laptop, in front of the presenter | Pilot console: connection, session state, status light and current instruction, warm-up timer, camera return with the seam line, the **Commands**, **Steps** and **Criteria** panels, alerts, recording timer. Dark theme, readable at 2 m. |
| `/calculator` | Anywhere | Setup Calculator: from the heights and distances, gives where the head projects on the TV, the seam position, the panel blur against moire, and whether the table hides the bottom of the TV, with side and front views. |
| `/gallery` | Anywhere | Scene gallery: every backdrop as the camera and the TV will see it, with the seam, a presenter silhouette, the table, a luminance check, and sliders for the presenter-to-screen gap and the camera height. Works without the server under `npm run dev`. |

`/` redirects to `/pilot`. During development, `cd web; npm run dev` serves the same pages at
`http://localhost:5173/<page>.html` with hot reload, and forwards the API and WebSocket calls to the orchestrator on
port 8765.

**Language.** The whole interface is available in English and French:

- every page has an **EN / FR** switch (key **L** on the TV page). The choice is remembered by that browser;
- `?lang=fr` or `?lang=en` in a page URL forces a language;
- on the pilot console the switch also changes the language of the instructions the server sends;
- the default language of the session and of on-set instructions is `ui.locale` in the configuration (`en` or `fr`);
- the command line takes `--lang en|fr` before the sub-command, for example `python -m studio --lang fr calculator`.

The repository itself (code, comments, documentation) is in English. French strings are in `locales/fr.json` and
`locales/fr/*.json`, and `tools/check_i18n.py` reports missing or unused entries.

## Command reference

All commands run from the repository root with the virtual environment active.

| Command | What it does |
| --- | --- |
| `python -m studio serve [--simulation] [--port P] [--host H] [--log-level L]` | Start the orchestrator. Without `--simulation` it reads the real source from `capture.source`, and prints the page addresses and the relay command to run on the laptop. |
| `python -m studio calibrate --simulation [--scene ID] [--seed N]` | Full calibration in the simulator, without a browser. The real calibration always runs from `/pilot`. |
| `python -m studio calculator [--gap M] [--distance M] [--camera-height M] [--head M] [--table M] [--json]` | Setup Calculator on the command line. Defaults come from `setup_assumptions`. |
| `python -m studio patterns --out FOLDER` | Export every calibration pattern as PNG (plus `index.json`), for manual tests on the TV. |
| `python -m studio light-transport [--simulation] [--folder DIR]` | Measure the room + TV light transport at the head position (black, 6 white zones, full white; one bracket each from DIR, the 360 camera's export folder). |
| `python -m studio lighting-test [--scenes A,B,C] [--simulation] [--folder DIR]` | Lighting test: each backdrop on the TV, measured against predicted lighting; report in `data/lighting/tests/<stamp>/`. |
| `python -m relay --server "http://MAIN_PC_IP:8765/?token=..." [--camera N] [--backend dshow] [--x5-folder DIR] [-v]` | Laptop relay: camera, local analysis, stream to the main PC (copy the address the server prints: it carries the access key). `--x5-folder` watches the folder where the 360 camera's brackets are exported and sends them automatically (to the TV light capture that waits for them, else to the ring-light analysis). |
| `python scenes\check_scenes.py [ids] [--detail] [--preview DIR]` | Check the scenes: structure, L* of every colour, estimated luminance, extension band, seam, caption area. |
| `python scenes\pixal3d_props.py [--generate SCENE/OBJECT --image PATH --dry-run]` | List the 3D prop slots into `scenes/props_to_generate.md`; optionally generate one model (see [docs/SCENES.md](docs/SCENES.md)). |
| `python tools\check_i18n.py [--strict]` | Translation coverage of the Python and web strings. |

`python -m studio` also takes `--config FILE` and `--lang en|fr` before the sub-command. Every command has `--help`.

## Tests

```powershell
python -m pytest                          # Python: about 930 tests, about 12 minutes
cd web; npm test; npm run typecheck; cd ..  # web: 427 tests (vitest), then the TypeScript check
```

Tests that need Blender use `config/local.yaml` to find it and are skipped with a reason when it is missing; tests
that need ffmpeg are skipped the same way.

The Python suite covers each module against synthetic data and runs an end-to-end session in the virtual studio
(`tests/test_end_to_end.py`): lens calibration by moving the simulated camera, a full empty calibration with the probe
in place, a backdrop, two recalibrations. It requires the camera centre within 5 mm and 0.2° of the truth, the seam
within 1 px, the probe within 1 cm, a cross-validated LUT ΔE2000 below 2, the green light, and a composite that matches
the expected camera view on both sides of the seam with no visible colour or sharpness step.
`tests/test_end_to_end_animated.py` runs the same chain with an animated 8-frame loop played by the virtual studio
(display latency, TV page clock offset and drift): plate index within one frame on every frame including the loop
wrap, composite within ΔE2000 2 of reality on both sides of the seam at every loop phase. The simulated world
departs on purpose from the configuration where the estimators have to measure: the camera stands closer than assumed,
the f-number differs, the panel has a tint and a viewing-angle gamma shift, and HDMI overscan can be switched on.

The tests always load `config/studio.yaml` without `config/local.yaml`, so local overrides do not change them.

## Project status

**Validated in simulation only.** The full chain (patterns, capture, pose, seam, colour model, blur model, rendering,
plate, compositing, recording, pilot console, relay protocol) runs and passes its tests against the virtual studio and
synthetic data. None of it has met the real hardware yet.

What still needs the real hardware:

- **The phase-0 tests** in [docs/HARDWARE_TESTS.md](docs/HARDWARE_TESTS.md), first of all whether the camera keeps a
  fixed manual exposure, white balance and focus in UVC webcam mode. If it does not, the live approach does not work
  as designed.
- **Measured values instead of assumptions** in `config/studio.yaml`: bezel width, equivalent f-number, focal length
  in pixels (until the ChArUco calibration), height of the panel above the floor, audio offset (`recording.audio.offset_s`).
- **The TV**: the exact menu names for the settings to freeze, overscan off, local dimming fully off, flicker at 1/50,
  reflections of the room in the panel, and the viewing-angle shift near the top edge.
- **The network**: real frame rate, latency and stability of the relay over the laptop-to-PC link, and the JPEG
  quality that keeps the colour measurements valid.
- **The TV page**: full screen at 3840 × 2160, 50 Hz, with no browser scaling, and the three.js render service on the
  main PC's GPU. In simulation the backdrops are rendered by the Python reference engine unless a TV page is connected.
- **Presenter detection** on a real person (head margin, bottom of the TV hidden). MediaPipe is optional; the OpenCV
  fallback has not been tried on a real face.
- **Lighting capture** from real 360 camera exports: the bracket merge, the EXIF exposure times and the orientation
  convention of the exported panoramas (the `mirror` setting in `studio/lighting/__init__.py` is still to be
  confirmed). Direct control through the camera
  SDK is not implemented.
- **Timing**: the duration of a real calibration (the design target is 30 to 60 s for the empty-set sequence).

- **Animated backdrops on the real TV**: the video colour path in Chrome (`tv.html?selftest=video`), gapless
  looping, and the sync of the plates with real latency and clocks (docs/HARDWARE_TESTS.md, tests 10 and 11).
- **TV light**: brightness limiting of the panel, light additivity, and the lighting test with real 360 brackets
  (tests 12 and 13).
- **Blender render times** for the full loops (test 14): `final` (Cycles) loops take 8 to 23 hours per scene.

Not built yet:

- **Light-drift alert during a take.** The drift monitor can compare a grey card against the reference, but no
  grey-card area is configured yet, so only the "camera moved" check runs while shooting.
- **3D props**: the scenes have slots for Pixal3D models, but no model has been generated; the scenes render their
  primitive fallbacks.
- **Camera control from the PC**: the camera stays fixed and the software tells the presenter what to change on it.

## Documentation

| File | Contents |
| --- | --- |
| [docs/SETUP.md](docs/SETUP.md) | Physical installation, wiring, and the settings to freeze on the TV, the camera and Windows |
| [docs/SESSION.md](docs/SESSION.md) | Shooting day, step by step on the pilot console |
| [docs/CALIBRATION.md](docs/CALIBRATION.md) | What each pattern measures, the maths, the green-light criteria |
| [docs/HARDWARE_TESTS.md](docs/HARDWARE_TESTS.md) | Phase-0 hardware tests to run before anything else |
| [docs/SCENES.md](docs/SCENES.md) | Adding a scene, animated Blender scenes, and 3D props later |
| [blender/README.md](blender/README.md) | The Blender toolkit used by the scenes' `build.py` |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Contracts: frames, pixel convention, colour, frame path, protocol, Python API |
| [scenes/README.md](scenes/README.md), [scenes/FORMAT.md](scenes/FORMAT.md) | The backdrop proposals and the scene format |

## License

License to be chosen. Until a license file is added, no license is granted.
