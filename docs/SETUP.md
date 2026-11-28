# Setup: physical installation and settings to freeze

This page covers what to do once, when the studio is installed, and what to check before every session. The
shooting-day procedure itself is in [SESSION.md](SESSION.md). The hardware tests that come first, before you install
anything permanently, are in [HARDWARE_TESTS.md](HARDWARE_TESTS.md).

The numbers below are for the reference rig of `config/studio.yaml` (75" TV, camera on its 3x lens). For other
hardware, put your own values in the configuration (see the README) and let the Setup Calculator redo the geometry.

## 1. Geometry of the set

```
 side view (not to scale)

                 extension (rendered)            top edge of the TV = seam
         ...............................   <---- head stays below it, with a margin
        |                               |
        |            TV                 |     presenter            camera
        |   (backdrop from the camera   |       O                   [=]  ~1.15 m high
        |    viewpoint)                 |      /|\    table         |
        |_______________________________|      / \  ________        |
                 bottom hidden by the table       |        |        |
  floor ------------------------------------------------------------+------
        <---- gap g: 30-40 cm ---->< ------ camera to presenter: ~2.0 m ------>
```

- **TV in landscape.** The bottom of its lit area is about 0.53 m above the floor on the reference rig. Measure it and
  set `hardware.tv.active_bottom_height_m`.
- **Camera fixed** on a tripod, at about the presenter's eye height (1.15 m on the reference rig), facing the centre of
  the TV, level, about 2 m from the presenter. The colour of the panel shifts with the viewing angle, so stay close to
  its axis.
- **Presenter 30 to 40 cm from the screen.** Moire comes from the physical pixel grid of the panel, and only the
  optical blur of the lens hides it. At 2 m on the 3x lens the panel blur is roughly gap / 88 mm in TV pixels, so the
  minimum is about 18 cm for 2 TV pixels of blur and 26 cm for 3. Closer to the screen, the head projects lower on the
  TV, which leaves more margin under the seam. The calibration measures the real gap on the probe's marker and tells
  you to move the chair if needed.
- **Head below the seam.** The top of the head, projected from the camera onto the TV plane, must stay under the top
  edge of the screen with a margin. The software checks it live (`thresholds.head_margin_px`).
- **Bottom of the TV hidden.** The presenter's body crosses the bottom edge, so that edge can never be a seam. The table
  (or props on it) must hide it. The software checks it after seating.
- **A floor mark.** Put a piece of tape under the chair so that the presenter sits at the same place every session.
- **A real object on the table**, in the foreground, helps tie the real set to the screen.
- **Focus on the presenter**, never behind them.

Check your numbers before you place anything:

```powershell
python -m studio calculator --gap 0.35 --distance 2.0 --camera-height 1.15 --head 1.37 --table 0.75
```

or open `/calculator`. It gives where the head projects on the TV, the minimum screen-top height, the seam position in
the image, the panel blur against moire, whether the table hides the bottom of the TV, and installation advice.

## 2. Light

- **Ring light on the side**, on the same side as the backdrop's key light (each scene's `key_light`). The lighting
  step of the session tells you which side and roughly which angle (often about 35°).
- **Fixed colour temperature** for the whole session (for example 5600 K), fixed power.
- **Pointed at the presenter, never at the screen.** Light on the panel washes out the blacks of the backdrop and makes
  the seam visible. The black-screen test of the calibration catches it.
- **Daylight is the only source that drifts.** Shoot with the curtains closed or in the evening, and capture the
  lighting again between takes if the weather changes.
- **The laptop screen lights the face too.** Set its brightness once for the whole session (the pilot console is
  dark), and place the laptop just below the camera axis, out of frame, so that the presenter looks close to the
  lens. It can show in glasses.

The backdrop's lighting is baked. The lighting capture measures the room to advise where the ring light goes; it does
not change the backdrop.

## 3. Wiring and network

| Link | Connection | Notes |
| --- | --- | --- |
| Camera -> laptop | USB-C, UVC webcam mode, 1080 × 1920, 25 fps | The main PC never talks to the camera directly. |
| Laptop <-> main PC | Gigabit Ethernet preferred | Wi-Fi works as a maximum, not a guarantee: measure it (see HARDWARE_TESTS.md). |
| Main PC -> TV | HDMI 2.1, 3840 × 2160 at 50 Hz | The TV page is a full-screen browser window on this output. |
| Microphone receiver -> main PC | USB | The relay carries no audio: sound is recorded on the main PC (`recording.audio`). |
| 360 camera -> laptop or main PC | Exported photos | The brackets are uploaded from the pilot console, or picked up by the relay with `--x5-folder`. |

On the main PC, allow inbound connections to the orchestrator's port (`network.port`, 8765 by default) in the Windows
firewall, for the laptop's relay and browser.

## 4. Settings to freeze

Any setting changed between the calibration and the take makes the calibration wrong. Everything is manual and stays
put for the whole session. The guiding principle: **the camera stays fixed, and the PC adapts the image it shows on the
TV.** When a camera setting is wrong, the software sees it in the stream and says what to change (for example, lower
the ISO). The presenter changes it on the camera and runs the calibration again.

Menu names below are generic; the exact names on the reference TV have not been checked yet.

### Camera (on the camera's own screen)

- [ ] Zoom locked on the 3x lens; gimbal locked.
- [ ] 25 fps, shutter 1/50 (matches the 50 Hz mains and the TV refresh).
- [ ] ISO manual, fixed.
- [ ] White balance manual, a fixed value in kelvin.
- [ ] Focus manual, on the presenter's position.
- [ ] **Normal colour profile, not a log profile.** The calibration LUT does the colour matching, and the live preview
      then looks like the final video.
- [ ] Every automatic processing off: video HDR, automatic enhancements; sharpening at its minimum if it can be set.
- [ ] Webcam resolution 1080 × 1920 (portrait), as `hardware.camera.resolution_px`.

### TV

- [ ] One named picture mode, used only for the studio, in Game or PC mode, with an SDR input.
- [ ] Local dimming **off** (fully: check it, see HARDWARE_TESTS.md).
- [ ] Motion interpolation (MEMC) off.
- [ ] Dynamic contrast off.
- [ ] Noise reduction off.
- [ ] Ambient light and colour temperature sensors off.
- [ ] Sharpness 0.
- [ ] Overscan off (often called "just scan", "screen fit" or "full pixel"). The calibration checks that the lit top
      edge is where the geometry puts the seam (criterion `seam_edge`) and fails if the picture is zoomed.
- [ ] Note the backlight value and never change it.
- [ ] Warm the TV up for 20 to 30 minutes before calibrating. The pilot console has a timer (`session.warmup_min`).

### Windows (main PC)

- [ ] TV output at 3840 × 2160, **50 Hz**, consistent with the 50 Hz mains and the 1/50 shutter.
- [ ] RGB full range (in the GPU driver settings).
- [ ] Windows HDR off on the TV output.
- [ ] Display scaling at 100 % on the TV output, and the browser zoom at 100 %. The TV page reports its size and pixel
      ratio, and the server refuses to show a pattern unless it gets exactly 3840 × 2160 at a pixel ratio of 1.
- [ ] GPU scaling off.
- [ ] Sleep and screen saver off while the studio runs.

### Laptop

- [ ] Fixed screen brightness (automatic brightness off), dark theme.
- [ ] Sleep off while the relay runs.

## 5. Configuration for this machine

Create `config/local.yaml` (not committed) with what you measured or chose, for example:

```yaml
ui:
  locale: fr                      # on-set instructions in French
hardware:
  tv:
    active_bottom_height_m: 0.53  # measured
capture:
  source: relay                   # the default: frames come from python -m relay on the laptop
```

If the camera stream arrives in landscape, set `hardware.camera.stream_rotation_deg` (or `capture.relay.rotation_deg`)
so that the main PC turns it into portrait. Set it in one place only.

Blender (animated backdrops) is found through `render.blender.executable`; put its full path here, for example:

```yaml
render:
  blender:
    executable: "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"
    device: HIP                   # HIP (AMD GPU) or CPU
```

The software only ever stops the Blender processes it started itself (by their process handle): a Blender or other
tool you have open is never touched.

## 6. The probe marker

During the empty-set calibration the 360 camera stands where the presenter's head will be, with a printed ArUco marker
stuck on it or on its stand (`hardware.probe.marker`: dictionary `DICT_6X6_50`, id 0, 5 cm side). This one-off snippet
writes it as a PNG:

```powershell
python -c "import cv2; d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50); m = cv2.aruco.generateImageMarker(d, 0, 600); cv2.imwrite('probe_marker.png', cv2.copyMakeBorder(m, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255))"
```

Print it so that the black square (600 px of the image, without the white border) measures exactly 5 cm, or set
`size_m` to what you printed. Keep the white border around it; it must face the camera and lie flat.

## 7. Before every session

- [ ] Nothing moved: camera on its marks, TV, table, chair tape.
- [ ] The settings of section 4 are as you left them.
- [ ] Curtains closed or evening light.
- [ ] Ring light at its final position, power and colour temperature.
- [ ] Camera battery charged, enough space on the card (the console has two checkboxes for these, because the webcam
      stream does not report them).
