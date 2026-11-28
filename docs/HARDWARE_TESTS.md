# Phase 0: hardware tests to run first

Everything in this repository has been validated in simulation only. These tests decide whether the live approach
works on the real hardware, and most of them need no development. Run them before installing anything permanently,
and in this order: **test 1 can stop the project as designed.**

Tools marked *external* are not part of this repository: OBS Studio, iperf3, ffmpeg, the camera's own menus.

Before you start: install the repository (README, "Install"), build the web pages, and export the patterns so you
can show them on the TV by hand:

```powershell
python -m studio patterns --out data/patterns
```

This writes every calibration pattern as a 3840 × 2160 PNG (`calibration_*`, `lens_*`, `recalibration_*`) and an
`index.json` that describes them. Show them full screen on the TV with any image viewer, at 100 % with no scaling.

## Checklist

- [ ] 1. Camera keeps manual exposure, white balance, focus and zoom in UVC webcam mode
- [ ] 2. Camera controls reachable from the PC (UVC)
- [ ] 3. Hand test of the framing, moire, reflections and seam position
- [ ] 4. Flicker at 1/50 and 1/100
- [ ] 5. Local dimming fully off
- [ ] 6. TV page at 3840 × 2160, 50 Hz, no scaling
- [ ] 7. Network throughput and relay stability
- [ ] 8. Lighting capture from the 360 camera
- [ ] 9. Audio offset (once sound is enabled)
- [ ] 10. Video colour path of the TV loop in the browser
- [ ] 11. Gapless loop playback on the TV page
- [ ] 12. TV brightness limiting and light additivity
- [ ] 13. Lighting test with 3 or 4 backdrops
- [ ] 14. Blender render times on the main PC

## 1. Manual exposure in UVC webcam mode (the critical test)

**Question:** in webcam mode, does the camera stay on its 3x lens with exposure (shutter and ISO), white balance and
focus locked in manual? If it forces automatic exposure or white balance, the camera's response changes from one
second to the next and no LUT can hold.

**Procedure:**

1. Set the camera by hand on its own screen: 3x lens, 25 fps, 1/50, fixed ISO, fixed white balance in kelvin, manual
   focus, normal colour profile, every automatic enhancement off (see SETUP.md, "Settings to freeze").
2. Switch it to UVC webcam mode and plug it into the laptop.
3. Check that the camera is still on the 3x lens and that the settings are still the ones you chose. If the camera's
   app has to stay connected for webcam mode, note it.
4. Film a static scene: the TV showing a grey flat (`calibration_02_flat_18.png`, then `calibration_03_flat_50.png`
   from the exported patterns; check the names in `index.json`).
5. Watch the recorded level of the scene while you change the light **around** it without changing the scene in
   frame (switch a room lamp on and off, open the curtains), and while you switch the TV between the 18 % and 50 %
   flats.

**What automatic exposure looks like:** after a change, the level jumps, then drifts back over half a second to a few
seconds ("breathing"). With a truly fixed exposure, switching between 18 % and 50 % grey gives two stable levels that
do not creep, and a room lamp only changes what it lights directly. For white balance, watch the R / B ratio of the
grey flat: it must not drift when a warm or cold light enters the frame.

To read the numbers, any capture tool works. This short OpenCV script (save it outside the repository, run it with the
project's Python; **not yet tried on the real camera**) prints the frame size and frame rate the driver reports,
the driver's own exposure, white balance and focus values, opens the driver's property dialog (DirectShow), then
prints the mean R, G, B of the centre of the image twice a second for two minutes:

```python
import sys, time
import cv2

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1920)
cap.set(cv2.CAP_PROP_FPS, 25)
if not cap.isOpened():
    sys.exit("camera not opened")
print("size", cap.get(cv2.CAP_PROP_FRAME_WIDTH), "x", cap.get(cv2.CAP_PROP_FRAME_HEIGHT), "fps", cap.get(cv2.CAP_PROP_FPS))
for name in ("AUTO_EXPOSURE", "EXPOSURE", "GAIN", "AUTO_WB", "WB_TEMPERATURE", "AUTOFOCUS", "FOCUS", "ZOOM"):
    print(name, cap.get(getattr(cv2, "CAP_PROP_" + name)))
cap.set(cv2.CAP_PROP_SETTINGS, 1)   # DirectShow: opens the driver's property dialog
t0 = time.time()
while time.time() - t0 < 120:
    ok, frame = cap.read()
    if not ok:
        continue
    h, w = frame.shape[:2]
    centre = frame[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
    b, g, r = (float(centre[..., i].mean()) for i in range(3))
    print(f"{time.time() - t0:6.1f} s  R {r:6.1f}  G {g:6.1f}  B {b:6.1f}")
    time.sleep(0.5)
cap.release()
```

Pass the camera index as the argument (0, 1, ...). The values the driver reports for the automatic modes differ from
one driver to another, so do not judge on them alone: the levels over time are what matters. A property the driver
does not support usually reads 0 or −1, and setting it has no effect.

**If the test fails:** the fallback plan is to record inside the camera and composite afterwards, calibrating on the
recorded file. That workflow is **not implemented**: there is a file source (`capture.source: file`), but the
calibration expects to show each pattern and see it live. Nothing in this repository works around automatic exposure.

## 2. Camera controls from the PC

**Question:** can the PC read and set exposure and white balance through UVC? If so, the PC could correct the camera
later instead of the presenter doing it by hand.

**Procedure (external: OBS Studio on the laptop):** add the camera as a "Video Capture Device", right-click it,
**Properties**, then **Configure Video**. Note which sliders exist (exposure, white balance, focus, zoom) and whether
moving them really changes the image. The property dialog opened by the script of test 1 is the same driver dialog.

Not required for the current design (the camera stays fixed and the software tells the presenter what to change).
Remote control of the camera is not implemented.

## 3. Hand test: framing, moire, reflections, seam

Before running the software end to end, check the geometry by eye.

1. Run the calculator with your real numbers and note the seam position and the panel blur:

   ```powershell
   python -m studio calculator --gap 0.35 --distance 2.0 --camera-height 1.15
   ```

2. Show a backdrop image on the TV (any light, matte picture; see `/gallery` for the proposals), sit 30 to 40 cm from
   the screen and film yourself in portrait on the 3x lens from about 2 m.
3. Check:
   - **framing**: the top of the head stays below the top edge of the TV with a margin, and the table hides the
     bottom of the TV;
   - **seam position**: the top edge of the TV is roughly where the calculator puts it (about 28 % from the top of
     the image on the reference rig);
   - **moire**: show `calibration_*_moire_h.png` and `calibration_*_moire_v.png` (fine lines). Filmed with focus on
     you, they must come out as a uniform grey, with no beat pattern. Move away from the screen if they do not;
   - **reflections**: show the black pattern with the room lit as for a take. Look for lamps, windows or bright
     objects reflected in the panel, and for the ring light reaching the screen.

## 4. Flicker at 1/50 and 1/100

Show a grey flat (`calibration_*_flicker.png` or a flat) and film it at 1/50, then at 1/100, with the TV output at
50 Hz. Look for horizontal bands, still or rolling, in the camera image. 1/50 is expected to be clean; 1/100 shows
whether the backlight is modulated. The full calibration measures it (criterion `flicker`).

## 5. Local dimming fully off

In the TV menus, turn local dimming off, then check that it really is off: show the black pattern with a small white
area (for example the white flash in a window that does not fill the screen), and look for a halo around the white
area and for zones changing brightness when the content changes. With dimming on, the panel's response depends on the
image content and the LUT is wrong. Note the exact menu names: they are still unverified for the reference TV.

## 6. TV page at 3840 × 2160, 50 Hz, no scaling

1. Set the TV output in Windows to 3840 × 2160 at 50 Hz, display scaling 100 %, HDR off, RGB full range.
2. Start the orchestrator in real mode on the main PC: `python -m studio serve`.
3. Open the `.../tv?token=...` address printed by the server on the TV output, press **F** (full screen), then **D** (diagnostics).
4. The diagnostics panel lists the window and screen sizes in physical pixels, the device pixel ratio, the expected
   resolution, the link state and whether the page is full screen. It must show 3840 × 2160, a device pixel ratio of
   1, "Link /ws/tv" connected and full screen. The server refuses to show patterns
   otherwise, and tells you why on the pilot console.

## 7. Network and relay

1. **Throughput** (external: iperf3 on both machines). Measure the laptop-to-PC link in both directions. Target about
   1 Gb/s; Wi-Fi gives 1 Gb/s at best, not as a guarantee, while wired gigabit Ethernet is stable. If Wi-Fi does not
   hold, use a cable.
2. **Relay**. On the main PC: `python -m studio serve`. On the laptop, with the camera plugged in:

   ```powershell
   python -m relay --server "http://MAIN_PC_IP:8765/?token=..." -v --duration 300
   ```

   Open `/pilot` on the laptop. The header must show "Relay: connected" and the camera return must move. The server
   raises a blocking alert if the frame size differs from `hardware.camera.resolution_px` or if the measured frame
   rate differs from `hardware.camera.fps` by more than `capture.fps_tolerance`. At the end the relay prints its
   statistics.
3. Note the delay between a change on the TV and its appearance on the camera return (it must stay under
   `capture.max_latency_s`, 2 s), and watch for dropouts over the five minutes. A dropout during a take raises "Camera
   stream lost".

An alternative path exists if the built-in relay is not good enough: send the camera to the main PC with NDI
(*external*, for example OBS with an NDI plugin), receive it there as an OBS virtual camera, and set
`capture.source: opencv` with the right `capture.opencv.index`.

## 8. Lighting capture from the 360 camera

1. Take an exposure bracket (AEB) with the 360 camera at head height and export it as equirectangular photos.
2. Check that the exported files keep their EXIF exposure times: the server reads them when you press **Send the
   brackets** on the pilot console (or the relay sends them with `--x5-folder`).
3. Put a single strong light at a known position (for example on the camera's left) and check that the advice puts
   the light on the same side. If it is mirrored, the `mirror` setting of `studio/lighting/__init__.py` must be
   changed.
4. External: apply for access to the camera maker's developer SDK if direct control is wanted later. Folder mode
   works without it.

## 9. Audio offset

Once `recording.audio.enabled` is on (receiver on the main PC, `pip install -e .[audio]`): record a take with a clap
in front of the camera, measure the offset between the sound and the picture of the clap in the video, and set
`recording.audio.offset_s` (0.25 s is an unverified guess).

## 10. Video colour path of the TV loop in the browser

Animated backdrops reach the TV as an H.264 video (`tv_loop.mp4`), while the colour LUT is measured with PNG patterns:
the video must be colour-transparent in the browser too. The encoder side is tested (ffmpeg round trip: mean ΔE2000
0.15, max 0.82 on a 9 × 9 × 9 patch grid, full range), the browser side is not.

1. Prepare an animated backdrop once (in simulation is fine: `python -m studio serve --simulation`, choose a scene
   with a Blender section, press **Calibrate**). It is stored in `data/backdrops/<scene>/<stamp>/`.
2. On the TV, open
   `http://MAIN_PC_IP:8765/tv?selftest=video&url=/api/backdrops/<scene>/<stamp>/tv_loop.mp4&png=/api/backdrops/<scene>/<stamp>/tv_frame0.png`
   (add `&path=both` to test the `<video>` and the WebCodecs paths).
3. The page decodes frame 0 and compares it with the PNG: it shows the size, the mean / p95 / max ΔE2000, the RGB
   bias and a heat map. Expect a mean below 0.5 and no visible bias. A mean above 1, or a bias of several codes on
   every channel, means Chrome ignores the full-range flag or the sRGB transfer tag: encode with limited range
   (`encode_tv_loop(..., full_range=False)`) and test again.
4. The self-test measures what is drawn on a canvas. The on-screen `<video>` may go through a hardware overlay with
   its own conversion: also film a patch grid shown through the video path with the camera (option
   `animation.patterns_via_video`) if the composite shows a colour step at the seam only on animated backdrops.

## 11. Gapless loop playback on the TV page

1. With an animated backdrop on the TV, press **D** on the TV page: the diagnostics panel shows the loop id, frame,
   backend (`video` or `webcodecs`), wraps checked / bad, the worst wrap time, stalls, the measured frame rate and
   late frames.
2. Let it loop for 5 minutes. Expect 0 bad wraps on the `video` backend. After 2 bad wraps the page switches to
   WebCodecs by itself; note it, and check whether the switch itself was visible.
3. Film the TV at 25 fps through the loop wrap and step through the recording: no repeated, skipped or black frame.
4. Note the measured page clock offset and round trip in the panel: they feed the plate index selection.

## 12. TV brightness limiting and light additivity

The TV light model assumes the panel's light is additive (zone captures sum to the full-white capture). Many TVs limit
their power on bright full-screen images (ABL), which breaks it.

1. Run `python -m studio light-transport --folder <export folder of the 360 camera>` (or the pilot's **Measure the TV
   light** button): the TV shows black, six white zones and full white at level 0.75, and asks for one bracket each.
2. The command prints the additivity ratio. Expect about 1.0. Below 0.9 the software reports brightness limiting and
   corrects the prediction with a constant-power law; that correction has only been checked against a simulated panel.
3. The full-white image is at the zone level (0.75). If the TV only limits brighter pictures, the ratio stays near
   1.0 and the limit goes unseen. Check by showing the full-white pattern at 1.0 and filming the TV with fixed
   exposure: if its brightness drops after a few seconds, brightness limiting is active; turn every "power saving",
   "ambient light" and "peak brightness" option off and measure again.

## 13. Lighting test with 3 or 4 backdrops

`python -m studio lighting-test --scenes A,B,C --folder <export folder>` (or **Lighting test** on the pilot console):
each backdrop is shown on the TV, the console asks for a bracket at the head position, and the measured lighting is
compared with the prediction from the transport. Use 3 or 4 contrasting backdrops (warm and cool, left-heavy and
right-heavy, a bright sky). The report `data/lighting/tests/<stamp>/report.md` gives, per backdrop, the direction
error, the intensity ratio, the colour temperature difference and the per-zone residuals, against
`lighting.test_thresholds` (15°, ±25 %, 400 K). In simulation the prediction is within 1.4° / 2 % / 100 K on the
synthetic test room and within 0.2° / 0.3 % / 20 K against the virtual studio, whose TV light model is as linear as
the prediction: only the real rig validates it.

## 14. Blender render times on the main PC

`python -m studio serve`, choose a Blender scene and note the times of the "render" and "preparation" stages on the
pilot console (also in `plates_meta.json`, key `timings`). Measured on the reference PC (RX 9070 XT, Blender 5.3.0)
for one 3880 × 3305 window frame of `fanfa-arena-balcony`: `preview` (EEVEE, scale 0.25) 0.4–0.7 s, `draft` (EEVEE)
about 3.8 s, `final` (Cycles HIP, 256 samples) 110–125 s, so a 250-frame `final` loop takes about 8 h
(`render.blender.timeout_s` only stops a Blender process that prints nothing for that long): use `draft` for daily
shoots. Post-processing adds about 2 s of wall time per frame
with 10 workers.

## Still unverified

The field of view and crop factor of the camera on its 3x lens, the equivalent f-number of 6.3, the focal length in
pixels (replaced by the ChArUco calibration), the bezel width, the exact TV menu names, and whether the camera's phone
app can stay connected during webcam mode.
