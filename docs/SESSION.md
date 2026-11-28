# Shooting day

Step by step, as the pilot console (`/pilot`) runs it. The installation and the settings to freeze are in
[SETUP.md](SETUP.md); what each measurement means is in [CALIBRATION.md](CALIBRATION.md).

In short: warm-up, settings check, lens (once), scene, lighting capture, empty-set calibration, removing the probe,
seating, short recalibration, green light, shoot. If the backdrop or the ring light changes, capture the lighting and
calibrate again.

## 0. Start the software

**On the main PC:**

```powershell
python -m studio serve
```

It prints the pilot and TV addresses for each network interface, WITH the access key of the server
(`.../pilot?token=...`), and the exact relay command to run on the laptop. Open each address once on each device:
the key is then remembered by the browser (a cookie), and the address bar no longer shows it. Without the key every
page says "Access key needed". The key is kept in `data/access_token.txt` across restarts (delete the file to change
it). In real mode the server refuses `capture.source: simulation`.

Then open the printed `.../tv?token=...` address in a browser window on the TV's HDMI output, and press **F** for
full screen. Better: start that window in kiosk mode, which stays full screen if the page reloads
(`chrome --kiosk --start-fullscreen "http://localhost:8765/tv?token=..."`). If the TV page reloads without full screen
during a take, the console raises a blocking alert until it is full screen again; the page itself never shows a
banner over the backdrop.
Press **D** to see the TV page diagnostics (window and screen size, device pixel ratio, expected resolution, link
state, full screen). Only one TV page can be connected at
a time; press **T** on a page to take the link over from another one.

**On the laptop:**

```powershell
python -m relay --server "http://MAIN_PC_IP:8765/?token=..."
```

(copy the command printed by the server: the relay needs the access key too.)

Add `--x5-folder DIR` if the 360 camera's photos are exported to a folder on the laptop: new brackets are then sent
automatically. Then open the printed `http://MAIN_PC_IP:8765/pilot?token=...` address in the browser, full screen.

**Check the console header:** "Connected", "Relay: connected", "TV: connected". Touch the screen once so that the
console can play its sound when the light turns green ("Touch the screen to enable sound"). Use the **EN / FR** switch
in the header if needed: it also changes the language of the server's instructions.

### The console at a glance

- **Header**: link to the main PC, session state (Idle, Warm-up, Empty-set calibration, Seating, Ready, Shooting...),
  current scene, relay and TV status, REC timer during a take, EN / FR switch.
- **Alerts** under the header, each with the time it arrived and a button to dismiss it.
- **Status light and instruction**: the light (red, orange, green) and the current instruction in large type.
  "You can start recording" appears under it when everything is ready.
- **Camera return**: the composited image from the main PC, with the seam line and the head margin drawn over it.
- **Commands**: **Shoot** / **Stop**, **Confirm step**, **Calibrate**, **Recalibrate**, **Capture lighting**,
  **Calibrate lens**, **Send the brackets**, the **Scene** list, and the **Camera battery** and **Card space**
  checkboxes.
- **Steps**: the session steps with their status (to do, running, done, failed).
- **Criteria**: every measured criterion, its value, its threshold and what to do when it fails.

**Confirm step** acts on the running step: it skips the warm-up, ends the lens views early, accepts that the probe is
gone, or accepts the seating as it is.

## 1. TV warm-up

In real mode the warm-up timer starts when the server starts (`session.warmup_min`, 25 minutes by default) and the
console counts it down. **Calibrate** is refused until it ends. If the TV has already been on for long enough, press
**Confirm step** to skip it.

## 2. Settings locked

The step "Settings locked (TV, computer, camera)" is a reminder: the software cannot read the TV, Windows or camera
menus. Go through the checklist of [SETUP.md](SETUP.md#4-settings-to-freeze). Some mistakes show up later in the
measurements: a wrong frame rate or frame size raises an alert as soon as the stream arrives, overscan fails
`seam_edge`, a bad shutter speed fails `flicker`, and exposure problems come with advice after the recalibration.

## 3. Lens calibration (once)

Needed once, and again only if the zoom changes. Without it the configured focal length estimate is used, and the
empty-set calibration says so.

1. Press **Calibrate lens**. The TV shows a ChArUco board.
2. Take the camera off its tripod, same zoom, focus locked, and film the board while moving the camera by hand. Change
   the angle each time the console says "View i/n kept". It keeps 15 views that differ enough, within 5 minutes
   (defaults in `DEFAULT_PARAMS`, `studio/orchestrator/sequence.py`).
3. Press **Confirm step** to stop early. At least 7 views are needed.
4. The console gives the number of views and the reprojection error. Put the camera back on its tripod, exactly on its
   marks.

The result is saved as `data/calibrations/camera.json` and used by every later calibration.

## 4. Choose the scene

Choose the backdrop in the **Scene** list **before** pressing Calibrate: the calibration then renders and checks it
as part of the chain. If a stored calibration already exists, choosing a scene renders it right away against that
calibration and shows it on the TV; wait until the "Final backdrop on the TV" step is done, because **Calibrate** is
refused while another action runs.

## 5. Lighting capture

Do it once at the start of the session, with everything lit as during the take, and redo it only if something changes.

1. Press **Capture lighting**. The console says what to do.
2. Put the 360 camera's lens exactly where the presenter's head will be, at the same height.
3. Everything on as during the take: ring light at its final position and power, the TV showing the backdrop (or its
   grey screen on the first run), the laptop screen at its shooting brightness. The TV and the laptop are real light
   sources; the laptop lights the face from the front.
4. Shoot an **exposure bracket (AEB)**, never a single photo: the light sources would clip.
5. Press **Send the brackets** and select all the photos of the bracket (at least two; the exposure times are read from
   their EXIF), or let the relay send them with `--x5-folder`.

The software merges the brackets into an HDRI (saved in `data/lighting/`), measures the colour temperature, the
dominant direction and the ambient light, and shows the colour temperature in the step. With a scene selected it says
where to put the ring light: same side as the backdrop's key light, with an angle. Move the ring light if needed.

### 5b. TV light (relighting the backdrop to the room)

The TV is a light source on the presenter, and it changes with the backdrop. **Measure the TV light** measures it once
per room layout:

1. Leave the 360 camera at the head position, the ring light and the laptop as during the take.
2. Press **Measure the TV light**. The TV shows black, then each of the six white zones, then full white; for each
   image the console asks for a bracket, taken AFTER the image is on the TV. Send the photos with **Send the
   brackets**, let the relay send them (`--x5-folder`), or put them in `data/lighting/incoming/` (or the folder given
   to the command): while a capture waits, uploads go to it. The software waits for each new COMPLETE burst (set
   `lighting.aeb_brackets` to the number of photos of your AEB setting), ignores photos taken before the image was
   shown, and says how many brackets it merged. If a capture fails (timeout `lighting.capture_timeout_s`, a wrong
   burst), the console says why; pressing the button again resumes at the missing image
   (`capture_lighting {transport: true, restart: true}` starts again from black).
3. It reports the additivity ratio (brightness limiting: see docs/HARDWARE_TESTS.md, test 12), stores the transport
   in `data/lighting/<stamp>/`, then relights the selected Blender scene: its key light follows the measured key light
   (the ring light) within the scene's allowed ranges, and its intensity keeps the TV backlight in proportion to the
   room light. The console says, for example, "Backdrop lighting follows the room: key light at -35° azimuth, 22°
   elevation, 5300 K, intensity x1.00". A calibrated Blender backdrop is then rendered again with that lighting,
   unless the new lighting is within the `animation.relight_reuse_*` tolerances of the backdrop on the TV. The
   measurement also checks the handedness of the 360 export (`lighting.mirror`): if the left of the TV seems to light
   from the right, it is refused with the value to set.
4. Optional: **Lighting test** shows a few backdrops and compares the measured light with the prediction
   (report in `data/lighting/tests/<stamp>/report.md`).

In simulation both buttons run at once: the virtual studio synthesises the 360 capture itself.

## 6. Empty-set calibration

The presenter is **out of frame**. The 360 camera stays where it was, at the head position, with its marker visible:
it gives the distance to the presenter's future position before they sit down, and the focus distance.

1. Press **Calibrate**.
2. The TV runs the pattern sequence: white flash, geometry markers, grey flats at 18 % and 50 %, flicker test, fine
   horizontal and vertical lines, colour patch pages, grey ramp, black screen, white flash. The console shows
   "Pattern i/n". After the geometry pattern the sequence is regenerated so that every patch falls inside the part of
   the panel the camera sees and away from the probe, so the total can grow.
3. After the geometry pattern the console reports the presenter's future position, measured on the probe: for example
   "Placement OK: 36 cm from the screen, panel blur 4.8 TV pixels", or "Move the chair back by N cm..." when the gap
   is too small for moire.
4. "Analysing the measurements...", then the **Criteria** panel fills in and the light shows the result. Each failed
   criterion comes with an instruction (for example "Washed-out blacks: turn the ring light away from the screen").
   Fix it and press **Calibrate** again.

The calibration is saved in `data/calibrations/<date>/` and `data/calibrations/latest.json`.

## 7. Backdrop

If a scene is selected, the backdrop is rendered with the measured pose, blur and colour models, checked for large
dark areas (the panel reflects the room in its blacks), shown on the TV, then filmed and compared with the extension
just below the seam (criterion `seam_match`).

**Animated (Blender) scenes** take longer. Blender renders one extended window per loop frame (stage "render N %"),
then every frame is post-processed in parallel (stage "preparation N %": TV image, extension plate, TV video). The
pilot shows both bars and an estimate of the time left. With the default `draft` preset a 250-frame loop takes about
16 minutes to render on the reference PC plus about 8 minutes of post-processing; when the camera has not moved
(within 3 mm and 0.05°) the next calibration reuses the renders and only post-processes again. The TV page then plays
the loop as a video, and for every camera frame the compositor uses the extension plate of the loop frame that was on
the TV when the frame was exposed (clock model from the TV page messages, display latency measured during the
empty-set calibration, refined by matching the filmed TV). The console warns when the loop moves too much near the
seam or does not close.

## 8. Remove the probe

The console says "Remove the 360 camera (and its stand) from the frame". Take it away. The step ends on its own once
the marker has been absent for a few frames in a row, or when you press **Confirm step**. After 3 minutes the step
fails with "The 360 camera is still in the frame".

## 9. Seating

"Sit down on your mark (tape under the chair)." The software looks for the presenter in the stream and checks:

- that the top of the head stays at least `thresholds.head_margin_px` (40 px) under the seam: otherwise "Your head
  is too high...: lower the seat";
- that the table hides the bottom of the TV: otherwise "The bottom of the TV is visible: move the table forward or put
  an object in front of it".

When both hold for a few frames in a row the step ends. **Confirm step** accepts the seating as it is. The wait lasts
up to 5 minutes. The camera return shows the seam line and the head margin while you settle.

## 10. Short recalibration

With the presenter seated, the TV shows a short sequence (fine lines, 50 % flat, patches along the top edge, black)
and the software measures what depends on the presenter:

- moire on the visible part of the screen around them (`moire_presenter`);
- light their body or the ring light sends back onto the screen (`stray_light`), and black lift (`blacks`);
- the colour of the top band against the empty-set colour model (`delta_e_top_band_presenter`);
- exposure on the face, with advice (for example on the ISO or the ring light).

Then the backdrop comes back and the seam is filmed again with the presenter seated (`seam_match`, outside their
silhouette). The calibration is saved again with these criteria.

## 11. Green light

When every criterion passes, the light turns **green**, the console shows "You can start recording" and plays a sound.

- **Green**: everything is good.
- **Red**: a blocking criterion failed (geometry, seam edge, colour difference, seam match), or the camera stream or
  the TV page was lost during an action (a lost relay raises a blocking alert too).
- **Orange**: something is running, or a non-blocking criterion failed (moire, flicker, blacks, head margin...).

Tick **Camera battery** and **Card space** (the webcam stream does not report them; the console reminds you at
**Shoot** if they are not ticked).

## 12. Shooting and monitoring

1. Press **Shoot**. It is accepted only in the Ready state. The header shows **REC** with the duration, and the console
   shows the file name.
2. During the take the software composites every frame, records it and keeps watching:
   - **camera moved** (the fixed area above the TV shifted by more than `thresholds.camera_drift_px`): recalibrate;
   - **head over the seam**: lower yourself;
   - **camera stream lost** (no frame for `capture.stream_timeout_s`): red light, blocking alert. The recording goes on
     and the gap is filled with the last frame, up to `recording.max_gap_fill_s`;
   - **frame rate** different from the configured one, and **frames lost** on the network;
   - **TV page** or **relay** disconnected.
   Any alert turns the light orange; it goes back to green when the alert clears.
3. Press **Stop**. "Video saved: ..." appears only once the file exists. Videos are in
   `data/recordings/<date>_<scene>.mp4`.

Sound is recorded on the main PC only if `recording.audio.enabled` is on; otherwise each take says it is recorded
without sound. Without ffmpeg the recorder falls back to OpenCV (no sound).

## When to redo what

| What changed | What to do |
| --- | --- |
| The presenter stood up, or sits differently | **Recalibrate** (probe removal, seating and short recalibration; the probe step passes at once if it is already gone) |
| "Camera moved" alert, or the camera was touched | **Calibrate** (full empty-set calibration) |
| Another scene | Choose it in the **Scene** list: it is rendered against the current calibration and its seam is checked |
| Ring light moved, or a different backdrop lighting | **Capture lighting**, then **Calibrate** |
| Daylight changed | **Capture lighting** between takes, then **Calibrate** if the criteria drift |
| Zoom changed | **Calibrate lens**, then **Calibrate** |
| A TV, camera or Windows setting changed | Put it back, then **Calibrate** |
