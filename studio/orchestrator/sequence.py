"""Calibration sequence, backdrop preparation, guided seating and shooting (ARCHITECTURE.md §0, §3, §4, §5).

Every dependency on another studio module goes through `_module(name)` (lazy import, the single point the
tests replace with doubles). Signatures used: ARCHITECTURE.md §5.

`notify` is a synchronous callable, safe from any thread, that receives events (see `studio.orchestrator.session`);
`Session` is one, `ConsoleNotifier` (CLI) is another. Presenter-facing texts are sent in ENGLISH with their
parameters; the notifier translates them (`studio.i18n.tr`). All those texts are the `TEXT_*` constants below.

Backdrops (ARCHITECTURE.md §11-12): a scene with a "blender" section is rendered by
`studio.render.blender.BlenderEngine.render_window_sequence` (or a stored render within the parallax and relight reuse
tolerances, `studio.render.loops.find_reusable_render`),
post-processed by `studio.render.loops.post_window_sequence` into a `PreparedBackdrop` and played on the TV with
`tv.play_loop` (displays without `play_loop` get frame 0 as a still image); the compositor then picks the plate of
each camera frame through `studio.orchestrator.sync.PlateIndexSelector`. Other scenes (and Blender scenes when Blender
is missing) keep the planar / browser path (one TV image, one plate). The TV is never left on a pattern or black:
after a calibration it shows the backdrop again, or the neutral idle screen. Nothing that changes the TV runs during a
take (`_not_while_shooting`); `cancel()` / `cancel_done()` stop a running render or post-processing (our own
processes) and wait for their threads. The session is told what the TV shows
(`session.backdrop`): the green light needs a backdrop on the TV.

The display-to-capture latency is measured during the empty-set calibration (server time of each `tv.shown` against
the server time of the first frame showing the pattern's code, through `sync.FrameClockMap`) and stored as the
calibration array `display_latency` (`sync.LatencyEstimate`).
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import math
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional

import cv2
import numpy as np

from studio.config import project_path
from studio.contracts import (BodyAnalysis, Calibration, CameraModel, Config, Criterion, Frame, Instruction,
                              LightingAnalysis, MoireResult, NoiseModel, Pattern, Plate, PoseResult, ProbePosition,
                              RelightParams, Seam)
from studio.i18n import nested, tr
from studio.image_io import srgb_to_linear, to_float, to_uint8

from .storage import Storage, noise_from_dict, noise_to_dict
from .sync import FrameClockMap, LatencyEstimate, PlateIndexSelector, display_to_capture_latency

log = logging.getLogger(__name__)

BACKDROP_ID = -1
CANCEL_WAIT_S = 120.0                 # pilot "cancel": longest wait for a render / post-processing thread to stop
RELIGHT_PREVIEW_PRESET = "preview"   # render.blender preset of the relight previews (low resolution is enough)
RELIGHT_PREVIEW_SIZE = (960, 540)     # TV preview size for the relight solver (any size works)
LIGHTING_TEST_METRICS = ("direction_error_deg", "intensity_ratio", "cct_difference_k", "tv_direction_error_deg",
                         "tv_intensity_ratio")
DEFAULT_BLENDER_PRESET = "draft"   # render.blender preset of a prepared backdrop (no config key: contract gaps)
PROGRESS_STEP = 0.05               # backdrop progress reported every 5 %

# Software parameters without a key in config/studio.yaml (Config forbids extra keys; see contract gaps).
# They can be overridden per sequence with the `params` argument (tests use tiny timeouts).
DEFAULT_PARAMS: dict[str, float] = {
    "lens_views": 15,               # ChArUco views kept
    "lens_min_spacing": 0.08,       # minimum distance between two view descriptors
    "lens_timeout_s": 300.0,        # time given to the presenter to film the board
    "validation_fraction": 0.2,     # share of the patches kept aside for the cross-validated ΔE
    "validation_seed": 0,
    "probe_removal_timeout_s": 180.0,
    "seating_timeout_s": 300.0,
    "drift_period_s": 1.0,          # drift check every ~25 frames at 25 fps
    "body_period_s": 2.0,           # body check every ~50 frames at 25 fps
    "luminance_subsample_px": 270,  # rows kept for the backdrop L* check (statistical)
    "field_inset_px": 8,            # camera border kept free of patches (distortion, blur, pose error)
    "occluder_delta": 0.15,         # flat-minus-black contrast of the visible panel (presenter detection)
    "occluder_dilate_px": 15,
    "backdrop_settle_s": -1.0,      # frames skipped after the backdrop is shown (< 0: capture.max_latency_s)
    "post_workers": 0,              # processes post-processing a loop (0: os.cpu_count() - 2)
}

# Simulation: the virtual presenter may never be detected and nobody moves the camera: short waits.
SIMULATION_PARAMS: dict[str, float] = {
    "backdrop_settle_s": 0.4,       # the virtual camera has a 2-frame latency
    "lens_timeout_s": 5.0,
    "probe_removal_timeout_s": 5.0,
    "seating_timeout_s": 5.0,
}

BLOCKING_CRITERIA = ("geometry", "seam_edge", "delta_e_mean", "delta_e_max", "delta_e_top_band", "seam_match")
CALIBRATION_VERSION = 2   # v2: input-domain per-channel gain, seam correction, measured optics

# ---------------------------------------------------------------------------
# Presenter-facing texts (English keys; French in locales/fr/orchestrator.json)
# ---------------------------------------------------------------------------
TEXT_LENS_FILM = ("Film the board while moving the camera by hand from {n} different angles (same zoom, focus "
                  "locked). Keep the whole board in frame.")
TEXT_LENS_VIEW_KEPT = "View {i}/{n} kept: change the angle."
TEXT_LENS_COMPUTING = "Computing the lens calibration..."
TEXT_LENS_DONE = ("Lens calibrated ({n} views, error {rms} px). Put the camera back on its tripod, at its "
                  "shooting position.")
TEXT_LENS_DETAIL = "{n} views, error {rms} px"
TEXT_LENS_FAILED = "Lens calibration failed: {error}"
TEXT_LENS_TOO_FEW = "Only {n} usable ChArUco views ({needed} needed)."
TEXT_LENS_ESTIMATED = "Lens not calibrated: the estimated focal length is used (ChArUco calibration recommended)."
TEXT_PATTERN_PROGRESS = "Pattern {i}/{n}: {name}"
TEXT_ANALYSING = "Analysing the measurements..."
TEXT_ALL_GOOD = "all measurements are good"
TEXT_FAILED_CRITERIA = "failed: {names}"
TEXT_CALIBRATION_FAILED = "Calibration interrupted: {error}"
TEXT_PROBE_NOT_FOUND = "360 camera marker not detected: the presenter-to-screen gap comes from the setup assumptions."
TEXT_PLACEMENT_INFO = "Presenter position: {gap_cm} cm from the screen, {dist_m} m from the camera (panel blur {blur} px)."
TEXT_MOVE_CHAIR_BACK = ("Move the chair back by {cm} cm (away from the screen): too close to the screen for moire "
                        "(panel blur {blur} px, minimum {min} px).")
TEXT_RENDERING = "Rendering the backdrop \"{scene}\"..."
TEXT_BACKDROP_FAILED = "Backdrop not prepared: {error}"
TEXT_NO_CALIBRATION = "No usable calibration: run the calibration first."
TEXT_DARK_AREAS = ("Backdrop: {pct} % of the image is below L* {lstar} (reflections visible on the panel); "
                   "brighten the dark areas.")
TEXT_DARK_BACKDROP = "Backdrop too dark (mean L* {mean} < {min})."
TEXT_REMOVE_PROBE = "Remove the 360 camera (and its stand) from the frame."
TEXT_PROBE_STILL_THERE = "The 360 camera is still in the frame."
TEXT_SIT_DOWN = "Sit down on your mark (tape under the chair)."
TEXT_HEAD_TOO_HIGH = "Your head is too high ({margin} px below the seam, {needed} px needed): lower the seat."
TEXT_TV_BOTTOM_VISIBLE = "The bottom of the TV is visible: move the table forward or put an object in front of it."
TEXT_RECALIBRATION_PROGRESS = "Recalibration {i}/{n}: {name}"
TEXT_START_RECORDING = "You can start recording."
TEXT_SEATING_FAILED = "Seating interrupted: {error}"
TEXT_ALREADY_SHOOTING = "Shooting is already running."
TEXT_NO_BACKDROP = "Backdrop not prepared: choose a scene after the calibration."
TEXT_CAMERA_MOVED = "The camera moved ({px} px): recalibration needed."
TEXT_LIGHT_CHANGED = "The room light changed (grey card): capture the lighting again."
TEXT_HEAD_OVER_SEAM = "Your head goes above the seam: lower yourself."
TEXT_SHOOTING_FAILED = "Shooting interrupted: {error}"
TEXT_VIDEO_SAVED = "Video saved: {file}"
TEXT_RECORDING_FAILED = "The video could not be saved: {error}"
TEXT_VIDEO_MISSING = "The video file is missing or empty: {file}"
TEXT_STREAM_LOST = ("Camera stream lost: no image for {s} s (USB cable of the camera, relay window on the laptop, "
                    "network). The recording is waiting for images.")
TEXT_STREAM_BACK = "Camera stream back: the recording goes on."
TEXT_WAIT_STREAM_LOST = "No image from the camera for {s} s: check the camera cable and the relay on the laptop."
TEXT_FPS_MISMATCH = ("The camera delivers {fps} frames per second instead of {expected}: set the camera to "
                     "{expected} fps.")
TEXT_FRAMES_DROPPED = ("{n} camera frames were lost during the take (network or computer too slow): the video "
                       "repeats the previous image there.")
TEXT_NO_AUDIO = ("This take is recorded without sound (recording.audio.enabled is off): record the sound "
                 "separately.")
TEXT_BRACKETS_NEEDED = "At least two exposures are needed, each with its exposure time."
TEXT_CHOOSE_SCENE_FOR_LIGHT = "Choose a scene to know where to place the ring light."
TEXT_LIGHTING_FAILED = "Lighting capture failed: {error}"
TEXT_LIGHTING_DETAIL = "{cct} K"
TEXT_LIGHTING_WHILE_SHOOTING = "Stop the take before measuring the light: the TV must show the measuring images."
TEXT_NOT_WHILE_SHOOTING = "Stop the take first: the TV shows what is being recorded."
TEXT_LIGHTING_TEST_FAILED = "Lighting test failed: {error}"
TEXT_RELIGHT_PREVIEW_FAILED = "Backdrop lighting preview failed ({error}): the lighting is only estimated."
TEXT_PATTERN_NOT_SEEN = "Pattern \"{name}\" (id {id}) was not seen by the camera: check that it films the whole TV."
TEXT_INTERNAL_ERROR = "internal error ({kind}: {detail}); the details are in the server log"
TEXT_WRONG_FRAME_SIZE = ("The camera delivers {w}x{h} images instead of {ew}x{eh}: set the camera to {ew}x{eh} "
                         "portrait, or set hardware.camera.stream_rotation_deg (90 when it delivers landscape).")
# Pattern names shown to the presenter (by kind).
TEXT_PATTERN_FLASH = "white flash"
TEXT_PATTERN_GEOMETRY = "geometry markers"
TEXT_PATTERN_FLAT = "uniform grey {pct} %"
TEXT_PATTERN_FLAT_COLOUR = "uniform colour"
TEXT_PATTERN_FLICKER = "flicker test"
TEXT_PATTERN_MOIRE_H = "fine horizontal lines (moire)"
TEXT_PATTERN_MOIRE_V = "fine vertical lines (moire)"
TEXT_PATTERN_PATCHES = "colour patches, page {page}"
TEXT_PATTERN_TOP_BAND = "colour patches near the top edge, page {page}"
TEXT_PATTERN_RAMP = "grey ramp"
TEXT_PATTERN_BLACK = "black screen"
TEXT_PATTERN_CHARUCO = "ChArUco board"
TEXT_PATTERN_BACKDROP = "backdrop"
TEXT_NOT_MEASURED = "not measured"
TEXT_YES = "yes"
TEXT_ABORTED = "Stopped: the server is shutting down."
TEXT_NO = "no"
TEXT_NO_GEOMETRY_PATTERN = "The sequence has no geometry pattern."
TEXT_NO_FLAT_PATTERN = "The sequence has no flat pattern: uniformity cannot be measured."
TEXT_TOO_FEW_PATCHES = "Too few patches measured ({n}): is the TV visible?"
# Criterion messages (no parameters: the numbers are in value / threshold).
TEXT_CRIT_GEOMETRY = "Imprecise geometry: check that the whole TV is in frame and nothing hides the markers."
TEXT_CRIT_FLICKER = "Flicker bands: check the camera shutter speed and the computer's display refresh rate."
TEXT_CRIT_MOIRE = "Moire visible: move a little away from the screen."
TEXT_CRIT_DE_MEAN = "Colour difference too large: are the camera and TV settings locked? Run the calibration again."
TEXT_CRIT_DE_MAX = "Some colours are far off: run the calibration again."
TEXT_CRIT_DE_TOP = "Colour of the top band (seam) out of tolerance: is the camera facing the centre of the TV?"
TEXT_CRIT_BLACKS = "Washed-out blacks: turn the ring light away from the screen."
TEXT_CRIT_REFLECTIONS = "A reflection is visible on the black screen: move the lamp or the bright object reflected in the panel."
TEXT_CRIT_PLACEMENT = "Too close to the screen for moire: move the chair back."
TEXT_CRIT_HEAD = "Your head is too close to the seam: lower the seat."
TEXT_CRIT_NOT_DETECTED = "You are not detected: make sure you are in frame."
TEXT_CRIT_NOT_DETECTED_SIM = "Nobody in the virtual studio: head margin not checked."
TEXT_CRIT_TV_BOTTOM = "The bottom of the TV is visible: move the table forward."
TEXT_CRIT_MOIRE_PRESENTER = "Moire around you: move a little away from the screen."
TEXT_CRIT_STRAY_LIGHT = "Light reflected onto the screen: point the ring light at yourself, not at the TV."
TEXT_CRIT_DE_TOP_PRESENTER = "Colour of the top band changed since the calibration: run the empty-set calibration again."
TEXT_CRIT_SEAM_EDGE = ("The lit top edge of the TV is not where the geometry puts the seam: turn off the TV overscan "
                       "(picture size \"Just scan\" / \"Full pixel\") and check that the PC sends 3840x2160.")
TEXT_CRIT_SEAM_EDGE_UNMEASURED = ("The lit top edge of the TV could not be measured: check that the top of the TV is "
                                  "in frame and not hidden.")
TEXT_CRIT_SEAM_MATCH = ("The filmed TV and the extension do not match just below the seam (colour or sharpness): run "
                        "the calibration again; if it persists, check the camera settings are locked.")
TEXT_FOCUS_MEASURED = "Focus distance measured on the 360 camera: {m} m."
TEXT_FOCUS_ASSUMED = ("Focus distance not measured (360 camera not seen): the setup assumption ({m} m) is used for "
                      "the blur of the backdrop.")
TEXT_PANEL_BLUR = "Panel blur measured on the markers: {sigma} px ({edges} edges)."
TEXT_PANEL_BLUR_UNMEASURED = ("The blur of the panel could not be measured on the markers: the configured lens values "
                              "are used for the blur of the backdrop.")
TEXT_SEAM_CHECK = "Seam check on the filmed backdrop: colour difference {de} (p95 {p95}), sharpness ratio {ratio}."
TEXT_OLD_CALIBRATION = "The stored calibration was made by an older version: run the calibration again."
TEXT_PLATE_SYNC = ("The extension is out of step with the TV on {pct} % of the frames ({max} % allowed): the display "
                   "latency of the TV page has changed; run the calibration again.")
TEXT_RENDER_NOT_REUSED = ("The stored render was made from a camera position {mm} mm away (parallax {px} px, "
                          "{max} px allowed): it is rendered again.")
TEXT_RELIGHT_UNCHANGED = "The measured light is close to the one of the backdrop on the TV: the backdrop is kept."
TEXT_RENDERING_LOOP = "Rendering the backdrop \"{scene}\" with Blender ({frames} frames)..."
TEXT_RENDER_PROGRESS = "render {pct} % ({done}/{total} frames)"
TEXT_POST_PROGRESS = "preparation {pct} % ({done}/{total} frames)"
TEXT_RENDER_REUSED = "Backdrop \"{scene}\": the stored render is reused (camera within the reuse tolerance)."
TEXT_BLENDER_MISSING = ("Blender is not available: the backdrop \"{scene}\" is shown in its simplified version "
                        "(set render.blender.executable in config/local.yaml).")
TEXT_SEAM_MOTION = ("The animation moves near the seam ({px} px per frame, maximum {max}; light change {luma}, maximum "
                    "{lmax}): the seam may show. Calm the animation near the top edge of the TV.")
TEXT_LOOP_NOT_CLOSED = "The animation does not loop seamlessly (visible jump at the end of the loop)."
TEXT_LATENCY = "Delay between the TV and the camera: {ms} ms."
TEXT_CHOOSE_SCENE = "Choose a scene: the backdrop must be on the TV before shooting (the light turns green then)."


def _module(name: str) -> Any:
    """Lazy import of a studio module (single point replaced in the tests)."""
    return importlib.import_module(name)


_NOTHING_SHOWN: Any = object()   # no prepared Blender loop of the scene on the TV


class CalibrationError(RuntimeError):
    """Calibration problem. `text` / `params`: English presenter message, translated by the notifier."""

    def __init__(self, text: str, **params: Any):
        self.text = text
        self.params = params
        super().__init__(tr(text, "en", **params))


# ---------------------------------------------------------------------------
# Notifiers
# ---------------------------------------------------------------------------

class ConsoleNotifier:
    """CLI notifier: prints instructions, steps and alerts in the terminal, translated into `locale`."""

    def __init__(self, write: Callable[[str], None] = print, locale: str = "en"):
        self.write = write
        self.locale = locale

    def __call__(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type")
        if kind == "instruction":
            ins = ev.get("instruction")
            if ins is None:
                ins = Instruction(text=ev.get("text", ""), level=ev.get("level", "info"), step=ev.get("step"),
                                  params=ev.get("params") or {})
            prefix = {"info": "  ", "action": "> ", "alert": "! "}.get(ins.level, "  ")
            self.write(prefix + tr(ins.text, self.locale, **ins.params))
        elif kind == "step":
            detail = ev.get("detail")
            detail = f" ({tr(detail, self.locale, **(ev.get('params') or {}))})" if detail else ""
            self.write(f"[{ev['key']}] {ev['status']}{detail}")
        elif kind == "alert":
            self.write(f"! {ev.get('code')}: {tr(ev.get('text', ''), self.locale, **(ev.get('params') or {}))}")
        elif kind == "light":
            self.write(f"* {ev.get('color')}")


def _no_op(_ev: Any) -> None:
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def mean_frames(frames: Iterable[Frame]) -> np.ndarray:
    """Mean of the frames, float32 in [0, 1]."""
    imgs = [to_float(f.image) for f in frames]
    if not imgs:
        raise ValueError("No frame to average")
    return np.mean(np.stack(imgs, axis=0), axis=0).astype(np.float32)


def tv_px_to_m_local(uv: np.ndarray, cfg: Config) -> np.ndarray:
    """TV frame formula (ARCHITECTURE.md §1): TV pixels (N, 2) -> metres (N, 3), Z = 0."""
    W, H = cfg.hardware.tv.resolution_px
    px, py = cfg.hardware.tv.pixel_pitch_m
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    X = (uv[:, 0] - (W - 1) / 2) * px
    Y = ((H - 1) / 2 - uv[:, 1]) * py
    return np.stack([X, Y, np.zeros_like(X)], axis=1)


def undistorted_to_raw(points: np.ndarray, camera: CameraModel) -> np.ndarray:
    """Undistorted camera pixels (N, 2) -> raw (distorted) camera pixels, same K."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not np.any(camera.dist_np()):
        return pts
    K = camera.K_np()
    xn = (pts[:, 0] - K[0, 2]) / K[0, 0]
    yn = (pts[:, 1] - K[1, 2]) / K[1, 1]
    obj = np.stack([xn, yn, np.ones_like(xn)], axis=1)
    raw, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, camera.dist_np())
    return raw.reshape(-1, 2)


def tv_px_to_camera_raw(uv: np.ndarray, camera: CameraModel, H_tv_to_cam: np.ndarray) -> np.ndarray:
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    und = cv2.perspectiveTransform(uv, np.asarray(H_tv_to_cam, dtype=np.float64)).reshape(-1, 2)
    return undistorted_to_raw(und, camera)


def expected_camera_view(tv_image: np.ndarray, camera: CameraModel, H_tv_to_cam: np.ndarray) -> np.ndarray:
    """What the camera should see of a TV image: RAW camera image (H, W, 3) uint8, TV content warped with the
    homography and the lens distortion (outside the TV: black)."""
    w, h = camera.width, camera.height
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    raw = np.stack([xs.ravel(), ys.ravel()], axis=1)
    if np.any(camera.dist_np()):
        und = cv2.undistortPoints(raw.reshape(-1, 1, 2), camera.K_np(), camera.dist_np(),
                                  P=camera.K_np()).reshape(-1, 2)
    else:
        und = raw
    tv = cv2.perspectiveTransform(und.reshape(-1, 1, 2), np.linalg.inv(np.asarray(H_tv_to_cam, np.float64)))
    tv = tv.reshape(h, w, 2).astype(np.float32)
    return cv2.remap(to_uint8(np.asarray(tv_image)), tv[..., 0], tv[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sample_map(gain: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Nearest-pixel sample of a (H, W) or (H, W, 3) map at camera points (N, 2) -> (N,) or (N, 3)."""
    g = np.asarray(gain, dtype=np.float32)
    h, w = g.shape[:2]
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x = np.clip(np.rint(np.nan_to_num(pts[:, 0])), 0, w - 1).astype(int)
    y = np.clip(np.rint(np.nan_to_num(pts[:, 1])), 0, h - 1).astype(int)
    return g[y, x]


def _densify(poly: np.ndarray, n: int) -> np.ndarray:
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        for k in range(n):
            out.append(a + (b - a) * (k / n))
    return np.asarray(out)


def lstar_from_srgb(rgb: np.ndarray) -> np.ndarray:
    """CIE L* of an encoded sRGB image 0..1 (D65 relative luminance)."""
    lin = srgb_to_linear(np.asarray(rgb, dtype=np.float32))
    Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    eps = 216 / 24389
    return np.where(Y > eps, 116 * np.cbrt(Y) - 16, Y * 24389 / 27).astype(np.float32)


SCENE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def load_scene(cfg: Config, scene_id: str) -> dict[str, Any]:
    if not SCENE_ID_RE.fullmatch(scene_id or ""):
        raise ValueError(f"Invalid scene id: {scene_id!r}")
    path = project_path(cfg, cfg.scenes.folder) / scene_id / "scene.json"
    if not path.exists():
        raise FileNotFoundError(f"Scene not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class StreamWatch:
    """No frame for `capture.stream_timeout_s` (wall clock) = stream lost: one alert, then one notice when frames
    come back. Used by the waits that read the stream outside `wait_for_pattern` (which has its own timeout)."""

    def __init__(self, seq: "CalibrationSequence", step: Optional[str]):
        self.seq = seq
        self.step = step
        self.timeout_s = float(seq.cfg.capture.stream_timeout_s)
        self.last = time.monotonic()
        self.lost = False

    def frame(self) -> None:
        self.last = time.monotonic()
        if self.lost:
            self.lost = False
            self.seq._instruct(TEXT_STREAM_BACK, "info", self.step)

    def none(self) -> None:
        if not self.lost and time.monotonic() - self.last > self.timeout_s:
            self.lost = True
            self.seq._instruct(TEXT_WAIT_STREAM_LOST, "alert", self.step, s=f"{self.timeout_s:g}")


def _criterion(name: str, ok: bool, value: Any = None, threshold: Any = None, message: str = "") -> Criterion:
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        value = str(value)
    return Criterion(name=name, ok=bool(ok), value=value, threshold=threshold, message="" if ok else message)


def lighting_report_path(report: dict[str, Any]) -> str:
    """Markdown report of a lighting test (`studio.lighting.validation.run_lighting_test`)."""
    paths = report.get("paths") or {}
    for key in ("md", "markdown"):
        if paths.get(key):
            return str(paths[key])
    return next((str(v) for v in paths.values() if str(v).endswith(".md")), "")


def light_for(criteria: list[Criterion]) -> Literal["red", "orange", "green"]:
    """Green: everything is good. Red: geometry or colour out of tolerance. Orange: anything else."""
    if all(c.ok for c in criteria):
        return "green"
    if any((not c.ok) and c.name in BLOCKING_CRITERIA for c in criteria):
        return "red"
    return "orange"


def _replace_criteria(existing: list[Criterion], new: list[Criterion]) -> list[Criterion]:
    names = {c.name for c in new}
    return [c for c in existing if c.name not in names] + new


def _error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def error_param(exc: BaseException) -> Any:
    """`{error}` parameter of a presenter message: the exception's own translatable text when it has one
    (`CalibrationError`, `TVError`, `SourceError`...), else a translated "internal error" wrapper (the technical
    detail is in the log)."""
    text = getattr(exc, "text", None)
    if isinstance(text, str):
        return nested(text, **(getattr(exc, "params", None) or {}))
    return nested(TEXT_INTERNAL_ERROR, kind=type(exc).__name__, detail=(str(exc) or "-")[:160])


def pattern_label(pattern: Pattern) -> dict[str, Any]:
    """Translatable display name of a pattern (`nested` text): never the internal name (flat_18, moire_h...)."""
    kind, name = pattern.kind, pattern.name or ""
    page = re.search(r"(\d+)$", name)
    page_no = int(page.group(1)) if page else 1
    if kind == "flat":
        rgb = pattern.meta.get("rgb")
        if rgb is not None and len(set(round(float(c), 3) for c in rgb)) == 1:
            return nested(TEXT_PATTERN_FLAT, pct=int(round(float(rgb[0]) * 100)))
        return nested(TEXT_PATTERN_FLAT_COLOUR)
    if kind == "moire":
        horizontal = pattern.meta.get("orientation", name[-1:] if name else "h") == "h"
        return nested(TEXT_PATTERN_MOIRE_H if horizontal else TEXT_PATTERN_MOIRE_V)
    if kind == "patches":
        return nested(TEXT_PATTERN_TOP_BAND if name.startswith("top_band") else TEXT_PATTERN_PATCHES, page=page_no)
    simple = {"flash": TEXT_PATTERN_FLASH, "geometry": TEXT_PATTERN_GEOMETRY, "flicker": TEXT_PATTERN_FLICKER,
              "ramp": TEXT_PATTERN_RAMP, "black": TEXT_PATTERN_BLACK, "charuco": TEXT_PATTERN_CHARUCO,
              "backdrop": TEXT_PATTERN_BACKDROP}
    if kind in simple:
        return nested(simple[kind])
    return {"text": name or kind, "params": {}}   # unknown kind: its name as is


class _RecordingSource:
    """Subscription proxy used while waiting for a pattern: feeds the frame-clock map (receive time of every frame)
    and keeps the last `keep` frames with their server receive time (latency measurement)."""

    def __init__(self, sub: Any, frame_clock: FrameClockMap, keep: int,
                 clock: Callable[[], float] = time.monotonic):
        self._sub = sub
        self._clock = frame_clock
        self._now = clock
        from collections import deque
        self.recorded: Any = deque(maxlen=max(1, int(keep)))

    def read(self) -> Optional[Frame]:
        f = self._sub.read()
        if f is not None:
            now = self._now()
            self._clock.add(float(f.t), now)
            self.recorded.append((f, self._clock.to_server(float(f.t))))
        return f

    def close(self) -> None:
        self._sub.close()   # the recorded frames stay readable until the latency sample is taken

    def __getattr__(self, name: str) -> Any:   # flush, finished, closed, timeout_s... of the subscription
        return getattr(self._sub, name)


# ---------------------------------------------------------------------------
# Sequence
# ---------------------------------------------------------------------------

class CalibrationSequence:
    """Drives calibration and shooting. `async` methods are called from the asyncio loop."""

    def __init__(self, cfg: Config, distributor: Any, display: Any, render_engine: Any, storage: Storage,
                 notify: Optional[Callable[[dict[str, Any]], None]] = None, *,
                 mode: Literal["real", "simulation"] = "real", preview: Any = None,
                 on_stage: Optional[Callable[[str], None]] = None, params: Optional[dict[str, float]] = None,
                 blender_engine: Any = None, clock: Optional[Callable[[], float]] = None):
        """
        distributor: `Distributor` (subscribe(), latest_frame()).
        display: `Display` protocol.
        render_engine: `RenderEngine` protocol, or a zero-argument factory returning one (chosen at each render).
        preview: object with `publish(image)` for the camera return (else `studio.compositing.PreviewStream`).
        on_stage: called with "empty_calibration", "remove_probe", "seating", "shooting" when the presenter is asked to act
            (the simulator uses it to remove the virtual probe and seat a virtual presenter).
        params: overrides of DEFAULT_PARAMS.
        blender_engine: `studio.render.blender.BlenderEngine` (or a zero-argument factory) for the scenes with a
            "blender" section; default: created on first need.
        clock: the server clock (seconds) of the display acknowledgements, the frame receive times and the loop
            clock; default the display's `server_time` when it has one (simulation: the studio clock, see
            `studio.orchestrator.tv.SimulatedLoopDisplay`), else `time.monotonic`.
        """
        self.cfg = cfg
        self.distributor = distributor
        self.display = display
        self.render_engine = render_engine
        self.storage = storage
        self.notify = notify or _no_op
        self.mode = mode
        self.preview = preview
        self.on_stage = on_stage or _no_op
        self.params = {**DEFAULT_PARAMS, **(SIMULATION_PARAMS if mode == "simulation" else {}), **(params or {})}
        self._abort = threading.Event()   # set at shutdown (and by `cancel`): every wait loop returns
        self._cancelling = False
        self._threads = 0                 # render / post-processing threads still running (`_in_thread`)
        self._threads_idle = threading.Condition()
        self.camera: Optional[CameraModel] = None
        self.calibration: Optional[Calibration] = None
        self.calibration_path: Optional[Path] = None
        self.arrays: dict[str, np.ndarray] = {}
        self.scene_id: Optional[str] = None
        self.backdrop_image: Optional[np.ndarray] = None
        self.expected_view: Optional[np.ndarray] = None   # backdrop as the camera should see it (body analysis)
        self.plate: Optional[Plate] = None
        self.compositor: Any = None
        self.lighting: Optional[LightingAnalysis] = None
        self.body: Optional[BodyAnalysis] = None
        self._confirmations: dict[str, threading.Event] = {}
        self._stop_shooting = threading.Event()
        self._shoot_thread: Optional[threading.Thread] = None
        self.shooting_error: Optional[str] = None
        self.video_file: Optional[str] = None
        self._notices_sent = 0
        self._old_calibration_reported = False
        self._last_occluder: Optional[np.ndarray] = None   # presenter mask of the last recalibration
        self.blender_engine = blender_engine
        self.backdrop: Any = None                 # studio.render.loops.PreparedBackdrop (animated / Blender scenes)
        self.selector: Optional[PlateIndexSelector] = None
        self.relight: Optional[RelightParams] = None   # backdrop relighting applied in Blender (ARCHITECTURE.md §13)
        self.relight_scene: Optional[str] = None       # the scene `relight` was solved for
        self.lighting_flow: Any = None                 # studio.lighting.session_flow.LightingFlow (TV light transport)
        self.clock: Callable[[], float] = clock or getattr(display, "server_time", None) or time.monotonic
        self.frame_clock = FrameClockMap(cfg.capture.max_latency_s)   # Frame.t -> server time
        self.latency: Optional[LatencyEstimate] = None
        self._latency_samples: list[tuple[float, float]] = []
        self.backdrop_shown = False               # what the TV shows: the backdrop (True) or a pattern / idle
        self._seated = False                      # seating and recalibration done for this calibration

    def param(self, name: str) -> float:
        return self.params[name]

    # ------------------------------------------------------------------ notifications
    def _n(self, ev: dict[str, Any]) -> None:
        try:
            self.notify(ev)
        except Exception:
            log.exception("Notification failed: %s", ev.get("type"))

    def _instruct(self, text: str, level: str = "info", step: Optional[str] = None, **params: Any) -> None:
        self._n({"type": "instruction", "instruction": Instruction(text=text, level=level, step=step, params=params)})

    def _instruction(self, ins: Instruction, step: Optional[str] = None) -> None:
        if step and not ins.step:
            ins = ins.model_copy(update={"step": step})
        self._n({"type": "instruction", "instruction": ins})

    def _step(self, key: str, status: str, detail: Optional[str] = None, **params: Any) -> None:
        ev: dict[str, Any] = {"type": "step", "key": key, "status": status}
        if detail is not None:
            ev["detail"] = detail
            ev["params"] = params
        self._n(ev)

    def _state(self, state: str) -> None:
        self._n({"type": "session.state", "state": state, "force": True})

    def _light(self, color: str) -> None:
        self._n({"type": "light", "color": color})

    def _alert(self, code: str, text: str, blocking: bool = False, **params: Any) -> None:
        self._n({"type": "alert", "code": code, "text": text, "params": params, "blocking": blocking})

    def _measurements(self, m: dict[str, Any]) -> None:
        self._n({"type": "measurements", "measurements": m})

    def _stage(self, stage: str) -> None:
        try:
            self.on_stage(stage)
        except Exception:
            log.exception("on_stage(%s)", stage)

    def _fail_step(self, key: str, text: str, exc: BaseException) -> None:
        if not isinstance(getattr(exc, "text", None), str):
            log.error("%s failed", key, exc_info=exc)
        self._step(key, "failed", text, error=error_param(exc))

    def _fail_alert(self, code: str, text: str, exc: BaseException, blocking: bool = False) -> None:
        self._alert(code, text, blocking=blocking, error=error_param(exc))

    # ------------------------------------------------------------------ stream checks
    def _not_while_shooting(self) -> None:
        """The TV shows what is recorded: no pattern, no other backdrop, no released plates during a take."""
        if self.shooting:
            raise CalibrationError(TEXT_NOT_WHILE_SHOOTING)

    def cancel(self) -> None:
        """Pilot "cancel": the running waits return and a running Blender render or post-processing is stopped
        (our own processes only). A take is never stopped this way (use "stop")."""
        self._cancelling = True
        if not self.shooting:
            self._abort.set()
        engine = self.blender_engine
        if engine is not None and callable(getattr(engine, "cancel", None)):
            engine.cancel()

    async def cancel_done(self, timeout_s: float = CANCEL_WAIT_S) -> bool:
        """After a cancel: wait until the render / post-processing threads have really stopped (an asyncio task
        cancelled around `asyncio.to_thread` does not stop its thread), then clear the flags so that later actions
        run normally. Returns False when they were still running after `timeout_s` (flags cleared anyway)."""
        if not self._cancelling:
            return True
        engine = self.blender_engine

        def wait() -> bool:
            deadline = time.monotonic() + timeout_s
            with self._threads_idle:
                ok = self._threads_idle.wait_for(lambda: self._threads == 0, timeout=timeout_s)
            if engine is not None and callable(getattr(engine, "wait_idle", None)):
                ok = engine.wait_idle(max(0.0, deadline - time.monotonic())) and ok
            return ok
        ok = await asyncio.to_thread(wait)
        if not ok:
            log.error("Cancel: a render or post-processing thread still runs after %.0f s", timeout_s)
        self._cancelling = False
        self._abort.clear()
        if engine is not None and callable(getattr(engine, "reset_cancel", None)):
            engine.reset_cancel()
        return ok

    async def _in_thread(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """`asyncio.to_thread` whose thread is counted until it REALLY ends (see `cancel_done`)."""
        with self._threads_idle:
            self._threads += 1

        def run() -> Any:
            try:
                return fn(*args, **kwargs)
            finally:
                with self._threads_idle:
                    self._threads -= 1
                    self._threads_idle.notify_all()
        return await asyncio.to_thread(run)

    def check_frame_size(self, frame: Optional[Frame]) -> None:
        """The camera must deliver the portrait size of `hardware.camera.resolution_px` (after rotation)."""
        if frame is None:
            return
        h, w = np.asarray(frame.image).shape[:2]
        ew, eh = (int(v) for v in self.cfg.hardware.camera.resolution_px)
        if (w, h) != (ew, eh):
            raise CalibrationError(TEXT_WRONG_FRAME_SIZE, w=w, h=h, ew=ew, eh=eh)

    # ------------------------------------------------------------------ manual confirmations
    def confirm(self, key: str) -> None:
        """Manual confirmation of a step (`confirm_step` command): releases a running wait."""
        self._confirmations.setdefault(key, threading.Event()).set()

    def _confirmed(self, key: str) -> bool:
        ev = self._confirmations.get(key)
        return ev is not None and ev.is_set()

    def _reset_confirmation(self, key: str) -> None:
        self._confirmations.pop(key, None)

    # ------------------------------------------------------------------ dependencies
    def _engine(self) -> Any:
        e = self.render_engine
        return e if hasattr(e, "render") else e()

    def current_camera(self) -> CameraModel:
        """Stored ChArUco calibration when it exists, else the estimated camera (focal length from config)."""
        if self.camera is None:
            self.camera = self.storage.load_camera(self.mode)
        if self.camera is None:
            self.camera = _module("studio.geometry.camera").estimated_camera(self.cfg)
        return self.camera

    def current_calibration(self) -> Optional[Calibration]:
        """In-memory calibration, else latest.json when it was made in the same mode (real / simulation)."""
        if self.calibration is None:
            latest = self.storage.load_latest()
            if latest is not None and latest.mode == self.mode and latest.version < CALIBRATION_VERSION:
                if not self._old_calibration_reported:
                    self._old_calibration_reported = True
                    log.warning("Calibration %s ignored: version %s < %s", latest.date, latest.version,
                                CALIBRATION_VERSION)
                    self._instruct(TEXT_OLD_CALIBRATION, "info")
            elif latest is not None and latest.mode == self.mode:
                self.calibration = latest
                self.arrays = self.storage.load_arrays(latest)
        return self.calibration

    def noise_model(self) -> Optional[NoiseModel]:
        c = self.current_calibration()
        return noise_from_dict(c.noise) if c is not None else None

    # ------------------------------------------------------------------ acquisition
    async def acquire(self, pattern: Pattern, measure_latency: bool = False) -> list[Frame]:
        """Show the pattern, wait for the TV acknowledgement, then wait for it in the stream (in a thread).
        `measure_latency`: also record a display-to-capture latency sample (first frame showing the code)."""
        capture = _module("studio.capture")
        self.check_frame_size(self.distributor.latest_frame())   # before showing anything: clear instruction
        n_frames = pattern.meta.get("n_frames")   # e.g. the flicker flat is filmed longer
        measure_latency = measure_latency and n_frames is None   # long acquisitions: no sample (memory)
        sub = _RecordingSource(self.distributor.subscribe(), self.frame_clock,
                               self._recorded_frames() if measure_latency else 1, self.clock)
        label = pattern_label(pattern)
        try:
            self._backdrop_hidden()
            await self.display.show(pattern.image, pattern.id)
            t_shown = self.clock()
            shown_time = getattr(self.display, "shown_time", None)   # TV page: its presentation time
            if callable(shown_time):
                t = shown_time(pattern.id)
                if t is not None:
                    t_shown = float(t)
            code_required = pattern.kind != "black"   # codes are hard to read on the black pattern
            try:
                frames = await asyncio.to_thread(capture.wait_for_pattern, sub, pattern.id, self.cfg,
                                                 n_frames, None, code_required)
            except TimeoutError as exc:
                log.warning("Pattern %s (%s) not captured: %s", pattern.id, pattern.name, exc)
                ins = getattr(exc, "instruction", None)
                if isinstance(ins, Instruction):   # PatternTimeoutError: the reason, translated
                    raise CalibrationError(ins.text, **{**ins.params, "name": label}) from exc
                raise CalibrationError(TEXT_PATTERN_NOT_SEEN, name=label, id=pattern.id) from exc
        finally:
            sub.close()
        if not frames:
            raise CalibrationError(TEXT_PATTERN_NOT_SEEN, name=label, id=pattern.id)
        self.check_frame_size(frames[0])
        if measure_latency and code_required:
            await asyncio.to_thread(self._latency_sample, pattern, sub, t_shown, frames[0])
        sub.recorded.clear()
        return list(frames)

    def _recorded_frames(self) -> int:
        """Frames kept by `_RecordingSource` for the latency. The sample is taken after the whole acquisition, so
        the first code frame must still be there: it is at most one settle time plus a frame before the first kept
        frame, and the collection reads `patterns.frames_per_pattern` more frames (twice that when codes are
        skipped). (Before: settle + 6 frames, which dropped the first code frames and overestimated the latency by
        about two frames.)"""
        fps = float(self.cfg.hardware.camera.fps)
        n = int(self.cfg.patterns.frames_per_pattern)
        return int(math.ceil(float(self.cfg.patterns.settle_time_s) * fps)) + 2 * n + 6

    def _latency_sample(self, pattern: Pattern, rec: "_RecordingSource", t_shown: float, first_kept: Frame) -> None:
        """Server time of the first recorded frame showing the pattern's code, against the `tv.shown` time."""
        try:
            read_code = _module("studio.patterns.codes").read_code
        except Exception:   # no code reader (tests with doubles): no latency sample
            return
        for f, server in rec.recorded:
            if f.t > first_kept.t:
                break
            try:
                code = read_code(f.image, self.cfg)
            except Exception:
                return
            if code == pattern.id:
                if server is not None:
                    self._latency_samples.append((t_shown, server))
                return

    def _store_latency(self, arrays: dict[str, np.ndarray]) -> None:
        est = display_to_capture_latency(self._latency_samples, float(self.cfg.hardware.camera.fps))
        self._latency_samples = []
        if est is None:
            return
        self.latency = est
        arrays["display_latency"] = est.to_array()
        self._measurements({"display_latency": {"latency_s": est.latency_s, "spread_s": est.spread_s,
                                                "samples": est.count}})
        self._instruct(TEXT_LATENCY, "info", "empty_calibration", ms=f"{est.latency_s * 1000:.0f}")

    def display_latency(self) -> float:
        """Stored display-to-capture latency (seconds), 0 when unknown."""
        if self.latency is None:
            self.latency = LatencyEstimate.from_array(self.arrays.get("display_latency"))
        return 0.0 if self.latency is None else float(self.latency.latency_s)

    # ------------------------------------------------------------------ what the TV shows
    def _backdrop_hidden(self) -> None:
        if self.backdrop_shown:
            self.backdrop_shown = False
            self._n({"type": "session.backdrop", "shown": False})

    async def _show_backdrop(self) -> bool:
        """Show the prepared backdrop again (loop, or still image); False when there is none."""
        if self.backdrop is not None:
            play = getattr(self.display, "play_loop", None)
            first = self.backdrop.tv_first
            still = True   # the filmed display shows frame 0 only (a display without play_loop, the simulator)
            if callable(play):
                still = await play(self.backdrop.url, self.backdrop.frames, self.backdrop.fps,
                                   first_image=first) == BACKDROP_ID
            else:
                await self.display.show(first, BACKDROP_ID)
            if self.selector is not None:
                self.selector.loop_clock = getattr(self.display, "loop_clock", None)
                self.selector.still = still
                self.selector.reset()
        elif self.backdrop_image is not None:
            await self.display.show(self.backdrop_image, BACKDROP_ID)
        else:
            return False
        self.backdrop_shown = True
        self._n({"type": "session.backdrop", "shown": True, "scene_id": self.scene_id})
        return True

    async def _show_idle(self) -> None:
        """Neutral grey idle screen (never a pattern or a black screen left on the TV)."""
        self._backdrop_hidden()
        idle = getattr(self.display, "idle", None)
        if callable(idle):
            await idle()

    async def _restore_tv(self) -> None:
        """After a calibration step: the backdrop again, else the idle screen. Never raises."""
        try:
            if not await self._show_backdrop():
                await self._show_idle()
        except Exception as exc:
            log.warning("Restoring the TV display: %s", exc)

    def _release_backdrop(self) -> None:
        """Drop the prepared loop and every reference to its plates memmap (Windows keeps a mapped file locked:
        it could not be rewritten by the next post-processing)."""
        self.compositor = None
        self.selector = None
        if self.backdrop is not None and hasattr(self.backdrop, "close"):
            self.backdrop.close()
        self.backdrop = None

    def _invalidate_backdrop(self) -> None:
        """A new calibration: the prepared backdrop and the compositor belong to the previous one."""
        self._release_backdrop()
        self.plate = None
        self.backdrop_image = None
        self._seated = False

    # ------------------------------------------------------------------ lens (ChArUco)
    async def calibrate_lens(self) -> CameraModel:
        cfg = self.cfg
        self._not_while_shooting()
        self._step("lens", "running")
        try:
            patterns = _module("studio.patterns")
            geo_cam = _module("studio.geometry.camera")
            pattern = patterns.charuco_pattern(cfg)
            self._backdrop_hidden()
            await self.display.show(pattern.image, pattern.id)
            n = int(self.param("lens_views"))
            self._instruct(TEXT_LENS_FILM, "action", "lens", n=n)
            images = await asyncio.to_thread(self._collect_charuco_views, n)
            self._instruct(TEXT_LENS_COMPUTING, "info", "lens")
            camera, rms = await asyncio.to_thread(geo_cam.calibrate_charuco, images, cfg)
            camera = camera.model_copy(update={"rms_px": float(rms)})
            self.storage.save_camera(camera, self.mode)
            self.camera = camera
            self._invalidate_backdrop()   # the plates were built with the previous camera model
            rms_txt = f"{float(rms):.2f}"
            self._step("lens", "ok", TEXT_LENS_DETAIL, n=len(images), rms=rms_txt)
            self._instruct(TEXT_LENS_DONE, "action", "lens", n=len(images), rms=rms_txt)
            return camera
        except Exception as exc:
            self._fail_step("lens", TEXT_LENS_FAILED, exc)
            self._fail_alert("lens", TEXT_LENS_FAILED, exc)
            raise
        finally:
            await self._restore_tv()   # never leave the board on the TV

    def _view_descriptor(self, image: np.ndarray, detector: Any) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(to_uint8(image), cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None or len(np.asarray(ids).reshape(-1)) < self.cfg.geometry.min_markers:
            return None
        pts = np.concatenate([np.asarray(c, dtype=np.float64).reshape(-1, 2) for c in corners])
        h, w = gray.shape
        diag = math.hypot(w, h)
        centre = pts.mean(axis=0) / diag
        spread = pts.std(axis=0) / diag
        # mean orientation of the first side of each marker (perspective / roll)
        angles = []
        for c in corners:
            q = np.asarray(c, dtype=np.float64).reshape(-1, 2)
            d = q[1] - q[0]
            angles.append(math.atan2(d[1], d[0]))
        return np.array([centre[0], centre[1], math.log(max(spread[0], 1e-6)), math.log(max(spread[1], 1e-6)),
                         float(np.mean(np.cos(angles))), float(np.mean(np.sin(angles)))])

    def _collect_charuco_views(self, n: int) -> list[np.ndarray]:
        cfg = self.cfg
        dictionary = _module("studio.patterns.layout").dictionary(cfg.patterns.charuco.dictionary)
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        spacing = float(self.param("lens_min_spacing"))
        end = time.monotonic() + float(self.param("lens_timeout_s"))
        kept: list[np.ndarray] = []
        descriptors: list[np.ndarray] = []
        sub = self.distributor.subscribe()
        watch = StreamWatch(self, "lens")
        try:
            while len(kept) < n and time.monotonic() < end and not self._confirmed("lens") and not self._abort.is_set():
                frame = sub.read()
                if frame is None:
                    if sub.closed or self._abort.is_set():
                        break
                    watch.none()
                    continue
                watch.frame()
                if not kept and not descriptors:
                    self.check_frame_size(frame)
                d = self._view_descriptor(frame.image, detector)
                if d is None:
                    continue
                if descriptors and min(float(np.linalg.norm(d - x)) for x in descriptors) < spacing:
                    continue
                kept.append(frame.image.copy())
                descriptors.append(d)
                self._instruct(TEXT_LENS_VIEW_KEPT, "action", "lens", i=len(kept), n=n)
        finally:
            sub.close()
            self._reset_confirmation("lens")
        needed = max(3, n // 2)
        if len(kept) < needed:
            raise CalibrationError(TEXT_LENS_TOO_FEW, n=len(kept), needed=needed)
        return kept

    # ------------------------------------------------------------------ empty-set calibration
    async def empty_calibration(self) -> Calibration:
        """Full pattern sequence, presenter out of frame and the 360 probe in place. Saves the calibration."""
        cfg = self.cfg
        self._not_while_shooting()
        self._state("empty_calibration")
        self._step("empty_calibration", "running")
        self._light("orange")
        self._stage("empty_calibration")   # empty set: presenter out of frame, 360 probe in place
        self._invalidate_backdrop()
        self._latency_samples = []
        try:
            patterns = _module("studio.patterns")
            camera = self.current_camera()
            if camera.source == "estimate":
                self._instruct(TEXT_LENS_ESTIMATED, "info", "empty_calibration")
            remaining = list(patterns.empty_calibration_sequence(cfg))
            views: list[tuple[Pattern, list[Frame]]] = []   # a list: opening and closing flashes share id 0
            geo: dict[str, Any] = {}
            done = 0
            total = len(remaining)
            while remaining:
                pattern = remaining.pop(0)
                self._instruct(TEXT_PATTERN_PROGRESS, "info", "empty_calibration", i=done + 1, n=total,
                               name=pattern_label(pattern))
                frames = await self.acquire(pattern, measure_latency=True)
                views.append((pattern, frames))
                done += 1
                if pattern.kind == "geometry" and not geo:
                    geo = await asyncio.to_thread(self._analyze_geometry, frames, camera, pattern)
                    probe: Optional[ProbePosition] = geo.get("probe")
                    exclusion = ([probe.exclusion_zone_tv_px] if probe is not None and probe.exclusion_zone_tv_px
                                 else None)
                    # patches regenerated inside the part of the panel the camera sees and outside the zone hidden
                    # by the probe (every patch is then measured); resume after the geometry pattern
                    regenerated = list(patterns.empty_calibration_sequence(
                        cfg, exclusion_tv_px=exclusion, visible_tv_px=[geo["field_tv_px"]]))
                    i_geo = next((i for i, p in enumerate(regenerated) if p.kind == "geometry"), None)
                    if i_geo is not None:
                        remaining = regenerated[i_geo + 1:]
                    total = done + len(remaining)
            if not geo:
                raise CalibrationError(TEXT_NO_GEOMETRY_PATTERN)
            self._instruct(TEXT_ANALYSING, "info", "empty_calibration")
            calib, arrays = await asyncio.to_thread(self._analyze_all, views, geo, camera)
            self._store_latency(arrays)
            if calib.pose is not None:
                self.calibration_path = self.storage.save(calib, arrays)
                calib = self.storage.load(self.calibration_path)
            self.calibration, self.arrays = calib, arrays
            self._publish_result(calib, "empty_calibration")
            if calib.ready:
                self._step("empty_calibration", "ok", TEXT_ALL_GOOD)
            else:
                self._step("empty_calibration", "failed", TEXT_FAILED_CRITERIA,
                           names=", ".join(c.name for c in calib.criteria if not c.ok))
            await self._restore_tv()
            return calib
        except Exception as exc:
            self._fail_step("empty_calibration", TEXT_CALIBRATION_FAILED, exc)
            self._light("red")
            self._fail_alert("calibration", TEXT_CALIBRATION_FAILED, exc)
            await self._restore_tv()
            raise

    def _publish_result(self, calib: Calibration, step: str) -> None:
        self._n({"type": "session.criteria", "criteria": list(calib.criteria)})
        if calib.seam is not None:
            self._n({"type": "session.seam", "mean_y_px": calib.seam.mean_y_px, "points_px": calib.seam.points_px})
        self._measurements({
            "delta_e": calib.delta_e,
            "pose": None if calib.pose is None else {
                "distance_m": calib.pose.distance_m, "angles_deg": calib.pose.angles_deg,
                "reprojection_error_px": calib.pose.reprojection_error_px,
                "marker_count": calib.pose.marker_count},
            "probe": None if calib.probe is None else calib.probe.model_dump(mode="json"),
        })
        for c in calib.criteria:
            if not c.ok and c.message:
                self._instruct(c.message, "action", step)
        self._light(light_for(calib.criteria))

    # -- analyses (in a thread) -------------------------------------------
    def _analyze_geometry(self, frames: list[Frame], camera: CameraModel,
                          pattern: Optional[Pattern] = None) -> dict[str, Any]:
        cfg = self.cfg
        pose_mod = _module("studio.geometry.pose")
        seam_mod = _module("studio.geometry.seam")
        image = to_uint8(mean_frames(frames))
        detections = pose_mod.detect_tv_markers(image, cfg)
        pr: PoseResult = pose_mod.estimate_tv_pose(detections, camera, cfg)
        seam: Seam = seam_mod.compute_seam(camera, pr.pose, cfg)
        ext_mask = np.asarray(seam_mod.extension_mask(seam, camera, cfg), dtype=np.float32)
        probe_mod = _module("studio.geometry.probe")
        probe: Optional[ProbePosition] = probe_mod.locate_probe(image, camera, pr.pose, cfg)
        if probe is not None:
            for ins in self._placement_instructions(probe, pr.distance_m):
                self._instruction(ins, "empty_calibration")
        else:
            self._instruct(TEXT_PROBE_NOT_FOUND, "info", "empty_calibration")
        markers = list((pattern.meta.get("markers") if pattern is not None else None) or [])
        return {"image": image, "pose": pr, "seam": seam, "extension_mask": ext_mask, "probe": probe,
                "markers": markers,
                "field_tv_px": self.camera_field_tv_px(camera, pr).tolist()}

    def camera_field_tv_px(self, camera: CameraModel, pr: PoseResult) -> np.ndarray:
        """Polygon (N, 2) in TV pixels of the part of the panel plane seen by the camera (image border inset by
        `field_inset_px`, lens distortion included)."""
        w, h = camera.width, camera.height
        m = float(self.param("field_inset_px"))
        corners = np.array([[m, m], [w - 1 - m, m], [w - 1 - m, h - 1 - m], [m, h - 1 - m]], dtype=np.float64)
        raw = _densify(corners, 16)
        if np.any(camera.dist_np()):
            und = cv2.undistortPoints(raw.reshape(-1, 1, 2), camera.K_np(), camera.dist_np(),
                                      P=camera.K_np()).reshape(-1, 2)
        else:
            und = raw
        H_inv = np.linalg.inv(np.asarray(pr.H_tv_to_cam, dtype=np.float64))
        return cv2.perspectiveTransform(und.reshape(-1, 1, 2), H_inv).reshape(-1, 2)

    def _tv_blur(self, gap_m: float, distance_m: Optional[float]) -> Optional[float]:
        optics = _module("studio.geometry.optics")
        return float(optics.tv_blur_px(gap_m, self.cfg, camera_to_presenter_m=distance_m))

    def _placement_instructions(self, probe: ProbePosition, camera_to_tv_m: Optional[float] = None) -> list[Instruction]:
        """Presenter placement (moire, distance) from the probe position: `geometry.probe` first, local fallback.

        `camera_to_tv_m`: measured camera-to-screen distance (pose), fixed while the chair moves."""
        out = list(_module("studio.geometry.probe").placement_instructions(probe, self.cfg,
                                                                          camera_to_tv_m=camera_to_tv_m) or [])
        return out if out else self._placement_instructions_local(probe)

    def _placement_instructions_local(self, probe: ProbePosition) -> list[Instruction]:
        th = self.cfg.thresholds
        blur = self._tv_blur(probe.screen_gap_m, probe.camera_distance_m)
        if blur is None or blur <= 0:
            return []
        if blur < th.tv_blur_min_px:
            target = probe.screen_gap_m * th.tv_blur_target_px / blur   # panel blur ≈ proportional to the gap
            cm = max(1, int(round((target - probe.screen_gap_m) * 100)))
            return [Instruction(text=TEXT_MOVE_CHAIR_BACK, level="action", step="empty_calibration",
                                params={"cm": cm, "blur": f"{blur:.1f}", "min": f"{th.tv_blur_min_px:.1f}"})]
        return [Instruction(text=TEXT_PLACEMENT_INFO, level="info", step="empty_calibration",
                            params={"gap_cm": f"{probe.screen_gap_m * 100:.0f}",
                                    "dist_m": f"{probe.camera_distance_m:.2f}", "blur": f"{blur:.1f}"})]

    def visible_tv_mask(self, camera: CameraModel, pr: PoseResult,
                        exclusions_tv_px: Optional[list[list[list[float]]]] = None,
                        include_bottom: bool = False) -> np.ndarray:
        """float32 (H, W) camera mask of the visible TV active area (hidden bottom and excluded zones removed)."""
        cfg = self.cfg
        pose_mod = _module("studio.geometry.pose")
        W, H = cfg.hardware.tv.resolution_px
        bottom = H - 0.5 if include_bottom else H * (1.0 - cfg.patterns.hidden_bottom_fraction) - 0.5
        poly = np.array([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, bottom], [-0.5, bottom]])
        mask = np.zeros((camera.height, camera.width), dtype=np.uint8)

        def fill(poly_tv: np.ndarray, value: int) -> None:
            pts_m = tv_px_to_m_local(_densify(np.asarray(poly_tv, dtype=np.float64), 32), cfg)
            pts = np.asarray(pose_mod.project_tv_points(pts_m, camera, pr.pose), dtype=np.float64).reshape(-1, 2)
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], value)

        fill(poly, 1)
        for zone in [*self._code_zones_tv_px(), *(exclusions_tv_px or [])]:
            fill(np.asarray(zone), 0)
        return mask.astype(np.float32)

    def _code_zones_tv_px(self) -> list[np.ndarray]:
        """TV polygons of the identification codes (marker + white quiet zone + one more quiet zone for the blur).

        Every pattern carries its code: these areas are neither flat, nor black, nor the same from one pattern to
        the next, so they are excluded from the uniformity, flicker, moire, noise and black measurements.
        """
        try:
            patterns = _module("studio.patterns")
            rects = patterns.reserved_rects(self.cfg)
            margin = float(patterns.quiet_zone_px(self.cfg.patterns.codes.size_px))
        except (KeyError, AttributeError):   # test doubles without the layout
            return []
        out = []
        for (x0, y0, x1, y1) in rects:
            a, b = x0 - 0.5 - margin, y0 - 0.5 - margin
            c, d = x1 - 0.5 + margin, y1 - 0.5 + margin
            out.append(np.array([[a, b], [c, b], [c, d], [a, d]], dtype=np.float64))
        return out

    def _exclusion_cam(self, camera: CameraModel, pr: PoseResult, probe: Optional[ProbePosition]) -> Optional[np.ndarray]:
        """Camera mask (bool, True = excluded) of the zone hidden by the probe."""
        if probe is None or not probe.exclusion_zone_tv_px:
            return None
        full = self.visible_tv_mask(camera, pr, include_bottom=True)
        without = self.visible_tv_mask(camera, pr, [probe.exclusion_zone_tv_px], include_bottom=True)
        return (full > 0.5) & (without < 0.5)

    def _analyze_all(self, views: list[tuple[Pattern, list[Frame]]], geo: dict[str, Any],
                     camera: CameraModel) -> tuple[Calibration, dict[str, np.ndarray]]:
        cfg, th = self.cfg, self.cfg.thresholds
        pr: PoseResult = geo["pose"]
        probe: Optional[ProbePosition] = geo.get("probe")
        exclusions = [probe.exclusion_zone_tv_px] if probe is not None and probe.exclusion_zone_tv_px else []
        mask = self.visible_tv_mask(camera, pr, exclusions)
        criteria: list[Criterion] = []

        ok_geo = (pr.reprojection_error_px <= cfg.geometry.max_reprojection_error_px
                  and pr.marker_count >= cfg.geometry.min_markers)
        criteria.append(_criterion("geometry", ok_geo, round(pr.reprojection_error_px, 3),
                                   cfg.geometry.max_reprojection_error_px, TEXT_CRIT_GEOMETRY))

        by_kind: dict[str, list[tuple[Pattern, list[Frame]]]] = {}
        for pattern, frames in views:
            by_kind.setdefault(pattern.kind, []).append((pattern, frames))

        # -- flats (reference = closest to the neutral background, i.e. 50 %; the others, e.g. 18 %)
        flats = by_kind.get("flat", [])
        if not flats:
            raise CalibrationError(TEXT_NO_FLAT_PATTERN)
        neutral = float(np.mean(cfg.patterns.neutral_background))
        flats.sort(key=lambda pf: abs(float(np.mean(pf[0].meta.get("rgb", [neutral]))) - neutral))
        ref_pattern, ref_frames = flats[0]
        ref_image = mean_frames(ref_frames)
        flat_images = [mean_frames(f) for _, f in flats]

        # -- flicker
        flicker_frames = (by_kind.get("flicker") or [(ref_pattern, ref_frames)])[0][1]
        flicker = _module("studio.analysis.flicker").analyze([f.image for f in flicker_frames], mask, cfg)
        criteria.append(_criterion("flicker", flicker.ok, round(float(flicker.amplitude), 5),
                                   th.flicker_amplitude_max, TEXT_CRIT_FLICKER))

        # -- moire (worst orientation, against the 50 % flat)
        moire: Optional[MoireResult] = None
        moire_mod = _module("studio.analysis.moire")
        for _pattern, frames in by_kind.get("moire", []):
            r = moire_mod.analyze(mean_frames(frames), ref_image, mask, cfg)
            if moire is None or r.score > moire.score:
                moire = r
        if moire is not None:
            criteria.append(_criterion("moire", moire.ok, round(float(moire.score), 4), th.moire_score_max,
                                       moire.instruction or TEXT_CRIT_MOIRE))

        # -- colour: input-domain gain maps, patches -> LUT (cross-validation), seam correction
        exclusion_cam = self._exclusion_cam(camera, pr, probe)
        delta_e, lut, gain, seam_correction, to_light = self._fit_color(views, camera, pr, flat_images, mask,
                                                                        exclusion_cam)
        criteria.append(_criterion("delta_e_mean", delta_e["mean"] < th.delta_e_mean_max, round(delta_e["mean"], 3),
                                   th.delta_e_mean_max, TEXT_CRIT_DE_MEAN))
        criteria.append(_criterion("delta_e_max", delta_e["max"] < th.delta_e_max, round(delta_e["max"], 3),
                                   th.delta_e_max, TEXT_CRIT_DE_MAX))
        if "top_band_mean" in delta_e:
            criteria.append(_criterion("delta_e_top_band", delta_e["top_band_mean"] < th.delta_e_mean_max,
                                       round(delta_e["top_band_mean"], 3), th.delta_e_mean_max, TEXT_CRIT_DE_TOP))

        # -- noise (frames of the 50 % flat)
        noise: NoiseModel = _module("studio.color.noise").measure_noise([f.image for f in ref_frames], mask, cfg)

        # -- blacks and reflections. Empty set: the uniform black level is the room reflected by the panel; it is
        # part of what the LUT measured (filmed TV and extension stay matched), so only localised reflections
        # (blotches) fail here. The black is kept as the reference against which the recalibration measures the
        # lift brought by the ring light once the presenter is seated.
        blacks = None
        black_image = None
        if by_kind.get("black"):
            black_image = mean_frames(by_kind["black"][0][1])
            blacks = _module("studio.analysis.blacks").analyze(black_image, mask, cfg)
            criteria.append(_criterion("reflections", not blacks.blotches, TEXT_YES if blacks.blotches else TEXT_NO,
                                       TEXT_NO, TEXT_CRIT_REFLECTIONS))

        # -- lit top edge of the panel against the computed seam (overscan, pixel-to-panel offset)
        edge_offset = self._seam_edge(ref_image, black_image, geo["seam"], to_light)
        if edge_offset is None:
            criteria.append(_criterion("seam_edge", False, TEXT_NOT_MEASURED, cfg.geometry.max_seam_edge_offset_px,
                                       TEXT_CRIT_SEAM_EDGE_UNMEASURED))
        else:
            criteria.append(_criterion("seam_edge", abs(edge_offset) <= cfg.geometry.max_seam_edge_offset_px,
                                       round(edge_offset, 2), cfg.geometry.max_seam_edge_offset_px,
                                       TEXT_CRIT_SEAM_EDGE))

        # -- optics: focus distance (probe depth) and panel blur (marker edges)
        optics = self._measure_optics(geo, camera, pr, probe, mask, to_light)

        # -- placement (optical blur of the panel against moire)
        if probe is not None:
            blur = self._tv_blur(probe.screen_gap_m, probe.camera_distance_m)
            if blur is not None:
                criteria.append(_criterion("placement", blur >= th.tv_blur_min_px, round(blur, 2),
                                           th.tv_blur_min_px, TEXT_CRIT_PLACEMENT))

        calib = Calibration(
            version=CALIBRATION_VERSION,
            date=datetime.now().isoformat(timespec="seconds"), mode=self.mode, camera=camera, pose=pr,
            seam=geo["seam"], probe=probe, flicker=flicker, moire=moire, blacks=blacks,
            delta_e={k: float(v) for k, v in delta_e.items()}, noise=noise_to_dict(noise),
            lighting=self.lighting, optics=optics, seam_edge_offset_px=edge_offset,
            criteria=criteria, ready=all(c.ok for c in criteria))
        arrays = {"lut": lut, "gain": gain, "mask": geo["extension_mask"], "tv_mask": mask,
                  "reference": to_uint8(ref_image)}
        if seam_correction is not None:
            arrays["seam_correction"] = np.asarray(seam_correction, dtype=np.float64)
        if black_image is not None:
            arrays["black_reference"] = np.asarray(black_image, dtype=np.float32)
        return calib, arrays

    def _seam_edge(self, flat: np.ndarray, black: Optional[np.ndarray], seam: Seam,
                   to_light: Any) -> Optional[float]:
        """Lit top edge of the panel (flat minus black) minus the computed seam, camera pixels; None if unknown."""
        if black is None:
            return None
        r = _module("studio.geometry.edge").lit_edge_offset(flat, black, seam, to_light)
        if r is None:
            return None
        self._measurements({"seam_edge": {"offset_px": r.offset_px, "spread_px": r.spread_px, "columns": r.columns}})
        return float(r.offset_px)

    def _measure_optics(self, geo: dict[str, Any], camera: CameraModel, pr: PoseResult,
                        probe: Optional[ProbePosition], mask: np.ndarray, to_light: Any) -> dict[str, Any]:
        """Blur model measurements (`Calibration.optics`): the focus distance is the depth of the probe marker
        (it stands where the presenter's head will be), the panel blur is measured on the marker edges and gives
        the blur per circle-of-confusion diameter (it also absorbs an f-number different from the configured one).
        """
        cfg = self.cfg
        optics_mod = _module("studio.geometry.optics")
        out: dict[str, Any] = {"tv_distance_m": float(optics_mod.panel_depth_at_seam(pr.pose, cfg))}
        if probe is not None and probe.camera_z_m:
            out["focus_m"], out["focus_source"] = float(probe.camera_z_m), "probe"
            self._instruct(TEXT_FOCUS_MEASURED, "info", "empty_calibration", m=f"{probe.camera_z_m:.2f}")
        else:
            out["focus_source"] = "assumption"
            self._instruct(TEXT_FOCUS_ASSUMED, "info", "empty_calibration",
                           m=f"{cfg.setup_assumptions.camera_to_presenter_m:.2f}")
        focus = out.get("focus_m", cfg.setup_assumptions.camera_to_presenter_m)
        pb = None
        if geo.get("markers"):
            pb = _module("studio.geometry.psf").measure_panel_blur(geo["image"], geo["markers"], camera, pr.pose,
                                                                   cfg, valid_mask=mask, to_light=to_light)
        k = None
        if pb is not None:
            out.update({"panel_sigma_measured_px": pb.sigma_px, "panel_sigma_spread_px": pb.spread_px,
                        "panel_edges": pb.edges, "panel_depth_m": pb.depth_m})
            k = optics_mod.sigma_per_coc_from_panel(pb.sigma_px, pb.depth_m, focus, cfg, camera)
        lo, hi = cfg.render.blur_sigma_per_coc_range
        if k is not None and lo <= k <= hi:
            out["sigma_per_coc"], out["sigma_per_coc_source"] = float(k), "panel"
            self._instruct(TEXT_PANEL_BLUR, "info", "empty_calibration", sigma=f"{pb.sigma_px:.2f}", edges=pb.edges)
        else:
            out["sigma_per_coc_source"] = "config"
            self._instruct(TEXT_PANEL_BLUR_UNMEASURED, "info", "empty_calibration")
        self._measurements({"optics": dict(out)})
        return out

    def blur_model(self, calib: Calibration) -> Any:
        """Calibrated blur model of the renders (`studio.geometry.optics.BlurModel`)."""
        pose = calib.pose.pose if calib.pose is not None else None
        return _module("studio.geometry.optics").blur_model(self.cfg, calib.camera, pose, calib.optics)

    def _measure_patches(self, pattern: Pattern, frames: list[Frame], camera: CameraModel, pr: PoseResult,
                         exclusion_cam: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(sent rgb N×3, measured raw camera rgb N×3, top_band N, raw camera position N×2) of the valid patches."""
        patches_mod = _module("studio.color.patches")
        meta = pattern.meta.get("patches") or []
        H = np.asarray(pr.H_tv_to_cam, dtype=np.float64)
        values, valid = patches_mod.extract_patches([f.image for f in frames], pattern, camera, H, self.cfg,
                                                    exclusion_cam=exclusion_cam)
        values = np.asarray(values, dtype=np.float64).reshape(-1, 3)
        valid = np.asarray(valid, dtype=bool).reshape(-1) & np.all(np.isfinite(values), axis=1)
        if not valid.any():
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=bool), np.zeros((0, 2))
        centres = np.asarray([p["center_px"] for p in meta], dtype=np.float64)
        points = tv_px_to_camera_raw(centres, camera, H)[valid]
        sent = np.asarray([p["rgb"] for p in meta], dtype=np.float64)[valid]
        top = np.asarray([bool(p.get("top_band", False)) for p in meta], dtype=bool)[valid]
        return sent, values[valid], top, points

    def _fit_color(self, views: list[tuple[Pattern, list[Frame]]], camera: CameraModel, pr: PoseResult,
                   flat_images: list[np.ndarray], mask: np.ndarray, exclusion_cam: Optional[np.ndarray]
                   ) -> tuple[dict[str, float], np.ndarray, np.ndarray, Optional[np.ndarray], Any]:
        """Colour model (`studio.color.model`): (ΔE stats, LUT, input-domain gain (H, W, 3), seam correction,
        camera -> light conversion).

        1. per-channel gain maps of the flats in the sRGB-decoded domain, LUT fitted on the normalised patches:
           a first estimate of the centre response;
        2. the gain maps again, in the light domain (the flats seen through the inverse of that centre response),
           and the LUT fitted on the patches as `camera = LUT(enc(G_in · dec(sent)))`;
        3. the seam correction fitted on the top-band patches.
        ΔE: cross-validation (a stratified share of the patches is kept aside; the top-band ones are predicted with
        the seam correction).
        """
        cfg = self.cfg
        lut_mod = _module("studio.color.lut")
        de_mod = _module("studio.color.delta_e")
        uni = _module("studio.color.uniformity")
        cm = _module("studio.color.model")
        apply_fn = lut_mod.apply_lut
        ins, outs, tops, pts = [], [], [], []
        for pattern, frames in views:
            if not pattern.meta.get("patches"):
                continue
            s, m, t, q = self._measure_patches(pattern, frames, camera, pr, exclusion_cam)
            ins.append(s)
            outs.append(m)
            tops.append(t)
            pts.append(q)
        x = np.concatenate(ins) if ins else np.zeros((0, 3))
        y = np.concatenate(outs) if outs else np.zeros((0, 3))
        top = np.concatenate(tops) if tops else np.zeros(0, dtype=bool)
        points = np.concatenate(pts) if pts else np.zeros((0, 2))
        if len(x) < 10:
            raise CalibrationError(TEXT_TOO_FEW_PATCHES, n=len(x))

        def gains(to_light: Any) -> np.ndarray:
            maps = [np.asarray(uni.gain_map(img, mask, cfg, per_channel=True, to_light=to_light), np.float32)
                    for img in flat_images]
            g = np.asarray(uni.combine(maps), dtype=np.float32)
            return g if g.ndim == 3 else np.repeat(g[..., None], 3, axis=2)

        gain0 = gains(None)
        lut0 = np.asarray(lut_mod.fit_lut(x, lut_mod.normalize_by_gain(y, sample_map(gain0, points)), cfg),
                          dtype=np.float32)
        gain = gains(cm.light_from_camera(lut0, apply_fn))
        x_in = cm.with_gain(x, sample_map(gain, points)).astype(np.float64)

        rng = np.random.default_rng(int(self.param("validation_seed")))
        frac = float(self.param("validation_fraction"))
        val = np.zeros(len(x), dtype=bool)
        for group in (np.flatnonzero(top), np.flatnonzero(~top)):   # stratified split
            n_val = int(round(len(group) * frac))
            if n_val:
                val[rng.choice(group, size=n_val, replace=False)] = True

        def predict(lut: np.ndarray, seam: Optional[np.ndarray], sel: np.ndarray) -> np.ndarray:
            out = cm.predict(lut, x_in[sel], apply_fn)
            if seam is not None and (sel & top).any():
                t_sel = top[sel]
                out[t_sel] = cm.predict(lut, cm.apply_seam_correction(x_in[sel][t_sel], seam), apply_fn)
            return out

        lut_val = np.asarray(lut_mod.fit_lut(x_in[~val], y[~val], cfg), dtype=np.float32)
        seam_val = cm.fit_seam_correction(x_in[top & ~val], y[top & ~val], lut_val, cfg, apply_fn)
        de_val = np.asarray(de_mod.delta_e_2000(predict(lut_val, seam_val, val), y[val]), np.float64).reshape(-1)
        lut = np.asarray(lut_mod.fit_lut(x_in, y, cfg), dtype=np.float32)
        seam = cm.fit_seam_correction(x_in[top], y[top], lut, cfg, apply_fn)
        everything = np.ones(len(x), dtype=bool)
        de_all = np.asarray(de_mod.delta_e_2000(predict(lut, seam, everything), y), np.float64).reshape(-1)
        if not len(de_val):
            de_val = de_all
        res = {"mean": float(de_val.mean()), "max": float(de_val.max()), "fit_mean": float(de_all.mean()),
               "patch_count": float(len(x)), "validation_count": float(val.sum())}
        top_val = top[val] if val.any() else np.zeros(0, dtype=bool)
        if top_val.any():
            res["top_band_mean"] = float(de_val[top_val].mean())
            res["top_band_max"] = float(de_val[top_val].max())
        elif top.any():
            res["top_band_mean"] = float(de_all[top].mean())
            res["top_band_max"] = float(de_all[top].max())
        if top_val.any():   # same validation patches without the seam correction (diagnostic)
            sel = val & top
            raw = np.asarray(de_mod.delta_e_2000(cm.predict(lut_val, x_in[sel], apply_fn), y[sel]), np.float64)
            res["top_band_uncorrected_mean"] = float(np.mean(raw))
        return res, lut, gain, seam, cm.light_from_camera(lut, apply_fn)

    # ------------------------------------------------------------------ backdrop
    async def prepare_backdrop(self, scene_id: str, preset: Optional[str] = None) -> Any:
        """Prepare and show the backdrop of a scene, then compare the filmed backdrop with the plate just below the
        seam (criterion `seam_match`). A scene with a "blender" section: Blender window sequence (`preset`, default
        `DEFAULT_BLENDER_PRESET`) post-processed into a loop (`_prepare_loop`). Otherwise: render the scene (TV view
        with a guard band, camera view), build the TV image and the plate with the calibrated blur and colour models,
        show the backdrop (id −1). Returns the compositor."""
        cfg = self.cfg
        self._not_while_shooting()
        self._step("backdrop", "running")
        try:
            scene = load_scene(cfg, scene_id)   # checks the id and that the scene exists
            calib = self.current_calibration()
            if calib is None or calib.pose is None:
                raise CalibrationError(TEXT_NO_CALIBRATION)
            if scene.get("blender"):
                blender = self._blender()
                if blender is not None:
                    await self._update_relight(scene_id, scene)
                    compositor = await self._prepare_loop(scene_id, scene, calib, blender, preset)
                    await self._after_backdrop(scene_id)
                    return compositor
                self._instruct(TEXT_BLENDER_MISSING, "info", "backdrop", scene=scene_id)
            self._release_backdrop()
            engine = self._engine()
            pose = calib.pose.pose
            model = self.blur_model(calib)
            margin = int(model.tv_margin_px())
            self._instruct(TEXT_RENDERING, "info", "backdrop", scene=scene_id)
            rgb_tv, depth_tv = await engine.render(scene_id, "tv", calib.camera, pose, margin_px=margin)
            W, H = cfg.hardware.tv.resolution_px
            if np.asarray(rgb_tv).shape[:2] == (H, W):
                margin = 0   # engine without guard band
            rgb_cam, depth_cam = await engine.render(scene_id, "camera", calib.camera, pose)
            plate_mod = _module("studio.render.plate")
            tv_image = await asyncio.to_thread(plate_mod.build_tv_image, rgb_tv, depth_tv, cfg,
                                               camera=calib.camera, pose=pose, blur_model=model, margin_px=margin)
            plate: Plate = await asyncio.to_thread(
                plate_mod.build_extension_plate, rgb_cam, depth_cam, cfg, camera=calib.camera,
                lut=self.arrays.get("lut"), gain=self.arrays.get("gain"), mask=self.arrays.get("mask"),
                blur_model=model, pose=pose, seam_correction=self.arrays.get("seam_correction"))
            tv_image = np.asarray(tv_image)
            self._check_luminance(tv_image)
            await self.display.show(tv_image, BACKDROP_ID)
            self.backdrop_shown = True
            self._n({"type": "session.backdrop", "shown": True, "scene_id": scene_id})
            compositing = _module("studio.compositing")
            self.compositor = compositing.Compositor(plate, cfg, noise_model=self.noise_model(), seed=0)
            self.expected_view = await asyncio.to_thread(expected_camera_view, tv_image, calib.camera,
                                                         np.asarray(calib.pose.H_tv_to_cam))
            self.plate, self.backdrop_image, self.scene_id = plate, tv_image, scene_id
            self._n({"type": "session.scene", "scene_id": scene_id})
            exclude = self._last_occluder if self._last_occluder is not None else \
                self._exclusion_cam(calib.camera, calib.pose, calib.probe)
            seam_crit = await self._check_seam(plate, calib, exclude)
            if seam_crit is not None:
                self.calibration = calib.model_copy(update={
                    "criteria": _replace_criteria(calib.criteria, [seam_crit]),
                    "ready": calib.ready and seam_crit.ok})
                self._publish_result(self.calibration, "backdrop")
            self._step("backdrop", "ok" if seam_crit is None or seam_crit.ok else "failed", scene_id)
            await self._after_backdrop(scene_id)
            return self.compositor
        except Exception as exc:
            self._fail_step("backdrop", TEXT_BACKDROP_FAILED, exc)
            self._fail_alert("backdrop", TEXT_BACKDROP_FAILED, exc)
            if not self.backdrop_shown:
                await self._restore_tv()
            raise

    async def _after_backdrop(self, scene_id: str) -> None:
        """A backdrop chosen after the seating and recalibration: everything is ready -> ready to shoot."""
        calib = self.calibration
        if self._seated and calib is not None and calib.ready and self.backdrop_shown:
            self._state("ready")
            self._step("ready", "ok")
            self._instruct(TEXT_START_RECORDING, "action", "ready")
            self._n({"type": "ready_to_shoot"})

    def _blender(self) -> Any:
        """The Blender engine when Blender can run, else None."""
        e = self.blender_engine
        if e is None:
            try:
                e = _module("studio.render.blender").BlenderEngine(self.cfg)
            except Exception as exc:
                log.warning("Blender engine unavailable: %s", exc)
                return None
            self.blender_engine = e
        elif not hasattr(e, "render_window_sequence") and callable(e):
            e = e()
        available = getattr(e, "available", None)
        if callable(available) and not available():
            return None
        return e

    def _calibration_stamp(self, calib: Calibration) -> str:
        """Folder name of the calibration (`<YYYYMMDD-HHMMSS>`), the key of its prepared backdrops."""
        if self.calibration_path is not None:
            return Path(self.calibration_path).name
        for rel in (calib.files or {}).values():
            head = Path(str(rel)).parts[0] if Path(str(rel)).parts else ""
            if SCENE_ID_RE.fullmatch(head or ""):
                return head
        return re.sub(r"[^0-9]", "", calib.date)[:8] + "-" + re.sub(r"[^0-9]", "", calib.date)[8:14]

    def _progress(self, label: str) -> Callable[..., None]:
        """Progress callback (any thread) reporting the "backdrop" step every PROGRESS_STEP."""
        last = [-1.0]

        def report(*args: Any) -> None:
            done, total = (args[-2], args[-1]) if len(args) >= 2 else (args[0], 1)
            total = max(1, int(total))
            frac = int(done) / total
            if frac - last[0] >= PROGRESS_STEP or int(done) >= total:
                last[0] = frac
                self._step("backdrop", "running", label, pct=int(round(frac * 100)), done=int(done), total=total)
        return report

    async def _prepare_loop(self, scene_id: str, scene: dict[str, Any], calib: Calibration, blender: Any,
                            preset: Optional[str]) -> Any:
        """Blender scene: window sequence (reused when the pose allows it), post-processing in parallel processes,
        loop on the TV, compositor with the plate index selector, closed-loop seam check."""
        cfg = self.cfg
        loops = _module("studio.render.loops")
        compositing = _module("studio.compositing")
        section = scene.get("blender") or {}
        frames = int(section.get("loop_frames", 1) or 1)
        preset = preset or DEFAULT_BLENDER_PRESET
        pose = calib.pose.pose
        model = self.blur_model(calib)
        margin = int(model.tv_margin_px())
        near: dict[str, Any] = {}
        result = loops.find_reusable_render(scene_id, pose, cfg, frames=frames, preset=preset, relight=self.relight,
                                            camera=calib.camera, margin_px=margin, blur_model=model,
                                            diagnostics=near)
        if result is not None:
            self._instruct(TEXT_RENDER_REUSED, "info", "backdrop", scene=scene_id)
        else:
            if near:   # why the closest stored render is not reused
                log.info("Closest stored render of %s: parallax %.2f px (camera centre %.1f mm, %.3f deg away)",
                         scene_id, near["parallax_px"], near["shift_mm"], near["angle_deg"])
                self._instruct(TEXT_RENDER_NOT_REUSED, "info", "backdrop", px=f"{near['parallax_px']:.2f}",
                               max=f"{cfg.animation.reuse_max_parallax_px:g}", mm=f"{near['shift_mm']:.1f}")
            self._instruct(TEXT_RENDERING_LOOP, "info", "backdrop", scene=scene_id, frames=frames)
            if hasattr(blender, "on_progress"):
                blender.on_progress = self._progress(TEXT_RENDER_PROGRESS)
            result = await self._in_thread(blender.render_window_sequence, scene_id, calib.camera, pose, None,
                                           preset, self.relight, margin_px=margin)
        art = loops.CalibrationArtifacts.from_calibration(calib, self.arrays, self._calibration_stamp(calib))
        self._release_backdrop()   # Windows: a mapped plates.npy cannot be replaced
        workers = int(self.param("post_workers")) or None
        prepared = await self._in_thread(loops.post_window_sequence, result, art, cfg, workers,
                                         progress=self._progress(TEXT_POST_PROGRESS), blur_model=model,
                                         cancel=self._abort)
        motion = prepared.seam_motion or {}
        if motion and not motion.get("ok", True):
            self._instruct(TEXT_SEAM_MOTION, "alert", "backdrop", px=f"{motion.get('max_motion_px', 0):.2f}",
                           max=f"{motion.get('motion_threshold', 0):g}", luma=f"{motion.get('max_luma_change', 0):.4f}",
                           lmax=f"{motion.get('luma_threshold', 0):g}")
        closure = prepared.closure or {}
        if closure and not closure.get("ok", True):
            self._instruct(TEXT_LOOP_NOT_CLOSED, "alert", "backdrop")
        self._measurements({"backdrop_loop": {"frames": prepared.frames, "fps": prepared.fps,
                                              "reused": prepared.meta.get("reused"), "seam_motion": motion,
                                              "closure": closure, "timings": prepared.meta.get("timings")}})
        tv_image = np.asarray(prepared.tv_first)
        self._check_luminance(tv_image)
        self.backdrop, self.scene_id = prepared, scene_id
        self.backdrop_image = tv_image
        self.selector = PlateIndexSelector(prepared.frames, prepared.fps, cfg,
                                           loop_clock=getattr(self.display, "loop_clock", None),
                                           frame_clock=self.frame_clock, latency_s=self.display_latency(),
                                           thumbs=prepared.thumbs, thumb_mask=prepared.thumb_mask,
                                           exclusion=self._last_occluder, now=self.clock)
        await self._show_backdrop()
        self.compositor = compositing.Compositor(prepared, cfg, noise_model=self.noise_model(), seed=0,
                                                 index_selector=self.selector)
        self.plate = prepared.plate(0)
        self.expected_view = await asyncio.to_thread(expected_camera_view, tv_image, calib.camera,
                                                     np.asarray(calib.pose.H_tv_to_cam))
        self._n({"type": "session.scene", "scene_id": scene_id})
        exclude = self._last_occluder if self._last_occluder is not None else \
            self._exclusion_cam(calib.camera, calib.pose, calib.probe)
        seam_crit = await self._check_seam(self.plate, calib, exclude)
        if seam_crit is not None:
            self.calibration = calib.model_copy(update={
                "criteria": _replace_criteria(calib.criteria, [seam_crit]),
                "ready": calib.ready and seam_crit.ok})
            self._publish_result(self.calibration, "backdrop")
        self._step("backdrop", "ok" if seam_crit is None or seam_crit.ok else "failed", scene_id)
        return self.compositor

    def _collect_backdrop_frames(self) -> list[Frame]:
        """Frames of the backdrop (no code): the first `backdrop_settle_s` of frame clock are skipped (display
        latency), then `patterns.frames_per_pattern` frames are kept."""
        cfg = self.cfg
        settle = float(self.param("backdrop_settle_s"))
        if settle < 0:
            settle = float(cfg.capture.max_latency_s)
        n = int(cfg.patterns.frames_per_pattern)
        fps = float(cfg.hardware.camera.fps)
        deadline = time.monotonic() + 3.0 * (settle + n / fps) + float(cfg.capture.stream_timeout_s)
        sub = self.distributor.subscribe()
        if callable(getattr(sub, "flush", None)):
            sub.flush()
        watch = StreamWatch(self, "backdrop")
        kept: list[Frame] = []
        t0: Optional[float] = None
        try:
            while len(kept) < n and time.monotonic() < deadline and not self._abort.is_set():
                frame = sub.read()
                if frame is None:
                    if sub.closed:
                        break
                    watch.none()
                    continue
                watch.frame()
                if t0 is None:
                    t0 = float(frame.t)
                if float(frame.t) - t0 >= settle:
                    kept.append(frame)
        finally:
            sub.close()
        return kept

    async def _check_seam(self, plate: Plate, calib: Calibration,
                          exclude: Optional[np.ndarray]) -> Optional[Criterion]:
        """Closed loop: the filmed backdrop against the plate just below the seam (`studio.analysis.seam_check`)."""
        if calib.seam is None:
            return None
        frames = await asyncio.to_thread(self._collect_backdrop_frames)
        if not frames:
            return None
        self.check_frame_size(frames[0])
        if self.backdrop is not None and self.selector is not None and self.backdrop.frames > 1:
            # the filmed frames show several loop frames: compare with the mean of their plates
            plate = self.backdrop.mean_plate([self.selector(f.t, f.image) for f in frames])
        mod = _module("studio.analysis.seam_check")
        r = await asyncio.to_thread(mod.check_seam, [f.image for f in frames], plate.rgb, calib.seam, self.cfg,
                                    exclude)
        if r is None:
            return None
        ok = mod.seam_check_ok(r, self.cfg)
        ratio = "-" if r.sharpness_ratio is None else f"{r.sharpness_ratio:.2f}"
        self._measurements({"seam_check": {"delta_e_mean": r.delta_e_mean, "delta_e_p95": r.delta_e_p95,
                                           "lab_bias": r.lab_bias, "sharpness_ratio": r.sharpness_ratio,
                                           "pixels": r.pixels}})
        self._instruct(TEXT_SEAM_CHECK, "info", "backdrop", de=f"{r.delta_e_mean:.2f}", p95=f"{r.delta_e_p95:.2f}",
                       ratio=ratio)
        return _criterion("seam_match", ok, round(r.delta_e_mean, 3), self.cfg.thresholds.delta_e_mean_max,
                          TEXT_CRIT_SEAM_MATCH)

    def _check_luminance(self, tv_image: np.ndarray) -> None:
        """Anti-reflection check: no large dark area (the panel reflects the room in the blacks)."""
        sc = self.cfg.scenes
        img = to_float(np.asarray(tv_image))
        step = max(1, img.shape[0] // int(self.param("luminance_subsample_px")))
        L = lstar_from_srgb(img[::step, ::step])
        dark = float((L < sc.min_lstar).mean())
        mean = float(L.mean())
        self._measurements({"backdrop_dark_fraction": dark, "backdrop_mean_lstar": mean})
        if dark > sc.max_dark_fraction:
            self._instruct(TEXT_DARK_AREAS, "alert", "backdrop", pct=f"{dark * 100:.1f}", lstar=f"{sc.min_lstar:.0f}")
        if mean < sc.min_mean_lstar:
            self._instruct(TEXT_DARK_BACKDROP, "alert", "backdrop", mean=f"{mean:.0f}", min=f"{sc.min_mean_lstar:.0f}")

    # ------------------------------------------------------------------ seating and recalibration
    async def seating_and_recalibration(self) -> Calibration:
        self._not_while_shooting()
        calib = self.current_calibration()
        if calib is None or calib.pose is None or calib.seam is None:
            raise CalibrationError(TEXT_NO_CALIBRATION)
        camera, pr, seam = calib.camera, calib.pose, calib.seam
        try:
            # 1. remove the probe
            self._state("remove_probe")
            self._step("remove_probe", "running")
            self._instruct(TEXT_REMOVE_PROBE, "action", "remove_probe")
            self._stage("remove_probe")
            await asyncio.to_thread(self._wait_probe_removed, camera, pr)
            self._step("remove_probe", "ok")

            # 2. presenter seating
            self._state("seating")
            self._step("seating", "running")
            self._instruct(TEXT_SIT_DOWN, "action", "seating")
            self._stage("seating")
            body = await asyncio.to_thread(self._wait_seated, camera, pr, seam)
            if self._abort.is_set():
                raise CalibrationError(TEXT_ABORTED)
            self.body = body
            body_criteria = self._body_criteria(body)
            self._step("seating", "ok" if all(c.ok for c in body_criteria) else "failed")

            # 3. short recalibration
            self._state("recalibration")
            self._step("recalibration", "running")
            recal_criteria = await self._short_recalibration(camera, pr)

            # 4. final backdrop, then the real seam filmed with the presenter seated (outside their silhouette);
            #    without a backdrop the TV goes back to its idle screen (never left on the black pattern)
            if await self._show_backdrop():
                if self.selector is not None:
                    self.selector.set_exclusion(self._last_occluder)
                if self.plate is not None:
                    seam_crit = await self._check_seam(self.plate, calib, self._last_occluder)
                    if seam_crit is not None:
                        recal_criteria = recal_criteria + [seam_crit]
            else:
                await self._show_idle()
            criteria = _replace_criteria(calib.criteria, body_criteria + recal_criteria)
            calib = calib.model_copy(update={"criteria": criteria, "ready": all(c.ok for c in criteria),
                                             "date": datetime.now().isoformat(timespec="seconds")})
            self.calibration_path = self.storage.save(calib, self.arrays)
            self.calibration = calib = self.storage.load(self.calibration_path)
            self._step("recalibration", "ok" if all(c.ok for c in recal_criteria) else "failed")

            self._publish_result(calib, "recalibration")
            self._seated = True
            if calib.ready and self.backdrop_shown:
                self._state("ready")
                self._step("ready", "ok")
                self._instruct(TEXT_START_RECORDING, "action", "ready")
                self._n({"type": "ready_to_shoot"})
            elif calib.ready:   # everything measured is good, but no backdrop on the TV: no green light yet
                self._step("ready", "todo")
                self._instruct(TEXT_CHOOSE_SCENE, "action", "backdrop")
            else:
                self._step("ready", "failed", TEXT_FAILED_CRITERIA,
                           names=", ".join(c.name for c in calib.criteria if not c.ok))
            return calib
        except Exception as exc:
            self._light("red")
            self._fail_alert("seating", TEXT_SEATING_FAILED, exc)
            await self._restore_tv()
            raise

    def _wait_probe_removed(self, camera: CameraModel, pr: PoseResult) -> None:
        probe_mod = _module("studio.geometry.probe")
        end = time.monotonic() + float(self.param("probe_removal_timeout_s"))
        absent_in_a_row = 0
        needed = self.cfg.patterns.frames_per_pattern
        sub = self.distributor.subscribe()
        watch = StreamWatch(self, "remove_probe")
        try:
            while time.monotonic() < end and not self._abort.is_set():
                if self._confirmed("remove_probe"):
                    return
                frame = sub.read()
                if frame is None:
                    if sub.closed or self._abort.is_set():
                        break
                    watch.none()
                    continue
                watch.frame()
                if probe_mod.locate_probe(frame.image, camera, pr.pose, self.cfg) is None:
                    absent_in_a_row += 1
                    if absent_in_a_row >= needed:
                        return
                else:
                    absent_in_a_row = 0
        finally:
            sub.close()
            self._reset_confirmation("remove_probe")
        raise CalibrationError(TEXT_PROBE_STILL_THERE)

    def _wait_seated(self, camera: CameraModel, pr: PoseResult, seam: Seam) -> BodyAnalysis:
        body_mod = _module("studio.geometry.body")
        th = self.cfg.thresholds
        end = time.monotonic() + float(self.param("seating_timeout_s"))
        needed = self.cfg.patterns.frames_per_pattern
        good = 0
        last: Optional[BodyAnalysis] = None
        last_text = ""
        sub = self.distributor.subscribe()
        watch = StreamWatch(self, "seating")
        try:
            while time.monotonic() < end and not self._confirmed("seating") and not self._abort.is_set():
                frame = sub.read()
                if frame is None:
                    if sub.closed or self._abort.is_set():
                        break
                    watch.none()
                    continue
                watch.frame()
                a: BodyAnalysis = body_mod.analyze_body(frame.image, seam, camera, pr.pose, self.cfg,
                                                        expected_tv_image=self.expected_view)
                last = a
                if not a.person_detected:
                    good = 0
                    continue
                text, params = "", {}
                if a.margin_px is not None and a.margin_px < th.head_margin_px:
                    text, params = TEXT_HEAD_TOO_HIGH, {"margin": f"{a.margin_px:.0f}",
                                                        "needed": f"{th.head_margin_px:.0f}"}
                elif a.tv_bottom_hidden is False:
                    text = TEXT_TV_BOTTOM_VISIBLE
                if text:
                    good = 0
                    if text != last_text:
                        self._instruct(text, "action", "seating", **params)
                        last_text = text
                    continue
                good += 1
                if good >= needed:
                    return a
        finally:
            sub.close()
            self._reset_confirmation("seating")
        return last or BodyAnalysis(method="none", person_detected=False)

    def _body_criteria(self, a: BodyAnalysis) -> list[Criterion]:
        th = self.cfg.thresholds
        if not a.person_detected:
            if self.mode == "simulation":
                return [_criterion("head_margin", True, TEXT_NOT_MEASURED, th.head_margin_px)]
            return [_criterion("head_margin", False, TEXT_NOT_MEASURED, th.head_margin_px, TEXT_CRIT_NOT_DETECTED)]
        out = []
        if a.margin_px is not None:
            out.append(_criterion("head_margin", a.margin_px >= th.head_margin_px, round(a.margin_px, 1),
                                  th.head_margin_px, TEXT_CRIT_HEAD))
        if a.tv_bottom_hidden is not None:
            out.append(_criterion("tv_bottom_hidden", bool(a.tv_bottom_hidden), TEXT_YES if a.tv_bottom_hidden else TEXT_NO,
                                  TEXT_YES, TEXT_CRIT_TV_BOTTOM))
        return out

    async def _short_recalibration(self, camera: CameraModel, pr: PoseResult) -> list[Criterion]:
        """What depends on the presenter: moire around them, reflected light, exposure, top-band ΔE."""
        patterns = _module("studio.patterns")
        sequence = list(patterns.recalibration_sequence(
            self.cfg, None, visible_tv_px=[self.camera_field_tv_px(camera, pr).tolist()]))
        views: list[tuple[Pattern, list[Frame]]] = []
        for i, pattern in enumerate(sequence):
            self._instruct(TEXT_RECALIBRATION_PROGRESS, "info", "recalibration", i=i + 1, n=len(sequence),
                           name=pattern_label(pattern))
            views.append((pattern, await self.acquire(pattern)))
        return await asyncio.to_thread(self._analyze_recalibration, views, camera, pr)

    def _analyze_recalibration(self, views: list[tuple[Pattern, list[Frame]]], camera: CameraModel,
                               pr: PoseResult) -> list[Criterion]:
        cfg, th = self.cfg, self.cfg.thresholds
        mask = self.arrays.get("tv_mask")
        if mask is None:
            mask = self.visible_tv_mask(camera, pr)
        reference = self.arrays.get("reference")
        ref_float = None if reference is None else to_float(np.asarray(reference))
        criteria: list[Criterion] = []
        flat_now = next((mean_frames(f) for p, f in views if p.kind == "flat"), None)
        black_now = next((mean_frames(f) for p, f in views if p.kind == "black"), None)
        black_ref = self.arrays.get("black_reference")
        occluder = self._occluder(flat_now, black_now, ref_float, black_ref)
        self._last_occluder = occluder
        worst: Optional[MoireResult] = None
        base = flat_now if flat_now is not None else ref_float
        if base is not None:
            moire_mod = _module("studio.analysis.moire")
            for p, frames in views:
                if p.kind == "moire":
                    r = moire_mod.analyze(mean_frames(frames), base, mask, cfg)
                    if worst is None or r.score > worst.score:
                        worst = r
        if worst is not None:
            criteria.append(_criterion("moire_presenter", worst.ok, round(float(worst.score), 4), th.moire_score_max,
                                       worst.instruction or TEXT_CRIT_MOIRE_PRESENTER))
        de_mod = _module("studio.color.delta_e")
        # light reflected by the presenter onto the screen: current flat vs empty-set flat, measured in the part of
        # the screen the presenter cannot hide (above the head top, else the upper half of the visible TV)
        if flat_now is not None and ref_float is not None and ref_float.shape == flat_now.shape:
            sel = mask > 0.5
            rows = np.flatnonzero(sel.any(axis=1))
            if len(rows):
                head = self.body.head_top_px if self.body is not None else None
                limit = head if head is not None else (rows[0] + rows[-1]) / 2.0
                sel = sel & (np.arange(sel.shape[0])[:, None] < limit)
            if sel.any():
                a = np.median(flat_now[sel], axis=0, keepdims=True)   # robust to occlusion
                b = np.median(ref_float[sel], axis=0, keepdims=True)
                de = float(np.asarray(de_mod.delta_e_2000(a, b)).reshape(-1)[0])
                criteria.append(_criterion("stray_light", de < th.light_drift_delta_e, round(de, 3),
                                           th.light_drift_delta_e, TEXT_CRIT_STRAY_LIGHT))
        # blacks lifted by the ring light: black now vs the empty-set black (same room, no presenter)
        if black_now is not None and black_ref is not None and np.shape(black_ref) == black_now.shape:
            sel = mask > 0.5
            if occluder is not None:
                sel = sel & ~occluder
            if sel.sum() >= 100:
                r = _module("studio.analysis.blacks").analyze(black_now, sel.astype(np.float32), cfg,
                                                              reference_image=np.asarray(black_ref))
                criteria.append(_criterion("blacks", r.ok, round(float(r.lift), 4) + 0.0, th.black_lift_max,
                                           r.instruction or TEXT_CRIT_BLACKS))
        # top-band ΔE with the empty-set colour model (LUT, input-domain gain, seam correction)
        lut, gain = self.arrays.get("lut"), self.arrays.get("gain")
        if lut is not None and gain is not None:
            lut_mod = _module("studio.color.lut")
            cm = _module("studio.color.model")
            xs, ys, gs = [], [], []
            for p, frames in views:
                if not p.meta.get("patches"):
                    continue
                s, m, top, q = self._measure_patches(p, frames, camera, pr, occluder)
                xs.append(s[top])
                ys.append(m[top])
                gs.append(sample_map(gain, q[top]))
            x = np.concatenate(xs) if xs else np.zeros((0, 3))
            if len(x):
                y = np.concatenate(ys)
                pred = cm.predict_camera(lut, x, np.concatenate(gs), self.arrays.get("seam_correction"),
                                         lut_mod.apply_lut)
                de = np.asarray(de_mod.delta_e_2000(pred, y)).reshape(-1)
                criteria.append(_criterion("delta_e_top_band_presenter", float(de.mean()) < th.delta_e_mean_max,
                                           round(float(de.mean()), 3), th.delta_e_mean_max, TEXT_CRIT_DE_TOP_PRESENTER))
        # exposure on the face
        latest = self.distributor.latest_frame()
        if latest is not None:
            exposure = _module("studio.analysis.exposure")
            h, w = latest.image.shape[:2]
            top_px = self.body.head_top_px if self.body and self.body.head_top_px is not None else 0.0
            y0 = int(min(max(0.0, top_px), h - 1))
            roi = (0, y0, w, h - y0)   # (x, y, width, height): below the top of the head
            for ins in exposure.exposure_advice(latest.image, roi, cfg) or []:
                self._instruction(ins, "recalibration")
        return criteria

    def _occluder(self, flat_now: Optional[np.ndarray], black_now: Optional[np.ndarray],
                  flat_ref: Optional[np.ndarray], black_ref: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """bool (H, W) camera mask of what stands in front of the panel (the presenter), True = hidden.

        Where the camera sees the panel, the 50 % flat and the black pattern differ as much as during the empty
        calibration; in front of it (presenter, chair) they barely differ. Dilated by `occluder_dilate_px`.
        """
        if flat_now is None or flat_ref is None or np.shape(flat_now) != np.shape(flat_ref):
            return None
        if black_now is not None and black_ref is not None and np.shape(black_now) == np.shape(black_ref):
            now = np.mean(flat_now - black_now, axis=2)
            ref = np.mean(np.asarray(flat_ref) - np.asarray(black_ref), axis=2)
            hidden = (ref > float(self.param("occluder_delta"))) & (now < 0.5 * ref)
        else:   # no black: the presenter is where the flat changed a lot
            hidden = np.max(np.abs(flat_now - flat_ref), axis=2) > float(self.param("occluder_delta"))
        k = int(self.param("occluder_dilate_px"))
        return cv2.dilate(hidden.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0

    # ------------------------------------------------------------------ shooting
    @property
    def shooting(self) -> bool:
        return self._shoot_thread is not None and self._shoot_thread.is_alive()

    async def shoot(self) -> str:
        """Start the compositing loop (thread): compose, record, publish the preview, monitor."""
        if self.shooting:
            raise CalibrationError(TEXT_ALREADY_SHOOTING)
        if self.compositor is None:
            raise CalibrationError(TEXT_NO_BACKDROP)
        self.check_frame_size(self.distributor.latest_frame())
        cfg = self.cfg
        if self.selector is not None:
            self.selector.set_exclusion(self._last_occluder)   # the presenter hides part of the filmed TV
        compositing = _module("studio.compositing")
        folder = project_path(cfg, cfg.recording.folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.video_file = str(folder / f"{datetime.now():%Y%m%d-%H%M%S}_{self.scene_id or 'scene'}.mp4")
        width, height = cfg.hardware.camera.resolution_px
        recorder = compositing.Recorder(self.video_file, width, height, cfg.hardware.camera.fps, cfg)
        self._forward_notices(recorder, "shooting")
        if not cfg.recording.audio.enabled:
            self._instruct(TEXT_NO_AUDIO, "info", "shooting")
        preview = self.preview if self.preview is not None else compositing.PreviewStream()
        monitor = self._create_drift_monitor()
        self._stop_shooting.clear()
        self.shooting_error = None
        self._notices_sent = len(getattr(recorder, "notices", None) or [])
        # not a daemon: the interpreter waits for the video to be finalised (Ctrl+C, closed console window)
        self._shoot_thread = threading.Thread(target=self._shoot_loop, args=(recorder, preview, monitor),
                                              name="shooting", daemon=False)
        self._state("shooting")
        self._stage("shooting")
        self._n({"type": "session.recording", "active": True, "duration_s": 0.0, "file": self.video_file})
        self._shoot_thread.start()
        return self.video_file

    def _create_drift_monitor(self) -> Any:
        """Reference = the current raw frame (presenter seated, backdrop shown); fixed zone = above the TV."""
        latest = self.distributor.latest_frame()
        fixed_mask = self.arrays.get("mask")   # wall above the TV: fixed, never crossed by the presenter
        if latest is None or fixed_mask is None:
            return None
        drift = _module("studio.analysis.drift")
        return drift.DriftMonitor(latest.image, fixed_mask, None, self.cfg)

    def _forward_notices(self, recorder: Any, step: str, start: int = 0) -> int:
        """Send the recorder's notices (ffmpeg missing, audio unavailable...) to the presenter; returns the count."""
        notices = list(getattr(recorder, "notices", None) or [])
        for ins in notices[start:]:
            self._instruction(ins, step)
        return len(notices)

    def _shoot_loop(self, recorder: Any, preview: Any, monitor: Any) -> None:
        cfg = self.cfg
        fps = cfg.hardware.camera.fps
        drift_every = max(1, int(round(fps * float(self.param("drift_period_s")))))
        body_every = max(1, int(round(fps * float(self.param("body_period_s")))))
        calib = self.calibration
        body_mod = _module("studio.geometry.body") if calib is not None and calib.seam is not None else None
        sub = self.distributor.subscribe()
        stream_timeout = float(cfg.capture.stream_timeout_s)
        if hasattr(sub, "timeout_s"):
            sub.timeout_s = min(float(sub.timeout_s), stream_timeout)   # the watchdog needs short reads
        n = 0
        t0 = time.monotonic()
        last_frame = t0
        last_report = t0
        stream_lost = False
        times: list[float] = []      # frame clock, sliding window (delivered frame rate)
        window = max(2, int(round(2 * fps)))
        reported_drops = 0
        active: set[str] = set()

        def report(code: str, on: bool, text: str, **params: Any) -> None:
            if on and code not in active:
                active.add(code)
                self._alert(code, text, **params)
                self._light("orange")
            elif not on and code in active:
                active.discard(code)
                if not active and not stream_lost:
                    self._light("green")

        def recording_state(now: float) -> None:
            self._n({"type": "session.recording", "active": True, "duration_s": now - t0, "file": self.video_file})

        try:
            while not self._stop_shooting.is_set():
                frame = sub.read()
                now = time.monotonic()
                if frame is None:
                    if sub.closed or self._abort.is_set():
                        break
                    if not stream_lost and now - last_frame > stream_timeout:
                        stream_lost = True
                        log.error("Camera stream lost while shooting (%.1f s without a frame)", now - last_frame)
                        self._alert("stream_lost", TEXT_STREAM_LOST, blocking=True, s=f"{stream_timeout:g}")
                        self._light("red")
                    if now - last_report >= float(self.param("drift_period_s")):
                        last_report = now
                        recording_state(now)
                    continue
                last_frame = now
                if stream_lost:
                    stream_lost = False
                    self._n({"type": "alert.clear", "code": "stream_lost"})   # back to "shooting" (not "alert")
                    self._instruct(TEXT_STREAM_BACK, "info", "shooting")
                    self._light("orange" if active else "green")
                comp = self.compositor
                out = comp.compose(frame) if getattr(comp, "animated", False) else comp.compose(frame.image)
                recorder.write(out, frame.t)
                if preview is not None:
                    preview.publish(out)
                n += 1
                times.append(float(frame.t))
                if len(times) > window:
                    del times[0]
                if monitor is not None and n % drift_every == 0:
                    st = monitor.check(frame.image)
                    report("camera_moved", st.camera_moved, TEXT_CAMERA_MOVED, px=f"{st.shift_px:.1f}")
                    report("light_changed", st.light_changed, TEXT_LIGHT_CHANGED)
                sel = self.selector
                if sel is not None and n % drift_every == 0 and callable(getattr(sel, "sync_report", None)):
                    sync = sel.sync_report()
                    if sync["ok"] is not None:
                        report("plate_sync", not sync["ok"], TEXT_PLATE_SYNC,
                               pct=f"{100 * sync['offset_share']:.0f}", max=f"{100 * sync['max_share']:.0f}")
                if body_mod is not None and n % body_every == 0:
                    a = body_mod.analyze_body(frame.image, calib.seam, calib.camera, calib.pose.pose, cfg,
                                              expected_tv_image=self.expected_view)
                    report("head_over_seam", a.person_detected and a.margin_px is not None and a.margin_px < 0,
                           TEXT_HEAD_OVER_SEAM)
                if n % drift_every == 0:
                    last_report = now
                    recording_state(now)
                    # delivered frame rate (frame clock) and lost frames
                    if len(times) == window and times[-1] > times[0]:
                        measured = (len(times) - 1) / (times[-1] - times[0])
                        report("camera_fps", abs(measured / fps - 1.0) > cfg.capture.fps_tolerance,
                               TEXT_FPS_MISMATCH, fps=f"{measured:.2f}", expected=f"{fps:g}")
                    drops = int(getattr(sub, "dropped", 0) or 0) + int(getattr(recorder, "duplicated", 0) or 0)
                    if drops > reported_drops:
                        reported_drops = drops
                        self._alert("frames_dropped", TEXT_FRAMES_DROPPED, n=drops)
                    self._measurements({"recording": {
                        "frames": int(getattr(recorder, "frame_count", n) or n),
                        "duplicated": int(getattr(recorder, "duplicated", 0) or 0),
                        "dropped": int(getattr(recorder, "dropped", 0) or 0) + int(getattr(sub, "dropped", 0) or 0),
                        "measured_fps": None if len(times) < 2 or times[-1] <= times[0]
                        else (len(times) - 1) / (times[-1] - times[0]),
                        "plate_sync": None if self.selector is None or not hasattr(self.selector, "sync_report")
                        else self.selector.sync_report()}})
        except Exception as exc:
            self.shooting_error = _error_text(exc)
            log.exception("Shooting loop interrupted")
            self._alert("shooting", TEXT_SHOOTING_FAILED, blocking=True, error=error_param(exc))
        finally:
            sub.close()
            try:
                recorder.close()
            except Exception as exc:
                log.exception("Closing the recorder")
                if self.shooting_error is None:
                    self.shooting_error = _error_text(exc)
                    self._light("red")
                    self._alert("recording", TEXT_RECORDING_FAILED, blocking=True, error=error_param(exc))
            self._forward_notices(recorder, "shooting", self._notices_sent)
            self._n({"type": "session.recording", "active": False, "duration_s": time.monotonic() - t0,
                     "file": self.video_file})

    async def stop(self) -> Optional[str]:
        """Stop shooting and close the video; returns its path. "Video saved" only when the file is there."""
        thread = self._shoot_thread
        if thread is None:
            return None
        self._stop_shooting.set()
        await asyncio.to_thread(thread.join)
        self._shoot_thread = None
        if self.shooting_error is None:
            f = Path(self.video_file) if self.video_file else None
            if f is None or not f.exists() or f.stat().st_size == 0:
                self.shooting_error = "missing"
                self._light("red")
                self._alert("recording", TEXT_VIDEO_MISSING, blocking=True, file=self.video_file)
            else:
                self._state("ready")
                self._instruct(TEXT_VIDEO_SAVED, "info", "ready", file=self.video_file)
        return self.video_file

    def abort(self) -> None:
        """Server shutdown: every running wait returns, a running Blender render or post-processing is stopped (our
        own processes only) and shooting stops."""
        self._abort.set()
        self._stop_shooting.set()
        engine = self.blender_engine
        if engine is not None and callable(getattr(engine, "cancel", None)):
            engine.cancel()

    def stop_now(self) -> None:
        """Synchronous stop (server shutdown): waits until the recorder has finalised the video."""
        self._stop_shooting.set()
        if self._shoot_thread is not None:
            self._shoot_thread.join()

    # ------------------------------------------------------------------ lighting
    # -- TV light transport and relighting (ARCHITECTURE.md §13) --------------------------------------------
    def _has_transport(self) -> bool:
        flow = self.lighting_flow
        if flow is None:
            return False
        if getattr(flow, "arrays", None) is None and self.mode == "real":   # never a real room's in simulation
            try:
                flow.load_latest()
            except Exception as exc:
                log.warning("Stored TV light transport unreadable: %s", exc)
                return False
        return getattr(flow, "arrays", None) is not None

    async def capture_tv_light(self, flow: Any, scene_id: Optional[str] = None, *,
                               restart: bool = False) -> Optional[RelightParams]:
        """Room + TV light transport (`LightingFlow.capture_room_and_transport`: black, the white zones and full
        white on the TV, one HDR each), then the backdrop relighting of the selected scene; a calibrated Blender
        backdrop is prepared again with it. The TV shows the backdrop again afterwards."""
        if self.shooting:
            raise CalibrationError(TEXT_LIGHTING_WHILE_SHOOTING)
        self.lighting_flow = flow
        self._backdrop_hidden()
        try:
            if self.mode == "simulation":   # kept apart: never loaded as the real room's transport
                transport, arrays = await flow.capture_room_and_transport(save=False, restart=restart)
                folder = (project_path(self.cfg, self.cfg.session.lighting_folder) / "simulation"
                          / datetime.now().strftime("%Y%m%d-%H%M%S"))
                tv_light = _module("studio.lighting.tv_light")
                flow.transport = await asyncio.to_thread(tv_light.save_transport, transport, arrays, folder)
            else:
                await flow.capture_room_and_transport(restart=restart)
        except Exception as exc:
            # the reason reaches the pilot (step detail + alert); the captures already merged are kept by the flow,
            # so pressing the button again resumes at the first missing image
            self._fail_step("lighting", TEXT_LIGHTING_FAILED, exc)
            self._fail_alert("lighting", TEXT_LIGHTING_FAILED, exc)
            raise
        finally:
            await self._restore_tv()
        self.relight_scene = None
        scene_id = scene_id or self.scene_id
        if not scene_id:
            return None
        scene = load_scene(self.cfg, scene_id)
        shown = self._shown_relight(scene_id)
        params = await self._update_relight(scene_id, scene)
        calib = self.current_calibration()
        if params is not None and shown is not _NOTHING_SHOWN and \
                _module("studio.render.loops").relight_reusable(shown, params, self.cfg):
            # within the reuse tolerances of the loop on the TV: keep it (and its relighting, for the caches)
            self.relight = shown
            self._instruct(TEXT_RELIGHT_UNCHANGED, "info", "lighting")
            return shown
        if params is not None and calib is not None and calib.pose is not None and self._blender() is not None:
            await self.prepare_backdrop(scene_id)
        return params

    def _shown_relight(self, scene_id: str) -> Any:
        """Relighting of the prepared Blender loop of `scene_id` on the TV (None: authored lighting), or
        `_NOTHING_SHOWN`."""
        b = self.backdrop
        if b is None or not self.backdrop_shown or getattr(b, "scene_id", None) != scene_id:
            return _NOTHING_SHOWN
        render = (getattr(b, "meta", None) or {}).get("render") or {}
        r = render.get("relight")
        return None if r is None else RelightParams.model_validate(r)

    async def _update_relight(self, scene_id: str, scene: dict[str, Any]) -> Optional[RelightParams]:
        """Relight parameters of a Blender scene from the stored transport (kept when already solved for it)."""
        if not scene.get("blender") or not self._has_transport():
            return self.relight if self.relight_scene == scene_id else None
        if self.relight_scene == scene_id and self.relight is not None:
            return self.relight
        params = await self.lighting_flow.compute_relight(scene, render_tv_preview=self._relight_preview(scene_id))
        self.relight, self.relight_scene = params, scene_id
        self._measurements({"relight": {"scene_id": scene_id, **params.model_dump(mode="json")}})
        return params

    def _preview_pose(self) -> tuple[CameraModel, Any]:
        calib = self.current_calibration()
        if calib is not None and calib.pose is not None:
            return calib.camera, calib.pose.pose
        return _module("studio.geometry.calculator").pose_from_assumptions(self.cfg.setup_assumptions, self.cfg)

    def _relight_preview(self, scene_id: str) -> Optional[Callable[[RelightParams], np.ndarray]]:
        """Low-resolution TV image of frame 0 relit with the given parameters (Blender "preview" preset), for the
        fixed-point iterations of the relight solver; None without Blender."""
        blender = self._blender()
        if blender is None:
            return None
        camera, pose = self._preview_pose()
        window = _module("studio.render.window")
        loops = _module("studio.render.loops")
        failed = [False]

        def preview(params: RelightParams) -> np.ndarray:
            import shutil
            import tempfile
            folder = Path(tempfile.mkdtemp(prefix="relight-"))
            try:
                result = blender.render_window_sequence(scene_id, camera, pose, [0], RELIGHT_PREVIEW_PRESET, params,
                                                        folder, margin_px=0)
                rgb, _pos = loops.load_window_frame(result.color_paths[0], result.position_paths[0])
                tv = window.tv_image_from_window(rgb, result.window, self.cfg)
                small = cv2.resize(np.asarray(tv, np.float32), RELIGHT_PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
                return to_uint8(np.clip(small, 0.0, 1.0))
            except Exception as exc:
                if not failed[0]:
                    failed[0] = True
                    self._instruct(TEXT_RELIGHT_PREVIEW_FAILED, "info", "lighting", error=_error_text(exc))
                raise
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        return preview

    async def lighting_test(self, flow: Any, scenes: Optional[list[str]] = None) -> dict[str, Any]:
        """Lighting-test protocol (`LightingFlow.validate`): each backdrop on the TV, measured against predicted
        lighting at the head. Default backdrops: the built-in bright test images plus the selected scene. Blender
        scenes are shown as their relit preview render. The TV shows the backdrop again afterwards."""
        if self.shooting:
            raise CalibrationError(TEXT_LIGHTING_WHILE_SHOOTING)
        self.lighting_flow = flow
        if self.mode == "simulation" and getattr(flow, "arrays", None) is None:
            await self.capture_tv_light(flow)   # the simulation always measures its own (never a real room's)
        validation = _module("studio.lighting.validation")
        items: list[Any] = []
        if scenes:
            items += [str(s) for s in scenes]
        else:
            items += list(validation.builtin_test_images(self.cfg))
            if self.scene_id:
                items.append(self.scene_id)

        async def tv_image_for(scene_id: str) -> np.ndarray:
            scene = load_scene(self.cfg, scene_id)
            preview = self._relight_preview(scene_id) if scene.get("blender") else None
            if preview is not None:
                params = await self._update_relight(scene_id, scene)
                if params is None:
                    params = _module("studio.lighting.relight").authored_params(scene)
                return await asyncio.to_thread(preview, params)
            return await asyncio.to_thread(validation.scene_tv_image, self.cfg, scene_id)

        self._backdrop_hidden()
        try:
            report = await flow.validate(items, tv_image_for=tv_image_for)
        except Exception as exc:
            self._fail_alert("lighting", TEXT_LIGHTING_TEST_FAILED, exc)
            raise
        finally:
            await self._restore_tv()
        results = report.get("items") or []
        summary = [{"name": r.get("name"), "ok": r.get("ok"),
                    **{k: (r.get("metrics") or {}).get(k) for k in LIGHTING_TEST_METRICS}} for r in results]
        path = lighting_report_path(report)
        n_ok = sum(1 for r in results if r.get("ok"))
        # (the protocol already sent its own instruction and a short measurement; this one adds the numbers)
        self._measurements({"lighting_test": {"ok": n_ok == len(results) and bool(results), "passed": n_ok,
                                              "total": len(results), "items": summary, "report": path}})
        return report

    async def process_brackets(self, paths: list[str | Path], exposure_times_s: list[float],
                               scene_id: Optional[str] = None) -> tuple[LightingAnalysis, Optional[Instruction]]:
        """Merge the 360 camera brackets into an HDRI, analyse it and advise where to put the ring light."""
        cfg = self.cfg
        self._step("lighting", "running")
        try:
            if len(paths) != len(exposure_times_s) or len(paths) < 2:
                raise CalibrationError(TEXT_BRACKETS_NEEDED)
            hdr_mod = _module("studio.lighting.hdr")
            analysis_mod = _module("studio.lighting.analysis")
            hdr = await asyncio.to_thread(hdr_mod.merge_brackets, [str(p) for p in paths],
                                          [float(t) for t in exposure_times_s])
            folder = project_path(cfg, cfg.session.lighting_folder)
            folder.mkdir(parents=True, exist_ok=True)
            hdr_path = folder / f"hdri_{datetime.now():%Y%m%d-%H%M%S}.hdr"
            await asyncio.to_thread(hdr_mod.write_hdr, hdr_path, hdr)
            analysis: LightingAnalysis = await asyncio.to_thread(analysis_mod.analyze_hdri, hdr, cfg)
            (folder / f"{hdr_path.stem}.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
            self.lighting = analysis
            advice: Optional[Instruction] = None
            scene_id = scene_id or self.scene_id
            if scene_id:
                scene = load_scene(cfg, scene_id)
                advice_mod = _module("studio.lighting.advice")
                advice = advice_mod.ring_light_advice(analysis, scene.get("key_light"), cfg)
                self._instruction(advice, "lighting")
            else:
                self._instruct(TEXT_CHOOSE_SCENE_FOR_LIGHT, "info", "lighting")
            self._measurements({"lighting": {"cct_k": analysis.cct_k, "duv": analysis.duv,
                                             "azimuth_deg": analysis.azimuth_deg,
                                             "elevation_deg": analysis.elevation_deg,
                                             "directional_fraction": analysis.directional_fraction,
                                             "hdri": str(hdr_path)}})
            self._step("lighting", "ok", TEXT_LIGHTING_DETAIL, cct=f"{analysis.cct_k:.0f}")
            return analysis, advice
        except Exception as exc:
            self._fail_step("lighting", TEXT_LIGHTING_FAILED, exc)
            self._fail_alert("lighting", TEXT_LIGHTING_FAILED, exc)
            raise
