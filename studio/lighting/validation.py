"""Lighting-test protocol: measured vs predicted light at the head position (ARCHITECTURE.md §13).

For each backdrop (or test image): show it on the TV, wait for a probe bracket set (folder mode,
`studio.lighting.insta360`), merge it to HDR, predict the HDR from the TV light transport
(`studio.lighting.tv_light.predict_hdr`) and compare:

- `direction_error_deg`: angle between the net light vectors (Σ Y·d·dΩ, the first moment of the radiance: robust,
  linear in the HDR) of the measured and predicted HDRs; `dominant_direction_error_deg` (the dominant direction of
  `analyze_hdri`, source-based) and `tv_direction_error_deg` (TV light alone) are reported too;
- `intensity_ratio`: measured / predicted sphere energy (luminance); `tv_intensity_ratio`: the same on the TV light
  alone (HDR − room);
- `cct_difference_k`: measured − predicted CCT (`analyze_hdri`, whole sphere);
- `zone_residuals`: per TV zone, the least-squares scale a_k fitting the measured TV light with the predicted zone
  contributions (M ≈ Σ a_k · P_k, luminance), minus 1 (0 = the zone's light is exactly predicted; None when the
  zone carries less than 1 % of the predicted TV light). Reported without pass/fail unless `test_thresholds` has a
  `zone_residual` key;
- `residual_l1`: Σ |measured − predicted| / Σ predicted (luminance, solid-angle weighted).

Pass/fail: `lighting.test_thresholds` (`direction_deg`, `intensity_ratio` as the tolerated |ratio − 1|, `cct_k`).
Report: `<session.lighting_folder>/tests/<YYYYMMDD-HHMMSS>/report.md` + `report.json` (English, numbers), with
the measured and predicted HDRs.

Works with the real TV and probe (`studio.orchestrator.tv.TVDisplay` + `FolderHDRProvider`) and with a simulator:
any `Display` plus an HDR provider callable `provider(name) -> HDR` (sync or async).
"""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

import cv2
import numpy as np

from studio.config import project_path
from studio.contracts import Config, Instruction, TVLightTransport
from studio.i18n import nested
from studio.image_io import read_image, to_uint8
from studio.lighting import tv_light

HDRProvider = Callable[[str], Union[np.ndarray, Awaitable[np.ndarray]]]
Notify = Callable[[dict[str, Any]], None]

TEST_DISPLAY_ID_BASE = tv_light.DISPLAY_ID_BASE + 100
MIN_ZONE_SHARE = 0.01            # zones carrying less of the predicted TV light have no residual
ZONE_RIDGE = 1e-3                # regularisation of the per-zone fit (relative to the mean diagonal)
FOLDER_POLL_S = 1.0
MERGE_WIDTH_PX = 2048            # brackets are downscaled to this width before the HDR merge (0 = keep)
CALIBRATION_WIDTH_PX = 512       # brackets used to calibrate the joint camera response
DEBEVEC_SAMPLES = 70             # pixel samples of the response calibration (OpenCV default; cost ~ samples^2)

TEXT_TAKE_BRACKETS = ("Lighting capture '{name}': take a bracket set with the 360 camera at your head position, "
                      "then export it to {folder} (or send it with the \"Send the brackets\" button or the relay; "
                      "waiting up to {min} min).")
TEXT_BRACKETS_TIMEOUT = "No new bracket set in {folder} after {s} s."
TEXT_BURST_USED = "Lighting capture '{name}': burst of {n} brackets merged ({first} to {last} s)."
TEXT_STALE_BURST = ("A bracket set taken before the TV showed '{name}' was ignored ({n} photos): take a new one now "
                    "that the image is on the TV.")
TEXT_TEST_RESULT = ("Lighting test '{name}': direction {deg}°, intensity x{ratio}, colour temperature {dk} K apart: "
                    "{verdict}.")
TEXT_TEST_DONE = "Lighting test finished: {passed} of {total} backdrops within the thresholds. Report: {path}"
TEXT_PASS = "within the thresholds"
TEXT_FAIL = "outside the thresholds"


class LightingError(RuntimeError):
    """Lighting protocol problem. `text` / `params`: English presenter message (translated by the notifier)."""

    def __init__(self, text: str, **params: Any):
        self.text = text
        self.params = params
        super().__init__(text.format(**params) if params else text)


def _emit(notify: Optional[Notify], ev: dict[str, Any]) -> None:
    if notify is None:
        return
    try:
        notify(ev)
    except Exception:   # a notifier must never break the protocol
        pass


def instruct(notify: Optional[Notify], text: str, level: str = "info", step: str = "lighting", **params: Any) -> None:
    _emit(notify, {"type": "instruction", "instruction": Instruction(text=text, level=level, step=step,
                                                                     params=params)})


async def call_provider(provider: HDRProvider, name: str) -> np.ndarray:
    """Call a sync or async HDR provider."""
    out = provider(name)
    if inspect.isawaitable(out):
        out = await out
    return tv_light.as_hdr(out)


# ---------------------------------------------------------------------------
# Folder mode (Insta360 export folder)
# ---------------------------------------------------------------------------

class FolderHDRProvider:
    """Waits for a NEW bracket burst in `folder` for each request and merges it to a linear HDR.

    For each capture the files already in the folder are ignored (they were taken before the TV showed this image;
    `ignore_existing`), a burst is taken once it is COMPLETE (`expected_brackets` photos, default
    `lighting.aeb_brackets`, 0 = as many as the first burst of the session) and its files have not changed for
    `settle_s` (`lighting.burst_settle_s`), and a burst is never used twice. With EXIF capture times, a burst taken
    before the TV showed the image is rejected: capture k needs EXIF_k ≥ shown_k + offset, where offset = the
    smallest (EXIF − arrival time) seen so far, a lower bound of the camera clock offset (arrival is after the
    capture). `waiting_for` names the capture being waited for (uploads of the pilot page / relay are routed to
    `folder` meanwhile).

    Radiometric scale: `HDR_k − HDR_black` needs every capture on ONE scale, so 8-bit brackets are merged with ONE
    camera response (Debevec). A response calibrated on a single burst is poorly constrained where that scene has
    no pixel (the room alone has few bright pixels), so the response is calibrated JOINTLY on every burst collected
    so far that shares the same exposure times (the brackets of the bursts placed side by side), and `finalize()`
    re-merges every capture with the final joint response and freezes it. A frozen response (`use_response`, e.g.
    the one stored with a transport) is used as is. Brackets are area-downscaled to `merge_width_px` before
    merging; 16-bit / float brackets are linear and merged without a response. No MTB alignment by default
    (`align_images`): the probe stays on its stand during an AEB burst, and MTB finds spurious shifts on
    low-texture panoramas (seen on synthetic rooms), which ruins the response calibration."""

    def __init__(self, cfg: Config, folder: str | Path, notify: Optional[Notify] = None, *,
                 timeout_s: Optional[float] = None, poll_s: float = FOLDER_POLL_S,
                 settle_s: Optional[float] = None, merge_width_px: int = MERGE_WIDTH_PX,
                 ignore_existing: bool = True, response: Optional[np.ndarray] = None,
                 align_images: bool = False, expected_brackets: Optional[int] = None,
                 wall_clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.folder = Path(folder)
        self.notify = notify
        lc = tv_light._lighting(cfg)
        self.timeout_s = float(lc.capture_timeout_s if timeout_s is None else timeout_s)
        self.poll_s = float(poll_s)
        self.settle_s = float(lc.burst_settle_s if settle_s is None else settle_s)
        self.expected_brackets = int(lc.aeb_brackets if expected_brackets is None else expected_brackets)
        self.session_brackets: Optional[int] = None   # photos of the first burst (when expected_brackets is 0)
        self.wall_clock = wall_clock
        self.camera_offset_s: Optional[float] = None  # lower bound of camera clock − wall clock (EXIF − arrival)
        self.ignore_existing = bool(ignore_existing)
        self.waiting_for: Optional[str] = None
        self.merge_width_px = int(merge_width_px)
        self.align_images = bool(align_images)
        self.response: Optional[np.ndarray] = None
        self.frozen = False
        self.bursts: dict[str, tuple[list[Path], list[float]]] = {}
        self.consumed: set[str] = set()
        if response is not None:
            self.use_response(response)
        if ignore_existing:
            self.mark_existing()

    def forget(self) -> None:
        """Start a new measurement: forget the bursts collected so far (not the response of a frozen provider)."""
        self.bursts.clear()
        if not self.frozen:
            self.response = None

    def mark_existing(self) -> None:
        """Every file now in the folder is ignored from now on (taken before the image now shown)."""
        if self.folder.is_dir():
            self.consumed |= {p.name for p in self.folder.iterdir() if p.is_file()}

    def _complete(self, paths: Sequence[Path]) -> bool:
        need = self.expected_brackets or self.session_brackets or 0
        return len(paths) >= need if not self.expected_brackets else len(paths) == need

    @staticmethod
    def _capture_times(paths: Sequence[Path]) -> list[float]:
        from studio.lighting.insta360 import read_exif
        return [t for t in (read_exif(p)[1] for p in paths) if t is not None]

    def use_response(self, response: np.ndarray) -> None:
        """Merge every later capture with this (256, 1, 3) camera response."""
        self.response = np.ascontiguousarray(np.asarray(response, dtype=np.float32).reshape(256, 1, 3))
        self.frozen = True

    def new_bursts(self) -> list[tuple[list[Path], list[float]]]:
        from studio.lighting.insta360 import list_bursts
        if not self.folder.is_dir():
            return []
        bursts = list_bursts(self.folder, tv_light.analysis_cfg(self.cfg))
        return [b for b in bursts if not any(p.name in self.consumed for p in b[0])]

    async def wait_burst(self, name: str = "", shown_wall: Optional[float] = None
                         ) -> tuple[list[Path], list[float]]:
        """The first new, complete, settled burst taken after `shown_wall` (wall clock of the TV display; checked
        once the camera clock offset is known)."""
        deadline = time.monotonic() + self.timeout_s
        signature, since = None, 0.0
        while True:
            bursts = await asyncio.to_thread(self.new_bursts)
            chosen = None
            for paths, times in bursts:
                if not self._complete(paths):
                    continue   # still being exported, or a partial burst
                if shown_wall is not None and self.camera_offset_s is not None:
                    taken = await asyncio.to_thread(self._capture_times, paths)
                    if taken and min(taken) < shown_wall + self.camera_offset_s:
                        self.consumed.update(p.name for p in paths)   # taken before the TV showed the image
                        instruct(self.notify, TEXT_STALE_BURST, "alert", name=name, n=len(paths))
                        continue
                chosen = (paths, times)
                break
            if chosen is not None:
                paths, times = chosen
                sig = tuple((p.name, p.stat().st_size) for p in paths)
                now = time.monotonic()
                if sig != signature:
                    signature, since = sig, now
                elif now - since >= self.settle_s:
                    return paths, times
            if time.monotonic() > deadline:
                raise LightingError(TEXT_BRACKETS_TIMEOUT, folder=str(self.folder), s=f"{self.timeout_s:.0f}")
            await asyncio.sleep(self.poll_s)

    def _load(self, paths: Sequence[str | Path], times: Sequence[float], width: int = 0
              ) -> tuple[list[np.ndarray], np.ndarray]:
        """Brackets sorted by exposure, downscaled to `width` (0 = `merge_width_px`) and aligned."""
        from studio.lighting import hdr as hdr_mod
        images = [read_image(p) for p in paths]
        w = width or self.merge_width_px
        if w > 0 and images[0].shape[1] > w:
            h = max(2, int(round(images[0].shape[0] * w / images[0].shape[1])))
            images = [cv2.resize(i, (w, h), interpolation=cv2.INTER_AREA) for i in images]
        t = np.asarray(times, dtype=np.float32)
        order = np.argsort(t, kind="stable")
        images = [np.ascontiguousarray(images[i]) for i in order]
        t = np.ascontiguousarray(t[order])
        if self.align_images and len(images) > 1:
            images, _ = hdr_mod.align(images)
        return images, t

    @staticmethod
    def _times_key(times: Sequence[float]) -> tuple[float, ...]:
        return tuple(sorted(float(f"{float(x):.4g}") for x in times))   # EXIF float vs float32

    def calibrate(self, times: Sequence[float]) -> np.ndarray:
        """Joint Debevec response of the stored bursts with these exposure times (brackets side by side)."""
        key = self._times_key(times)
        group = [b for b in self.bursts.values() if self._times_key(b[1]) == key]
        if not group:
            raise ValueError("No stored burst with these exposure times")
        loaded = [self._load(p, t, CALIBRATION_WIDTH_PX) for p, t in group]
        h = loaded[0][0][0].shape[0]
        joint = []
        for i in range(len(key)):
            row = [imgs[i] if imgs[i].shape[0] == h else
                   cv2.resize(imgs[i], (int(round(imgs[i].shape[1] * h / imgs[i].shape[0])), h),
                              interpolation=cv2.INTER_AREA) for imgs, _ in loaded]
            joint.append(np.ascontiguousarray(np.hstack(row)))
        return cv2.createCalibrateDebevec(DEBEVEC_SAMPLES).process(joint, loaded[0][1])

    def merge(self, paths: Sequence[str | Path], times: Sequence[float]) -> np.ndarray:
        """HDR of one burst with the current response (calibrated jointly when not frozen)."""
        from studio.lighting import hdr as hdr_mod
        images, t = self._load(paths, times)
        if images[0].dtype != np.uint8:
            return hdr_mod.merge_brackets(images, t, align_images=False)
        if self.frozen and self.response is not None:
            response = self.response
        elif any(self._times_key(b[1]) == self._times_key(t) for b in self.bursts.values()):
            response = self.calibrate(t)
            self.response = response
        else:   # a burst merged on its own
            response = cv2.createCalibrateDebevec(DEBEVEC_SAMPLES).process(images, t)
        out = np.asarray(cv2.createMergeDebevec().process(images, t, response), dtype=np.float32)
        finite = out[np.isfinite(out)]
        out = np.nan_to_num(out, nan=0.0, posinf=float(finite.max()) if finite.size else 0.0, neginf=0.0)
        return tv_light.resize_hdr(out, tv_light.working_width(self.cfg, out.shape[1]))

    def finalize(self) -> dict[str, np.ndarray]:
        """Re-merge every capture with the joint response of all of them, then freeze that response."""
        if not self.bursts:
            return {}
        if not self.frozen:
            last = list(self.bursts.values())[-1]
            self.response = self.calibrate(last[1])
            self.frozen = True
        return {name: self.merge(p, t) for name, (p, t) in self.bursts.items()}

    async def __call__(self, name: str) -> np.ndarray:
        shown_wall = self.wall_clock()   # the TV acknowledged the image just before this request
        if self.ignore_existing:
            self.mark_existing()
        instruct(self.notify, TEXT_TAKE_BRACKETS, "action", name=name, folder=str(self.folder),
                 min=f"{self.timeout_s / 60:.0f}")
        self.waiting_for = name
        try:
            paths, times = await self.wait_burst(name, shown_wall)
        finally:
            self.waiting_for = None
        arrival = self.wall_clock()
        self.consumed.update(p.name for p in paths)
        if self.session_brackets is None:
            self.session_brackets = len(paths)
        taken = await asyncio.to_thread(self._capture_times, paths)
        if taken:
            offset = min(taken) - arrival
            self.camera_offset_s = offset if self.camera_offset_s is None else min(self.camera_offset_s, offset)
        t = sorted(float(x) for x in times)
        instruct(self.notify, TEXT_BURST_USED, "info", name=name, n=len(paths), first=f"{t[0]:.4g}",
                 last=f"{t[-1]:.4g}")
        self.bursts[name] = (list(paths), list(times))
        return await asyncio.to_thread(self.merge, paths, times)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def thresholds(cfg: Config) -> dict[str, float]:
    th = {"direction_deg": 15.0, "intensity_ratio": 0.25, "cct_k": 400.0}
    th.update({k: float(v) for k, v in dict(cfg.lighting.test_thresholds).items()})
    return th


def _y(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, dtype=np.float64) @ tv_light.Y_WEIGHTS


def zone_residuals(measured: np.ndarray, arrays: Mapping[str, Any], tv_image: np.ndarray,
                   cfg: Any = None) -> list[Optional[float]]:
    """Per-zone least-squares scale of the predicted zone contributions on the measured TV light, minus 1."""
    room = np.asarray(arrays["room"], dtype=np.float64)
    grid, lvl = tv_light._grid_level(arrays, cfg)
    c = tv_light.zone_coefficients(tv_image, grid, lvl)
    gain = tv_light.brightness_gain(arrays, tv_image, cfg)
    zones = np.asarray(arrays["zones"], dtype=np.float64)
    _, w = tv_light.directions(room.shape, cfg)
    sw = np.sqrt(w).reshape(-1)
    P = np.stack([_y(gain * c[k] * zones[k]).reshape(-1) * sw for k in range(zones.shape[0])], axis=1)
    M = _y(np.asarray(measured, dtype=np.float64) - room).reshape(-1) * sw
    share = (np.abs(P) * sw[:, None]).sum(axis=0)   # predicted light energy of each zone (Σ Y·dΩ)
    total = float(share.sum())
    if total <= 1e-12:
        return [None] * zones.shape[0]
    A = P.T @ P
    lam = ZONE_RIDGE * float(np.trace(A)) / max(A.shape[0], 1)
    a = np.linalg.solve(A + lam * np.eye(A.shape[0]), P.T @ M + lam * np.ones(A.shape[0]))
    return [float(a[k] - 1.0) if share[k] / total >= MIN_ZONE_SHARE else None for k in range(zones.shape[0])]


def compare(measured: np.ndarray, predicted: np.ndarray, arrays: Mapping[str, Any], cfg: Config,
            tv_image: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Metrics of a measured HDR against its prediction (see the module docstring)."""
    room = np.asarray(arrays["room"], dtype=np.float32)
    H, W = room.shape[:2]
    meas = tv_light.as_hdr(measured)
    if meas.shape[:2] != (H, W):
        meas = tv_light.resize_hdr(meas, W, H)
    pred = tv_light.as_hdr(predicted)
    if pred.shape[:2] != (H, W):
        pred = tv_light.resize_hdr(pred, W, H)
    a_m, a_p = tv_light.analyze(meas, cfg), tv_light.analyze(pred, cfg)
    e_m = float(tv_light.sphere_energy_rgb(meas, cfg) @ tv_light.Y_WEIGHTS)
    e_p = float(tv_light.sphere_energy_rgb(pred, cfg) @ tv_light.Y_WEIGHTS)
    tv_m, tv_p = meas - room, pred - room
    _, w = tv_light.directions(room.shape, cfg)
    s_m, s_p = float((_y(tv_m) * w).sum()), float((_y(tv_p) * w).sum())
    lv_tv_m = tv_light.light_vector(np.clip(tv_m, 0, None), cfg)
    lv_tv_p = tv_light.light_vector(np.clip(tv_p, 0, None), cfg)
    l1 = float((np.abs(_y(meas) - _y(pred)) * w).sum() / max(float((_y(pred) * w).sum()), 1e-12))
    out: dict[str, Any] = {
        "direction_error_deg": tv_light.angle_deg(tv_light.light_vector(meas, cfg), tv_light.light_vector(pred, cfg)),
        "dominant_direction_error_deg": tv_light.angle_deg(a_m.dominant_direction_tv, a_p.dominant_direction_tv),
        "tv_direction_error_deg": tv_light.angle_deg(lv_tv_m, lv_tv_p) if s_p > 1e-12 else None,
        "intensity_ratio": e_m / e_p if e_p > 1e-12 else None,
        "tv_intensity_ratio": s_m / s_p if s_p > 1e-12 else None,
        "cct_measured_k": float(a_m.cct_k),
        "cct_predicted_k": float(a_p.cct_k),
        "cct_difference_k": float(a_m.cct_k - a_p.cct_k),
        "measured_direction": {"azimuth_deg": a_m.azimuth_deg, "elevation_deg": a_m.elevation_deg},
        "predicted_direction": {"azimuth_deg": a_p.azimuth_deg, "elevation_deg": a_p.elevation_deg},
        "residual_l1": l1,
        "irradiance_measured": tv_light.presenter_irradiance(meas, cfg),
        "irradiance_predicted": tv_light.presenter_irradiance(pred, cfg),
        "zone_residuals": zone_residuals(meas, arrays, tv_image, cfg) if tv_image is not None else None,
    }
    return out


def evaluate(metrics: Mapping[str, Any], cfg: Config) -> dict[str, Optional[bool]]:
    """Pass/fail of each threshold of `lighting.test_thresholds`."""
    th = thresholds(cfg)
    checks: dict[str, Optional[bool]] = {}
    d = metrics.get("direction_error_deg")
    checks["direction_deg"] = None if d is None or not math.isfinite(d) else bool(d <= th["direction_deg"])
    r = metrics.get("intensity_ratio")
    checks["intensity_ratio"] = None if r is None else bool(abs(r - 1.0) <= th["intensity_ratio"])
    c = metrics.get("cct_difference_k")
    checks["cct_k"] = None if c is None else bool(abs(c) <= th["cct_k"])
    if "zone_residual" in th:
        res = [abs(v) for v in (metrics.get("zone_residuals") or []) if v is not None]
        checks["zone_residual"] = bool(max(res, default=0.0) <= th["zone_residual"])
    return checks


# ---------------------------------------------------------------------------
# Test images and scenes
# ---------------------------------------------------------------------------

def _encode(lin: np.ndarray) -> np.ndarray:
    from studio.image_io import linear_to_srgb
    return to_uint8(linear_to_srgb(np.clip(lin, 0.0, 1.0).astype(np.float32)))


def builtin_test_images(cfg: Config) -> list[tuple[str, np.ndarray]]:
    """Built-in TV test images (bright, no large dark area): warm left / cool right, cool left / warm right,
    a sky gradient, neutral grey."""
    W, H = (int(v) for v in cfg.hardware.tv.resolution_px)
    x = ((np.arange(W, dtype=np.float32) + 0.5) / W)[:, None]
    y = ((np.arange(H, dtype=np.float32) + 0.5) / H)[:, None]
    warm, cool = np.array([0.80, 0.45, 0.20], np.float32), np.array([0.25, 0.40, 0.80], np.float32)
    sky_top, sky_bottom = np.array([0.30, 0.50, 0.90], np.float32), np.array([0.75, 0.78, 0.80], np.float32)

    def columns(lin: np.ndarray) -> np.ndarray:   # (W, 3) linear -> (H, W, 3) encoded
        return np.ascontiguousarray(np.broadcast_to(_encode(lin)[None], (H, W, 3)))

    def rows(lin: np.ndarray) -> np.ndarray:      # (H, 3) linear -> (H, W, 3) encoded
        return np.ascontiguousarray(np.broadcast_to(_encode(lin)[:, None], (H, W, 3)))

    return [
        ("warm_left", columns((1 - x) * warm + x * cool)),
        ("cool_left", columns((1 - x) * cool + x * warm)),
        ("sky", rows((1 - y) * sky_top + y * sky_bottom)),
        ("grey", np.full((H, W, 3), _encode(np.full((1, 3), 0.22, np.float32))[0], np.uint8)),
    ]


def scene_tv_image(cfg: Config, scene_id: str, width: Optional[int] = None, height: Optional[int] = None
                   ) -> np.ndarray:
    """TV image of a scene (planar reference renderer, assumed pose of `setup_assumptions`), RGB uint8 at the TV
    resolution (rendered at `width` × `height` and resized when given)."""
    from studio.geometry.calculator import pose_from_assumptions
    from studio.render.engines import PlanarEngine
    camera, pose = pose_from_assumptions(cfg.setup_assumptions, cfg)
    rgb, _ = PlanarEngine(cfg).render_sync(scene_id, "tv", camera, pose, width, height)
    img = to_uint8(np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0))
    W, H = (int(v) for v in cfg.hardware.tv.resolution_px)
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
    return img


# ---------------------------------------------------------------------------
# Built-in synthetic room (protocol dry run when the simulator has no probe HDRI)
# ---------------------------------------------------------------------------

class SyntheticLightRoom:
    """Head-position HDRI of a simple room for dry runs of the protocol (`--simulation`).

    NOT a validation of the model (it lives next to it): room = ceiling / floor glow + a ring-light disc on the
    left of the frame; the TV is a planar area light at Z = 0 seen from the head position of `setup_assumptions`,
    emitting the displayed image (decoded to linear). `display` implements `Display`; the instance is the HDR
    provider. `full_white_gain` < 1 simulates brightness limiting on a full-white screen."""

    RING = (-45.0, 15.0, 6.0, (30.0, 29.0, 27.0))   # azimuth, elevation, radius (deg), radiance (simulation truth)
    CEILING = (0.035, 0.030, 0.022)
    FLOOR = (0.012, 0.011, 0.009)
    SAMPLE_DIV = 8                                    # TV image block-averaged by this factor before sampling
    HEAD_BELOW_TOP_M = 0.12                           # probe centre below the top of the head

    def __init__(self, cfg: Config, width: int = 512, full_white_gain: float = 1.0):
        self.cfg = cfg
        self.full_white_gain = float(full_white_gain)
        H = width // 2
        d, _ = tv_light.directions((H, width), None)
        az, el, r, rgb = self.RING
        a_r, e_r = math.radians(az), math.radians(el)
        k = np.array([math.sin(a_r) * math.cos(e_r), math.sin(e_r), math.cos(a_r) * math.cos(e_r)])
        base = np.where(d[..., 1:2] > 0, np.array(self.CEILING), np.array(self.FLOOR)).astype(np.float64)
        base[d @ k > math.cos(math.radians(r))] = rgb
        self.base = base
        a = cfg.setup_assumptions
        tv = cfg.hardware.tv
        tv_centre_height = tv.active_bottom_height_m + tv.active_area_m[1] / 2
        head = np.array([0.0, a.head_top_height_m - self.HEAD_BELOW_TOP_M - tv_centre_height,
                         a.presenter_to_screen_m])
        tw, th = tv.active_area_m
        rw, rh = tv.resolution_px
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -head[2] / d[..., 2]
            X = head[0] + t * d[..., 0]
            Y = head[1] + t * d[..., 1]
        inside = (d[..., 2] < -1e-6) & (np.abs(X) <= tw / 2) & (np.abs(Y) <= th / 2)
        u = X / (tw / rw) + (rw - 1) / 2
        v = (rh - 1) / 2 - Y / (th / rh)
        n = self.SAMPLE_DIV
        self.mapx = np.where(inside, (u + 0.5) / n - 0.5, 0).astype(np.float32)
        self.mapy = np.where(inside, (v + 0.5) / n - 0.5, 0).astype(np.float32)
        self.inside = inside
        self.small = (int(rw) // n, int(rh) // n)
        self.image = np.zeros((int(rh), int(rw), 3), np.uint8)
        self.display = self._Display(self)

    class _Display:
        def __init__(self, room: "SyntheticLightRoom"):
            self.room = room

        async def show(self, image: np.ndarray, pattern_id: int) -> None:
            self.room.image = np.asarray(image)

    def render(self, tv_image: Optional[np.ndarray] = None) -> np.ndarray:
        img = self.image if tv_image is None else np.asarray(tv_image)
        lin = tv_light._decode_tv(img)
        small = cv2.resize(lin, self.small, interpolation=cv2.INTER_AREA)
        s = cv2.remap(small, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gain = self.full_white_gain if img.min() == img.max() and img.max() > 0 else 1.0
        return (self.base + gain * np.where(self.inside[..., None], s, 0.0)).astype(np.float32)

    def __call__(self, name: str) -> np.ndarray:
        return self.render()


SIM_HDR_WIDTH = 512   # equirect width of the simulated head captures (the transport tests use the same size)


def simulator_head_provider(studio: Any, width: int = SIM_HDR_WIDTH) -> Optional[HDRProvider]:
    """HDR provider reading the virtual studio's own head-position HDRI (`VirtualStudio.capture_hdr_at_head`,
    synthesised independently of this module from the room lights and the image the simulated TV displays), or None
    when the simulator cannot synthesise it."""
    method = getattr(studio, "capture_hdr_at_head", None)
    if not callable(method):
        return None
    return lambda _name: np.asarray(method(int(width)), dtype=np.float32)


def simulator_provider(cfg: Config, studio: Any = None, width: int = SIM_HDR_WIDTH
                       ) -> Optional[tuple[Any, HDRProvider]]:
    """(display, provider) from `studio.simulation` (a new virtual studio unless `studio` is given) when it can
    synthesise the head HDRI, else None."""
    try:
        from studio import simulation
    except Exception:
        return None
    studio = simulation.VirtualStudio(cfg) if studio is None else studio
    provider = simulator_head_provider(studio, width)
    if provider is None:
        return None
    return simulation.SimulatedDisplay(studio), provider


# ---------------------------------------------------------------------------
# Protocol and report
# ---------------------------------------------------------------------------

def tests_folder(cfg: Config, stamp: Optional[str] = None) -> Path:
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = project_path(cfg, cfg.session.lighting_folder) / "tests" / stamp
    i = 1
    base = folder
    while folder.exists():
        folder = base.parent / f"{base.name}-{i}"
        i += 1
    return folder


async def run_lighting_test(cfg: Config, display: Any, hdr_provider: HDRProvider,
                            items: Sequence[tuple[str, np.ndarray]], arrays: Mapping[str, Any], *,
                            transport: Optional[TVLightTransport] = None, notify: Optional[Notify] = None,
                            folder: Optional[str | Path] = None, mode: str = "real") -> dict[str, Any]:
    """Show each (name, TV image), collect one HDR per image, compare with the prediction, write the report.

    Returns the report dict (also written as report.json / report.md in `folder`, default
    `<session.lighting_folder>/tests/<stamp>/`); `report["paths"]` gives the written files."""
    from studio.lighting.hdr import write_hdr
    out = Path(folder) if folder is not None else tests_folder(cfg)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    _emit(notify, {"type": "step", "key": "lighting", "status": "running"})
    for i, (name, image) in enumerate(items):
        await display.show(np.asarray(image), TEST_DISPLAY_ID_BASE + i)
        measured = await call_provider(hdr_provider, name)
        room = np.asarray(arrays["room"])
        if measured.shape[:2] != room.shape[:2]:
            measured = tv_light.resize_hdr(measured, room.shape[1], room.shape[0])
        predicted = await asyncio.to_thread(tv_light.predict_hdr, arrays, image, cfg)
        metrics = await asyncio.to_thread(compare, measured, predicted, arrays, cfg, image)
        checks = evaluate(metrics, cfg)
        ok = all(v is not False for v in checks.values()) and any(v is not None for v in checks.values())
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        files = {"measured": write_hdr(out / f"measured_{safe}.hdr", measured).name,
                 "predicted": write_hdr(out / f"predicted_{safe}.hdr", predicted).name}
        results.append({"name": name, "metrics": metrics, "checks": checks, "ok": ok, "files": files})
        ratio = metrics.get("intensity_ratio")
        instruct(notify, TEXT_TEST_RESULT, "info", name=name, deg=f"{metrics['direction_error_deg']:.1f}",
                 ratio="-" if ratio is None else f"{ratio:.2f}", dk=f"{abs(metrics['cct_difference_k']):.0f}",
                 verdict=nested(TEXT_PASS if ok else TEXT_FAIL))
    passed = sum(1 for r in results if r["ok"])
    report: dict[str, Any] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "thresholds": thresholds(cfg),
        "transport": transport.model_dump() if transport is not None else None,
        "additivity": arrays.get("additivity"),
        "equirect_size": [int(np.asarray(arrays["room"]).shape[1]), int(np.asarray(arrays["room"]).shape[0])],
        "items": results,
        "passed": passed,
        "total": len(results),
        "ok": bool(results) and passed == len(results),
    }
    paths = write_report(report, out)
    report["paths"] = {k: str(v) for k, v in paths.items()}
    instruct(notify, TEXT_TEST_DONE, "info", passed=passed, total=len(results), path=str(paths["md"]))
    _emit(notify, {"type": "step", "key": "lighting", "status": "ok" if report["ok"] else "failed"})
    _emit(notify, {"type": "measurements", "measurements": {"lighting_test": {
        "passed": passed, "total": len(results), "report": str(paths["md"])}}})
    return report


def _fmt(v: Any, spec: str = ".2f") -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and not math.isfinite(v):
        return "nan"
    return format(v, spec)


def report_markdown(report: Mapping[str, Any]) -> str:
    """English Markdown summary of a lighting-test report."""
    th = report.get("thresholds") or {}
    lines = [
        "# Lighting test",
        "",
        f"- Date: {report.get('date')}",
        f"- Mode: {report.get('mode')}",
        f"- Result: {report.get('passed')} of {report.get('total')} within the thresholds",
        f"- Thresholds: direction <= {_fmt(th.get('direction_deg'), '.1f')} deg, "
        f"|intensity ratio - 1| <= {_fmt(th.get('intensity_ratio'))}, "
        f"CCT difference <= {_fmt(th.get('cct_k'), '.0f')} K",
    ]
    add = report.get("additivity") or {}
    if add.get("available"):
        lines.append(f"- TV additivity (full white / sum of zones, luminance): {_fmt(add.get('ratio_y'), '.3f')} "
                     f"(RGB {', '.join(_fmt(x, '.3f') for x in add.get('ratio_rgb', []))})"
                     + (" - brightness limiting detected" if add.get("brightness_limiting") else ""))
    else:
        lines.append("- TV additivity: not measured (no full-white capture)")
    eq = report.get("equirect_size")
    if eq:
        lines.append(f"- Equirect size: {eq[0]} x {eq[1]}")
    lines += [
        "",
        "| Backdrop | Direction err (deg) | Dominant dir err (deg) | TV dir err (deg) | Intensity ratio | "
        "TV intensity ratio | CCT meas / pred (K) | CCT diff (K) | Max zone residual | L1 residual | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in report.get("items", []):
        m = item["metrics"]
        zr = [abs(v) for v in (m.get("zone_residuals") or []) if v is not None]
        lines.append(
            f"| {item['name']} | {_fmt(m.get('direction_error_deg'), '.1f')} | "
            f"{_fmt(m.get('dominant_direction_error_deg'), '.1f')} | {_fmt(m.get('tv_direction_error_deg'), '.1f')} | "
            f"{_fmt(m.get('intensity_ratio'), '.3f')} | {_fmt(m.get('tv_intensity_ratio'), '.3f')} | "
            f"{_fmt(m.get('cct_measured_k'), '.0f')} / {_fmt(m.get('cct_predicted_k'), '.0f')} | "
            f"{_fmt(m.get('cct_difference_k'), '+.0f')} | {_fmt(max(zr) if zr else None, '.3f')} | "
            f"{_fmt(m.get('residual_l1'), '.3f')} | {'pass' if item['ok'] else 'FAIL'} |")
    lines += ["", "## Irradiance on the presenter (measured / predicted, relative units)", "",
              "Front = towards the camera, back = towards the TV, left / right as seen from the camera.", "",
              "| Backdrop | Front | Back | Top | Left | Right |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in report.get("items", []):
        im, ip = item["metrics"]["irradiance_measured"], item["metrics"]["irradiance_predicted"]
        lines.append(f"| {item['name']} | " + " | ".join(
            f"{_fmt(im[k], '.3g')} / {_fmt(ip[k], '.3g')}" for k in ("front", "back", "top", "left", "right")) + " |")
    lines += ["", "## Per-zone residuals", "",
              "Least-squares scale of each zone's predicted light on the measured TV light, minus 1 "
              "(zones row-major from the top-left; '-' = zone carries < 1 % of the TV light).", ""]
    for item in report.get("items", []):
        zr = item["metrics"].get("zone_residuals") or []
        lines.append(f"- {item['name']}: " + ", ".join(_fmt(v, '+.3f') for v in zr))
    return "\n".join(lines) + "\n"


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def write_report(report: Mapping[str, Any], folder: str | Path) -> dict[str, Path]:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    js = out / "report.json"
    md = out / "report.md"
    js.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    md.write_text(report_markdown(report), encoding="utf-8")
    return {"json": js, "md": md}


__all__ = ["FolderHDRProvider", "LightingError", "SyntheticLightRoom", "call_provider", "compare", "evaluate",
           "thresholds", "zone_residuals", "builtin_test_images", "scene_tv_image", "simulator_provider",
           "run_lighting_test", "report_markdown", "write_report", "tests_folder"]
