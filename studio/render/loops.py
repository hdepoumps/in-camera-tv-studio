"""Animated backdrops: post-processing of a rendered window sequence, TV loop video, checks (ARCHITECTURE.md §11-12).

`post_window_sequence(result, artifacts, cfg)` turns a `SequenceResult` (one extended-window render per frame:
16-bit sRGB colour + Position pass) into a `PreparedBackdrop` stored in
`animation.backdrops_folder/<scene>/<calibration-stamp>/`:

- ONE blurred window per frame for both sides of the seam (`window_blur_chain`): the added blur σ_render(Z) on the
  whole window (one depth-layer partition), quantised to 8 bits;
- `tv_loop.mp4`: the TV images (crop of that window to the active area), encoded by `encode_tv_loop` (H.264,
  colour-transparent, see below), played by the TV page (`tv.play_loop`);
- `plates.npy`: uint8 memmap (N, rows, width, 3) of the extension plates (the same window through the video's chroma
  path `chroma_round_trip`, the panel blur as a uniform Gaussian in TV pixels BEFORE the warp to the camera with the
  calibrated pose, then distortion, gain, seam correction, LUT: `build_extension_plate` without blur), rows
  `[row_offset, row_offset + rows)` = the rows where the extension mask is > 0, extended down to the bottom of the
  seam-check band (`compositing.seam_check_band_px`) so that the closed-loop seam check can compare the filmed TV
  with the plate just below the seam; `mask_rows.npy`: the mask on those rows;
- `thumbs.npy` (+ `thumb_mask.npy`): low-resolution expected camera appearance of every frame (the plate over the
  whole image, which below the seam is the expected look of the filmed TV) for the sync refinement
  (`studio.orchestrator.sync`); `tv_frame0.png`: TV image of frame 0 (luminance check, body analysis);
- `plates_meta.json`: row offset, fps, frames, pose used, render (SequenceResult), relight key, cache keys, LUT/gain
  hash, video settings, timings, seam-motion and loop-closure reports.

Frames are post-processed in parallel processes (`ProcessPoolExecutor`, `workers` default `os.cpu_count() - 2`,
limited by the available memory: about 3.3 GB per process for a 4K window, `default_workers`); the
TV frames reach ffmpeg in order. Cache: the TV loop depends on (scene, render, relight key, blur model, guard band,
video settings) and on the calibrated camera centre within `animation.reuse_max_parallax_px` (`pose_reusable`); the
plates also on (LUT, gain, mask, seam correction) and on the exact pose. `LOOP_VERSION` changes with the
post-processing algorithm (older prepared backdrops are not reused). What is still valid (in this folder or in the
folder of another calibration of the same scene) is reused (hard link, else copy).

Video colour path (the LUT is measured with PNG patterns, so the video must be transparent): the RGB → Y'CbCr
conversion is done here in numpy with exact rounding (BT.709 matrix, FULL range, 4:2:0 by 2 × 2 averaging of the
chroma, centre siting) and fed to ffmpeg as yuv420p; the stream is tagged BT.709 primaries / matrix, sRGB transfer
(IEC 61966-2-1, so that a colour-managed browser applies no tone change), full range, centre chroma location.
swscale's own RGB → full-range conversion is less accurate (measured: mean ΔE2000 0.31 / max 1.44 against
0.15 / 0.82 here on the 9³ patch grid). `full_range=False` switches to limited range (same tags otherwise).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import cv2
import numpy as np

from studio.config import project_path
from studio.contracts import (Calibration, CameraModel, Config, Plate, PoseResult, Seam, SequenceResult, TVPose,
                              WindowGeometry)
from studio.image_io import linear_to_srgb, read_image, srgb_to_linear, to_float, to_uint8, write_image

log = logging.getLogger(__name__)

LOOP_VERSION = 2   # 2: window-space blur and chroma path (window_blur_chain); older prepared backdrops are redone
TV_LOOP_NAME = "tv_loop.mp4"
PLATES_NAME = "plates.npy"
META_NAME = "plates_meta.json"
MASK_ROWS_NAME = "mask_rows.npy"
THUMBS_NAME = "thumbs.npy"
THUMB_MASK_NAME = "thumb_mask.npy"
TV_FIRST_NAME = "tv_frame0.png"

THUMB_DIV = 8                  # thumbnails: camera size / 8 (studio.orchestrator.sync.THUMB_DIV)
THUMB_INSET_TV_PX = 24         # thumbnail pixels closer than this to the TV edge are not used for matching
IN_FLIGHT_PER_WORKER = 2       # bounded queue of frames being post-processed (a 4K TV frame is ~12 MB as yuv420p)
FLOW_PERCENTILE = 99.0         # seam motion statistic over the band pixels (robust to isolated flow noise)
CLOSURE_STEP_FACTOR = 1.5      # the wrap (last -> first frame) may change up to 1.5 x the median frame step...
CLOSURE_MIN_FRACTION = 0.25    # ... or up to this fraction of animation.seam_max_luma_change_per_frame
BLUR_REUSE_RTOL = 0.005        # blur parameters within 0.5 %: the TV loop is still valid
MEMORY_PER_WINDOW_PIXEL = 260  # peak memory of one post-processing process per window pixel (measured)
MEMORY_SHARE = 0.75            # share of the available memory the post-processing processes may take

# Video settings (ARCHITECTURE.md §12): explicit colour description, written in plates_meta.json.
VIDEO_TAGS = {"primaries": "bt709", "matrix": "bt709", "transfer": "iec61966-2-1", "chroma_location": "center"}
CODECS = {"h264": "libx264", "hevc": "libx265"}
ENCODER_PRESET = "medium"

ProgressFn = Callable[[str, int, int], None]
TEXT_POST_CANCELLED = "Backdrop preparation cancelled."


class PostCancelled(RuntimeError):
    """`post_window_sequence` stopped by its `cancel` event. `text`: English presenter message."""

    def __init__(self) -> None:
        self.text = TEXT_POST_CANCELLED
        self.params: dict[str, Any] = {}
        super().__init__(TEXT_POST_CANCELLED)


# ---------------------------------------------------------------------------
# Video: RGB -> Y'CbCr and the ffmpeg encoder
# ---------------------------------------------------------------------------

_KR, _KB = 0.2126, 0.0722            # BT.709
_KG = 1.0 - _KR - _KB


def rgb_to_yuv420(image: np.ndarray, full_range: bool = True) -> bytes:
    """RGB uint8 (H, W, 3), H and W even → planar yuv420p bytes (Y, then Cb, then Cr), BT.709 matrix, exact
    rounding; chroma = mean of each 2 × 2 block (centre siting)."""
    img = np.asarray(image)
    h, w = img.shape[:2]
    if h % 2 or w % 2:
        raise ValueError(f"yuv420p needs even dimensions, got {w}x{h}")
    x = to_float(img)
    Y = _KR * x[..., 0] + _KG * x[..., 1] + _KB * x[..., 2]
    Pb = (x[..., 2] - Y) / (2.0 * (1.0 - _KB))
    Pr = (x[..., 0] - Y) / (2.0 * (1.0 - _KR))
    Pb = Pb.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    Pr = Pr.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    ys, cs, y0 = (255.0, 255.0, 0.0) if full_range else (219.0, 224.0, 16.0)
    y8 = np.clip(np.rint(y0 + ys * Y), 0, 255).astype(np.uint8)
    u8 = np.clip(np.rint(128.0 + cs * Pb), 0, 255).astype(np.uint8)
    v8 = np.clip(np.rint(128.0 + cs * Pr), 0, 255).astype(np.uint8)
    return y8.tobytes() + u8.tobytes() + v8.tobytes()


def _upsample_chroma(c: np.ndarray, h: int, w: int) -> np.ndarray:
    """(h/2, w/2) chroma plane -> (h, w), bilinear, centre siting (the sample of block k sits at 2k + 0.5), edges
    replicated: what a browser / GPU video path does with 4:2:0 tagged "center"."""
    def axis(a: np.ndarray, n: int, ax: int) -> np.ndarray:
        prev = np.concatenate([np.take(a, [0], axis=ax), np.take(a, np.arange(a.shape[ax] - 1), axis=ax)], axis=ax)
        nxt = np.concatenate([np.take(a, np.arange(1, a.shape[ax]), axis=ax), np.take(a, [-1], axis=ax)], axis=ax)
        even = 0.75 * a + 0.25 * prev      # full-res pixel 2k sits at chroma coordinate k - 1/4
        odd = 0.75 * a + 0.25 * nxt        # 2k + 1 at k + 1/4
        out = np.stack([even, odd], axis=ax + 1)
        shape = list(a.shape)
        shape[ax] = n
        return out.reshape(shape)
    return axis(axis(np.asarray(c, np.float32), h, 0), w, 1)


def chroma_round_trip(image: np.ndarray, full_range: bool = True, phase: tuple[int, int] = (0, 0)) -> np.ndarray:
    """RGB uint8 (H, W, 3) through the TV video's chroma path: `rgb_to_yuv420` (BT.709, 2 x 2 means, exact
    rounding), then bilinear centre-sited chroma upsampling and the inverse matrix, rounded to 8 bits. `phase` =
    (column, row) of the image pixel that starts a 2 x 2 chroma block of the video (TV pixel (0, 0) of the loop);
    any size works (edges replicated). Used on the extension so that both sides of the seam lose the same chroma
    detail (ARCHITECTURE.md §12)."""
    img = np.asarray(image)
    h, w = img.shape[:2]
    px, py = int(phase[0]) % 2, int(phase[1]) % 2
    pad = ((py, (py + h) % 2), (px, (px + w) % 2), (0, 0))
    a = np.pad(img, pad, mode="edge") if any(p for pp in pad for p in pp) else img
    H, W = a.shape[:2]
    yuv = np.frombuffer(rgb_to_yuv420(a, full_range), np.uint8)
    n = H * W
    y8 = yuv[:n].reshape(H, W).astype(np.float32)
    u8 = yuv[n:n + n // 4].reshape(H // 2, W // 2).astype(np.float32)
    v8 = yuv[n + n // 4:].reshape(H // 2, W // 2).astype(np.float32)
    ys, cs, y0 = (255.0, 255.0, 0.0) if full_range else (219.0, 224.0, 16.0)
    Y = (y8 - y0) / ys
    Pb = (_upsample_chroma(u8, H, W) - 128.0) / cs
    Pr = (_upsample_chroma(v8, H, W) - 128.0) / cs
    R = Y + 2.0 * (1.0 - _KR) * Pr
    B = Y + 2.0 * (1.0 - _KB) * Pb
    G = (Y - _KR * R - _KB * B) / _KG
    out = np.empty((H, W, 3), np.uint8)
    for k, ch in enumerate((R, G, B)):
        out[..., k] = np.clip(np.rint(ch * np.float32(255.0)), 0, 255)
    return out[py:py + h, px:px + w]


@dataclass
class YUVFrame:
    """A frame already converted by `rgb_to_yuv420` (what the post workers send back)."""
    width: int
    height: int
    data: bytes


def _color_args(full_range: bool) -> list[str]:
    return ["-color_range", "pc" if full_range else "tv", "-colorspace", VIDEO_TAGS["matrix"],
            "-color_primaries", VIDEO_TAGS["primaries"], "-color_trc", VIDEO_TAGS["transfer"]]


def video_settings(cfg: Config, *, full_range: bool = True, codec: str = "h264") -> dict[str, Any]:
    """Encoding description stored with the loop (and part of its cache key)."""
    return {"codec": codec, "encoder": CODECS[codec], "preset": ENCODER_PRESET, "crf": int(cfg.animation.tv_loop_crf),
            "pix_fmt": "yuv420p", "range": "full" if full_range else "limited", **VIDEO_TAGS,
            "conversion": "numpy-bt709-exact"}


def encode_tv_loop(frames_iter: Iterable[np.ndarray | YUVFrame], path: str | Path, fps: float, cfg: Config, *,
                   full_range: bool = True, codec: str = "h264", frames: Optional[int] = None,
                   ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Encode the TV frames (RGB uint8 (H, W, 3) or `YUVFrame`) into a looping MP4 (+faststart, one closed GOP per
    loop when `frames` is given, no audio). Written to a temporary file then renamed. Returns the settings used
    plus `frames` and `seconds`. Only the ffmpeg process started here is ever stopped (on an error)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial" + path.suffix)
    settings = video_settings(cfg, full_range=full_range, codec=codec)
    it = iter(frames_iter)
    first = next(it, None)
    if first is None:
        raise ValueError("encode_tv_loop: no frame")

    def as_yuv(f: np.ndarray | YUVFrame) -> YUVFrame:
        if isinstance(f, YUVFrame):
            return f
        a = np.asarray(f)
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
            raise ValueError("encode_tv_loop: frames must be RGB uint8 (H, W, 3)")
        return YUVFrame(a.shape[1], a.shape[0], rgb_to_yuv420(a, full_range))

    f0 = as_yuv(first)
    W, H = f0.width, f0.height
    gop = max(1, int(frames)) if frames else 250
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
           "-s", f"{W}x{H}", "-r", f"{float(fps):g}", *_color_args(full_range), "-i", "-", "-an",
           "-c:v", settings["encoder"], "-preset", ENCODER_PRESET, "-crf", str(settings["crf"]), "-pix_fmt", "yuv420p",
           *_color_args(full_range), "-chroma_sample_location", VIDEO_TAGS["chroma_location"], "-g", str(gop)]
    if codec == "h264":
        cmd += ["-bf", "0"]   # no reordering: the browser loops back to frame 0 without waiting for later frames
    elif codec == "hevc":
        cmd += ["-tag:v", "hvc1", "-x265-params",
                f"log-level=error:range={'full' if full_range else 'limited'}:colorprim=bt709:"
                f"transfer=iec61966-2-1:colormatrix=bt709:chromaloc=1:keyint={gop}:bframes=0"]
    else:
        raise ValueError(f"Unknown codec: {codec}")
    cmd += ["-movflags", "+faststart", "-f", "mp4", str(tmp)]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    try:
        proc.stdin.write(f0.data)
        n += 1
        for f in it:
            y = as_yuv(f)
            if (y.width, y.height) != (W, H):
                raise ValueError(f"encode_tv_loop: frame {n} is {y.width}x{y.height}, expected {W}x{H}")
            proc.stdin.write(y.data)
            n += 1
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed ({code}): {err.strip()[:500]}")
    except BaseException:
        if proc.poll() is None:
            proc.kill()      # the process started above, by its handle
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    return {**settings, "frames": n, "fps": float(fps), "width": W, "height": H,
            "seconds": round(time.monotonic() - t0, 3)}


def probe_video(path: str | Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Stream description read back by ffprobe (codec, pix_fmt, colour tags, frame count)."""
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=codec_name,pix_fmt,width,height,color_range,color_space,color_transfer,"
                          "color_primaries,chroma_location,nb_read_frames,r_frame_rate", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    streams = json.loads(out.stdout).get("streams") or [{}]
    return streams[0]


DECODE_FILTER = "scale=flags=bilinear+accurate_rnd+full_chroma_int+bitexact"


def decode_video(path: str | Path, ffmpeg: str = "ffmpeg") -> Iterator[np.ndarray]:
    """Decode a video to RGB uint8 frames with ffmpeg, honouring the stream's colour tags (matrix, range, centre
    chroma location) as a player does; accurate rounding. Chroma is upsampled BILINEARLY, the model of the
    browser's GPU video path that `chroma_round_trip` reproduces on the extension (measured: within 1 code value
    of it)."""
    info = probe_video(path)
    W, H = int(info["width"]), int(info["height"])
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-vf",
           DECODE_FILTER, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = W * H * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


# ---------------------------------------------------------------------------
# Calibration inputs, keys, cache
# ---------------------------------------------------------------------------

@dataclass
class CalibrationArtifacts:
    """What the post-processing takes from a calibration."""
    stamp: str
    camera: CameraModel
    pose: PoseResult
    seam: Optional[Seam] = None
    lut: Optional[np.ndarray] = None
    gain: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None            # extension mask (H, W) 0..1, raw camera geometry
    seam_correction: Optional[np.ndarray] = None
    optics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_calibration(cls, calibration: Calibration, arrays: dict[str, np.ndarray],
                         stamp: str) -> "CalibrationArtifacts":
        if calibration.pose is None:
            raise ValueError("The calibration has no pose")
        return cls(stamp=stamp, camera=calibration.camera, pose=calibration.pose, seam=calibration.seam,
                   lut=arrays.get("lut"), gain=arrays.get("gain"), mask=arrays.get("mask"),
                   seam_correction=arrays.get("seam_correction"), optics=dict(calibration.optics or {}))

    def arrays_hash(self) -> str:
        h = hashlib.sha1()
        for name in ("lut", "gain", "mask", "seam_correction"):
            a = getattr(self, name)
            h.update(name.encode())
            if a is not None:
                a = np.ascontiguousarray(a)
                h.update(str((a.dtype.str, a.shape)).encode())
                h.update(a.tobytes())
        return h.hexdigest()[:16]


def _sha(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _pose_json(pose: TVPose) -> dict[str, list[float]]:
    return {"rvec": [float(x) for x in pose.rvec], "tvec": [float(x) for x in pose.tvec]}


def pose_difference(a: TVPose, b: TVPose) -> tuple[float, float]:
    """(camera centre distance in mm, rotation angle in degrees) between two poses."""
    shift = float(np.linalg.norm(a.camera_center_tv() - b.camera_center_tv()) * 1000.0)
    c = (np.trace(a.R() @ b.R().T) - 1.0) / 2.0
    return shift, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


PARALLAX_DEPTHS_M = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0)
PARALLAX_EDGE_SAMPLES = 9      # samples per edge of the window rectangle (corners included)


def _window_panel_points(cfg: Config, window: Optional[WindowGeometry]) -> np.ndarray:
    """(N, 2) TV-plane points (metres) on the border of the window (default: the active area)."""
    from studio.geometry.frames import tv_px_to_m
    Wtv, Htv = cfg.hardware.tv.resolution_px
    if window is None:
        u0, v0, u1, v1 = -0.5, -0.5, Wtv - 0.5, Htv - 0.5
    else:
        u0, v0 = window.u0 - 0.5, window.v0 - 0.5
        u1, v1 = window.u0 + window.width - 0.5, window.v0 + window.height - 0.5
    t = np.linspace(0.0, 1.0, PARALLAX_EDGE_SAMPLES)
    u = np.concatenate([u0 + t * (u1 - u0), u0 + t * (u1 - u0), np.full_like(t, u0), np.full_like(t, u1)])
    v = np.concatenate([np.full_like(t, v0), np.full_like(t, v1), v0 + t * (v1 - v0), v0 + t * (v1 - v0)])
    x, y = tv_px_to_m(u, v, cfg)
    return np.column_stack([np.asarray(x, np.float64), np.asarray(y, np.float64)])


def render_parallax_px(rendered: TVPose, wanted: TVPose, cfg: Config, *, blur_model: Any = None,
                       window: Optional[WindowGeometry] = None) -> float:
    """Worst visible error (TV pixels) of reusing a window render made from the eye of `rendered` for the eye of
    `wanted`. A window render depends on the eye C only (a camera rotation does not change it; the window
    containment is checked apart). A scene point at depth d behind the panel, seen through the window border point
    P from the old eye, is seen from the new eye through P'; |P' − P| in TV pixels is divided by the blur the camera
    gives that depth (σ(Z) in TV pixels, at least 1 px: a shift much smaller than the blur is invisible). Depths
    `PARALLAX_DEPTHS_M` and the infinite depth; without `blur_model` the raw displacement is returned."""
    C0 = np.asarray(rendered.camera_center_tv(), np.float64)
    C1 = np.asarray(wanted.camera_center_tv(), np.float64)
    if C0[2] <= 0 or C1[2] <= 0:
        return float("inf")
    pitch_x, pitch_y = cfg.hardware.tv.pixel_pitch_m
    P = _window_panel_points(cfg, window)
    worst = 0.0
    for d in (*PARALLAX_DEPTHS_M, float(cfg.render.infinite_depth_m)):
        X = C0[:2] + (P - C0[:2]) * ((C0[2] + d) / C0[2])            # scene point on the ray C0 -> P, at Z = -d
        P1 = C1[:2] + (X - C1[:2]) * (C1[2] / (C1[2] + d))           # seen from C1 through the panel at P1
        disp = np.hypot((P1[:, 0] - P[:, 0]) / pitch_x, (P1[:, 1] - P[:, 1]) / pitch_y)
        sigma = 1.0
        if blur_model is not None:
            z = float(C1[2] + d)   # camera depth of the point (camera facing the panel)
            sigma = max(1.0, float(blur_model.camera_sigma_px(z)) * float(blur_model.tv_px_per_camera_px()))
        worst = max(worst, float(disp.max()) / sigma)
    return worst


def pose_reusable(a: TVPose, b: TVPose, cfg: Config, *, blur_model: Any = None,
                  window: Optional[WindowGeometry] = None) -> bool:
    """A render (or a TV loop) made with pose `a` is valid for pose `b`: `render_parallax_px` within
    `animation.reuse_max_parallax_px` (the rotation does not matter). Default blur: the configured one at `b`."""
    if blur_model is None:
        from studio.geometry.optics import blur_model as make_model
        blur_model = make_model(cfg, None, b)
    return render_parallax_px(a, b, cfg, blur_model=blur_model, window=window) <= cfg.animation.reuse_max_parallax_px


def relight_difference(a: Any, b: Any) -> dict[str, float]:
    """Differences between two `RelightParams`: key direction angle (degrees), |ΔCCT| (K), relative key and
    ambient intensity changes."""
    da = np.asarray(a.key_direction_tv, np.float64)
    db = np.asarray(b.key_direction_tv, np.float64)
    na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
    angle = 0.0
    if na > 1e-12 and nb > 1e-12:
        angle = float(np.degrees(np.arccos(np.clip(float(da @ db) / (na * nb), -1.0, 1.0))))

    def rel(x: float, y: float) -> float:
        return abs(float(x) - float(y)) / max(abs(float(y)), 1e-6)
    amb = max([rel(float(a.ambient_intensity) * float(x), float(b.ambient_intensity) * float(y))
               for x, y in zip(a.ambient_rgb_lin, b.ambient_rgb_lin)] or [0.0])
    return {"angle_deg": angle, "cct_k": abs(float(a.key_color_temperature_k) - float(b.key_color_temperature_k)),
            "intensity_rel": rel(a.key_intensity, b.key_intensity), "ambient_rel": amb}


def relight_reusable(a: Any, b: Any, cfg: Config) -> bool:
    """Two relightings give the same backdrop within the `animation.relight_reuse_*` tolerances (both None: True)."""
    if a is None or b is None:
        return a is None and b is None
    an = cfg.animation
    d = relight_difference(a, b)
    return (d["angle_deg"] <= an.relight_reuse_angle_deg and d["cct_k"] <= an.relight_reuse_cct_k
            and d["intensity_rel"] <= an.relight_reuse_intensity_rel
            and d["ambient_rel"] <= an.relight_reuse_intensity_rel)


def backdrops_root(cfg: Config) -> Path:
    return project_path(cfg, cfg.animation.backdrops_folder)


def _resolve(result: SequenceResult, p: str, cfg: Config) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    for base in (Path(result.folder), project_path(cfg, result.folder), project_path(cfg, ".")):
        if (base / q).exists():
            return base / q
    return Path(result.folder) / q


def _render_identity(result: SequenceResult, cfg: Config) -> dict[str, Any]:
    paths = [_resolve(result, p, cfg) for p in result.color_paths]
    stamps = []
    for p in (paths[0], paths[-1]) if paths else ():
        try:
            st = p.stat()
            stamps.append([p.name, st.st_size, int(st.st_mtime)])
        except OSError:
            stamps.append([p.name, None, None])
    return {"scene": result.scene_id, "folder": str(result.folder), "frames": int(result.frames),
            "fps": float(result.fps), "window": result.window.model_dump(), "pose": _pose_json(result.pose),
            "relight": None if result.relight is None else result.relight.cache_key(), "preset": result.preset,
            "files": stamps}


def _blur_params(model: Any) -> dict[str, Any]:
    out = {}
    for k in ("focus_m", "tv_distance_m", "sigma_per_coc", "pixel_sigma_px", "panel_sigma_px"):
        v = getattr(model, k, None)
        if callable(v):
            v = v()
        out[k] = None if v is None else round(float(v), 5)
    return out


def blur_reusable(a: Optional[dict[str, Any]], b: dict[str, Any]) -> bool:
    """Two blur models give the same TV images (relative difference ≤ BLUR_REUSE_RTOL on every parameter)."""
    if not a:
        return False
    for k, vb in b.items():
        va = a.get(k)
        if va is None or vb is None:
            if va is not vb:
                return False
            continue
        if abs(float(va) - float(vb)) > BLUR_REUSE_RTOL * max(abs(float(vb)), 1e-6):
            return False
    return True


def tv_cache_key(result: SequenceResult, model: Any, margin_px: int, cfg: Config, video: dict[str, Any]) -> str:
    """Key of the TV loop, without the pose and the blur model (compared with tolerances: `pose_reusable`,
    `blur_reusable`)."""
    return _sha({"v": LOOP_VERSION, "render": _render_identity(result, cfg), "margin": int(margin_px),
                 "tv": list(cfg.hardware.tv.resolution_px),
                 "render_cfg": cfg.render.model_dump(mode="json", exclude={"blender"}), "video": video})


def plates_cache_key(tv_key: str, art: CalibrationArtifacts, rows: tuple[int, int], cfg: Config,
                     model: Any = None) -> str:
    """Key of the plates: everything they depend on, exactly (pose, camera, arrays, blur model, rows)."""
    return _sha({"v": LOOP_VERSION, "tv": tv_key, "arrays": art.arrays_hash(), "pose": _pose_json(art.pose.pose),
                 "blur": None if model is None else _blur_params(model),
                 "camera": art.camera.model_dump(mode="json"), "rows": list(rows),
                 "compositing": cfg.compositing.model_dump(mode="json")})


def _read_meta(folder: Path) -> Optional[dict[str, Any]]:
    p = folder / META_NAME
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def _candidates(scene_root: Path, prefer: Optional[Path] = None) -> list[tuple[Path, dict[str, Any]]]:
    """(folder, meta) of the prepared backdrops of a scene, `prefer` first, then the most recent."""
    out: list[tuple[Path, dict[str, Any]]] = []
    if not scene_root.exists():
        return out
    folders = sorted((p for p in scene_root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    first = [prefer] if prefer is not None else []
    for f in first + [p for p in folders if p != prefer]:
        meta = _read_meta(f)
        if meta is not None and meta.get("version") == LOOP_VERSION:
            out.append((f, meta))
    return out


def _scene_mtime(scene_id: str, cfg: Config) -> float:
    """Latest modification time of the scene's sources (scene.json, the .blend, the build script)."""
    folder = project_path(cfg, cfg.scenes.folder) / scene_id
    paths = [folder / "scene.json"]
    try:
        section = json.loads(paths[0].read_text(encoding="utf-8")).get("blender") or {}
        paths += [folder / str(section[k]) for k in ("blend", "build") if section.get(k)]
    except (OSError, json.JSONDecodeError):
        pass
    times = []
    for p in paths:
        try:
            times.append(p.stat().st_mtime)
        except OSError:
            continue
    return max(times) if times else 0.0


def _window_contains(outer: WindowGeometry, inner: WindowGeometry) -> bool:
    return (outer.u0 <= inner.u0 and outer.v0 <= inner.v0 and outer.u0 + outer.width >= inner.u0 + inner.width
            and outer.v0 + outer.height >= inner.v0 + inner.height)


_UNSET: Any = object()


def find_reusable_render(scene_id: str, pose: TVPose, cfg: Config, *, frames: Optional[int] = None,
                         preset: Optional[str] = None, relight_key: Optional[str] = None,
                         relight: Any = _UNSET, camera: Optional[CameraModel] = None, margin_px: int = 0,
                         blur_model: Any = None, diagnostics: Optional[dict[str, Any]] = None
                         ) -> Optional[SequenceResult]:
    """A stored window render of the scene valid for `pose` (`render_parallax_px` of the eye shift within
    `animation.reuse_max_parallax_px`, with the blur of `blur_model`), same frames and preset, a relighting within
    the `animation.relight_reuse_*` tolerances of `relight` (`RelightParams` or None; `relight_key`: exact key, the
    older form), every file still on disk, newer than the scene's sources and, with `camera`, whose window contains
    the window this camera needs with a `margin_px` guard band; else None. `diagnostics` (dict) receives the
    smallest parallax among the otherwise matching renders (`parallax_px`, `shift_mm`, `angle_deg`)."""
    needed = None
    if camera is not None:
        from studio.render.window import window_geometry
        try:
            needed = window_geometry(camera, pose, cfg, int(margin_px))
        except ValueError:
            needed = None
    scene_time = _scene_mtime(scene_id, cfg)
    root = backdrops_root(cfg) / scene_id
    entries = [meta.get("render") for _f, meta in _candidates(root)]
    renders = root / "renders"     # where studio.render.blender writes its sequences (sequence.json)
    if renders.exists():
        for f in sorted(renders.glob("*/sequence.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                entries.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
    for r in entries:
        if not r:
            continue
        try:
            res = SequenceResult.model_validate(r)
        except Exception:
            continue
        if frames is not None and res.frames != int(frames):
            continue
        if preset is not None and res.preset != preset:
            continue
        if relight is not _UNSET:
            if not relight_reusable(res.relight, relight, cfg):
                continue
        else:
            key = None if res.relight is None else res.relight.cache_key()
            if key != relight_key:
                continue
        if needed is not None and not _window_contains(res.window, needed):
            continue
        if blur_model is None:
            from studio.geometry.optics import blur_model as make_model
            blur_model = make_model(cfg, camera, pose)
        parallax = render_parallax_px(res.pose, pose, cfg, blur_model=blur_model, window=res.window)
        if diagnostics is not None and parallax < diagnostics.get("parallax_px", float("inf")):
            shift, angle = pose_difference(res.pose, pose)
            diagnostics.update(parallax_px=parallax, shift_mm=shift, angle_deg=angle)
        if parallax > cfg.animation.reuse_max_parallax_px:
            continue
        paths = [_resolve(res, p, cfg) for p in list(res.color_paths) + list(res.position_paths)]
        if not paths or not all(p.exists() for p in paths):
            continue
        if min(p.stat().st_mtime for p in paths[:1] + paths[-1:]) < scene_time:
            continue   # the scene changed after this render
        return res
    return None


def _link(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        return
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# Prepared backdrop
# ---------------------------------------------------------------------------

@dataclass
class PreparedBackdrop:
    """A post-processed loop (a static backdrop is a loop of one frame). Duck-typed plate source of
    `studio.compositing.Compositor`: `plates`, `row_offset`, `mask_rows`, `height`, `width`, `frames`."""
    folder: Path
    meta: dict[str, Any]
    plates: np.ndarray                  # uint8 memmap (N, rows, width, 3)
    mask_rows: np.ndarray               # float32 (rows, width)
    thumbs: Optional[np.ndarray] = None
    thumb_mask: Optional[np.ndarray] = None
    tv_first: Optional[np.ndarray] = None
    reused: dict[str, bool] = field(default_factory=dict)

    @property
    def scene_id(self) -> str:
        return str(self.meta["scene_id"])

    @property
    def stamp(self) -> str:
        return str(self.meta["stamp"])

    @property
    def frames(self) -> int:
        return int(self.meta["frames"])

    @property
    def fps(self) -> float:
        return float(self.meta["fps"])

    @property
    def row_offset(self) -> int:
        return int(self.meta["row_offset"])

    @property
    def rows(self) -> int:
        return int(self.meta["rows"])

    @property
    def width(self) -> int:
        return int(self.meta["width"])

    @property
    def height(self) -> int:
        return int(self.meta["height"])

    @property
    def tv_loop(self) -> Path:
        return self.folder / TV_LOOP_NAME

    @property
    def url(self) -> str:
        """Served by the orchestrator (`/api/backdrops/<scene>/<stamp>/tv_loop.mp4`, HTTP range support)."""
        return f"/api/backdrops/{self.scene_id}/{self.stamp}/{TV_LOOP_NAME}?v={str(self.meta.get('tv_key', ''))[:8]}"

    @property
    def seam_motion(self) -> Optional[dict[str, Any]]:
        return self.meta.get("seam_motion")

    @property
    def closure(self) -> Optional[dict[str, Any]]:
        return self.meta.get("closure")

    @property
    def mask(self) -> np.ndarray:
        m = np.zeros((self.height, self.width), np.float32)
        m[self.row_offset:self.row_offset + self.rows] = self.mask_rows
        return m

    def plate(self, index: int) -> Plate:
        """Full-size float plate of one frame (zeros outside the stored rows)."""
        return self.mean_plate([index])

    def mean_plate(self, indices: Sequence[int]) -> Plate:
        """Mean of the plates of these frames (the filmed frames of a seam check show several loop frames)."""
        idx = [int(i) % self.frames for i in indices] or [0]
        acc = np.zeros((self.rows, self.width, 3), np.float64)
        for i in idx:
            acc += self.plates[i]
        rgb = np.zeros((self.height, self.width, 3), np.float32)
        rgb[self.row_offset:self.row_offset + self.rows] = (acc / (255.0 * len(idx))).astype(np.float32)
        return Plate(rgb=rgb, mask=self.mask)

    @classmethod
    def load(cls, folder: str | Path) -> "PreparedBackdrop":
        folder = Path(folder)
        meta = _read_meta(folder)
        if meta is None:
            raise FileNotFoundError(f"No prepared backdrop in {folder}")
        plates = np.load(folder / PLATES_NAME, mmap_mode="r")
        mask_rows = np.load(folder / MASK_ROWS_NAME).astype(np.float32)
        thumbs = np.load(folder / THUMBS_NAME) if (folder / THUMBS_NAME).exists() else None
        tmask = np.load(folder / THUMB_MASK_NAME) if (folder / THUMB_MASK_NAME).exists() else None
        tv0 = read_image(folder / TV_FIRST_NAME) if (folder / TV_FIRST_NAME).exists() else None
        return cls(folder=folder, meta=meta, plates=plates, mask_rows=mask_rows, thumbs=thumbs, thumb_mask=tmask,
                   tv_first=tv0)

    def close(self) -> None:
        """Drop this object's reference to the plates memmap. The file is unmapped (and can be replaced on
        Windows) once nothing else holds the plates: drop the compositor that uses them too."""
        self.plates = np.zeros((0, max(1, self.rows), max(1, self.width), 3), np.uint8)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def _luma_lin(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 2:
        return a.astype(np.float32)
    lin = srgb_to_linear(to_float(a[..., :3]))
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)


def seam_rows(seam: Seam | float | np.ndarray, width: int) -> np.ndarray:
    """Seam row (raw camera pixels) at every column 0..width-1."""
    if isinstance(seam, Seam):
        pts = np.asarray(seam.points_px, dtype=np.float64)
        order = np.argsort(pts[:, 0])
        return np.interp(np.arange(width), pts[order, 0], pts[order, 1])
    s = np.asarray(seam, dtype=np.float64)
    return np.full(width, float(s)) if s.ndim == 0 else s.reshape(-1)[:width]


@dataclass
class SeamMotionReport:
    pairs: int
    max_motion_px: float            # largest per-pair FLOW_PERCENTILE of the flow magnitude in the calm band
    mean_motion_px: float
    max_luma_change: float          # largest per-pair mean |ΔY| (linear) in the calm band
    mean_luma_change: float
    worst_motion_pair: tuple[int, int]
    worst_luma_pair: tuple[int, int]
    wrap_motion_px: float           # last -> first frame
    wrap_luma_change: float
    band_px: float
    motion_threshold: float
    luma_threshold: float
    ok: bool
    per_pair_motion: list[float] = field(default_factory=list)
    per_pair_luma: list[float] = field(default_factory=list)

    def as_dict(self, with_pairs: bool = False) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if with_pairs or not k.startswith("per_pair")}
        d["worst_motion_pair"] = list(self.worst_motion_pair)
        d["worst_luma_pair"] = list(self.worst_luma_pair)
        return d


def check_seam_motion(window_or_camera_frames: Sequence[np.ndarray], seam: Seam | float | np.ndarray, cfg: Config,
                      *, row_offset: int = 0, band_px: Optional[float] = None) -> SeamMotionReport:
    """Motion and light changes near the seam between consecutive frames, the wrap (last → first) included.

    Frames: RGB images (encoded, uint8 or float) or 2-D linear luminance, all the same size; their row r is the
    image row r + `row_offset` (crops). `seam`: `Seam` (its polyline), a row, or a row per column, in the frames'
    image coordinates. Band: `animation.seam_calm_band_px` on each side of the seam (`band_px` overrides it, e.g.
    for window frames sampled at the TV pitch). Motion = `FLOW_PERCENTILE` of the Farneback optical-flow magnitude
    on the band; light = mean |ΔY| of the linear luminance on the band. ok when both stay within
    `animation.seam_max_motion_px_per_frame` and `animation.seam_max_luma_change_per_frame` for every pair."""
    a = cfg.animation
    band = float(a.seam_calm_band_px if band_px is None else band_px)
    lum = [_luma_lin(f) for f in window_or_camera_frames]
    if not lum:
        raise ValueError("check_seam_motion: no frame")
    h, w = lum[0].shape
    ys = seam_rows(seam, w) - float(row_offset)
    rr = np.arange(h, dtype=np.float64)[:, None]
    sel = np.abs(rr - ys[None, :]) <= band
    if not sel.any():
        raise ValueError("check_seam_motion: the seam band is outside the frames")
    r0, r1 = int(np.flatnonzero(sel.any(axis=1))[0]), int(np.flatnonzero(sel.any(axis=1))[-1]) + 1
    sel_c = sel[r0:r1]
    gray = [np.clip(np.rint(linear_to_srgb(y[r0:r1]) * 255.0), 0, 255).astype(np.uint8) for y in lum]
    n = len(lum)
    pairs = [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)] if n > 1 else [(0, 0)]
    motion, luma = [], []
    for i, j in pairs:
        if i == j:
            motion.append(0.0)
            luma.append(0.0)
            continue
        flow = cv2.calcOpticalFlowFarneback(gray[i], gray[j], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.hypot(flow[..., 0], flow[..., 1])[sel_c]
        motion.append(float(np.percentile(mag, FLOW_PERCENTILE)))
        luma.append(float(np.abs(lum[j][r0:r1][sel_c] - lum[i][r0:r1][sel_c]).mean()))
    km, kl = int(np.argmax(motion)), int(np.argmax(luma))
    ok = max(motion) <= a.seam_max_motion_px_per_frame and max(luma) <= a.seam_max_luma_change_per_frame
    return SeamMotionReport(pairs=len(pairs), max_motion_px=round(max(motion), 4),
                            mean_motion_px=round(float(np.mean(motion)), 4), max_luma_change=round(max(luma), 6),
                            mean_luma_change=round(float(np.mean(luma)), 6), worst_motion_pair=pairs[km],
                            worst_luma_pair=pairs[kl], wrap_motion_px=round(motion[-1], 4),
                            wrap_luma_change=round(luma[-1], 6), band_px=band,
                            motion_threshold=a.seam_max_motion_px_per_frame,
                            luma_threshold=a.seam_max_luma_change_per_frame, ok=bool(ok),
                            per_pair_motion=[round(x, 4) for x in motion], per_pair_luma=[round(x, 6) for x in luma])


@dataclass
class LoopClosureReport:
    closure_change: float     # mean |ΔY| (linear) between the closing frame and frame 0
    median_step: float        # median mean |ΔY| between consecutive frames
    max_abs_change: float     # largest |ΔY| at a pixel for the closure
    mode: str                 # "identical" (frame N given) or "wrap" (last frame -> frame 0)
    ok: bool

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def check_loop_closure(frames: Sequence[np.ndarray], cfg: Optional[Config] = None, *,
                       closing_frame: Optional[np.ndarray] = None) -> LoopClosureReport:
    """Seamless-loop check. With `closing_frame` (frame N rendered one period after frame 0) it must equal frame 0;
    without, `frames` is the full loop 0..N−1 and the wrap N−1 → 0 must look like an ordinary step (at most
    `CLOSURE_STEP_FACTOR` × the median step, or `CLOSURE_MIN_FRACTION` × the seam luminance threshold).
    Frames: RGB (encoded) or 2-D linear luminance, same size (thumbnails are enough)."""
    cfg = cfg or Config()
    lum = [_luma_lin(f) for f in frames]
    if not lum:
        raise ValueError("check_loop_closure: no frame")
    steps = [float(np.abs(lum[i + 1] - lum[i]).mean()) for i in range(len(lum) - 1)]
    median = float(np.median(steps)) if steps else 0.0
    floor = CLOSURE_MIN_FRACTION * cfg.animation.seam_max_luma_change_per_frame
    if closing_frame is not None:
        d = np.abs(_luma_lin(closing_frame) - lum[0])
        change, mode = float(d.mean()), "identical"
        ok = change <= floor
    else:
        d = np.abs(lum[0] - lum[-1])
        change, mode = float(d.mean()), "wrap"
        ok = len(lum) == 1 or change <= max(CLOSURE_STEP_FACTOR * median, floor)
    return LoopClosureReport(closure_change=round(change, 6), median_step=round(median, 6),
                             max_abs_change=round(float(d.max()), 6), mode=mode, ok=bool(ok))


# ---------------------------------------------------------------------------
# Worker (one process per CPU; module-level so that it can be pickled on Windows)
# ---------------------------------------------------------------------------

_JOB: dict[str, Any] = {}


def _init_worker(job: dict[str, Any]) -> None:
    cv2.setNumThreads(1)   # one frame per process: no oversubscription
    _JOB.clear()
    _JOB.update(job)
    from studio.geometry.optics import blur_model
    cfg = job["cfg"]
    _JOB["model"] = blur_model(cfg, job["camera"], job["pose"], job["optics"])


def load_window_frame(color_path: str | Path, position_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(rgb float32 encoded sRGB, position float32 (h, w, 3) in Blender world axes) of one window frame. The
    position pass is an OpenEXR file (read by `studio.render.blender.read_position_exr`: the OpenCV build has no
    OpenEXR) or a `.npy` array (planar reference renders, tests)."""
    rgb = to_float(read_image(color_path))
    if str(position_path).lower().endswith(".npy"):
        pos = np.load(position_path).astype(np.float32)
    else:
        from studio.render.blender import read_position_exr
        pos = np.asarray(read_position_exr(position_path), dtype=np.float32)
    if pos.shape[:2] != rgb.shape[:2] or pos.ndim != 3 or pos.shape[2] < 3:
        raise ValueError(f"Position pass {pos.shape} does not match the colour {rgb.shape}: {position_path}")
    return rgb, np.ascontiguousarray(pos[..., :3])


def window_blur_chain(rgb_w: np.ndarray, depth_w: np.ndarray, geom: WindowGeometry, cfg: Config, model: Any, *,
                      full_range: bool = True, chroma: bool = True) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """The two sides of the seam from ONE blurred window (ARCHITECTURE.md §12, "one blur, one chroma path"):

    1. the ADDED blur σ_add(Z) = √(σ(Z)² − σ_panel²) (TV pixels) on the whole window, in linear light, with one
       depth-layer partition for both sides;
    2. TV side: that window quantised to 8 bits (its crop is the TV image, encoded as the loop);
    3. extension side: the same 8-bit window through the video's chroma path (`chroma_round_trip`, blocks aligned
       on TV pixel (0, 0)), then the panel blur σ_panel (what the lens adds when it films the panel) as a uniform
       Gaussian in TV pixels, still on the window: the camera view warped from it is band-limited BEFORE it is
       sampled at the coarser camera pitch (no aliasing), like the camera filming the TV.

    Returns (window for the TV: 8-bit RGB; window for the plate: float32 encoded sRGB, None with `chroma` False:
    TV side only). The window image may be rendered at another scale (preset `scale`): the blurs are scaled, and
    the chroma path (defined on the TV grid) is applied only at scale 1."""
    from studio.render.plate import default_tv_blur_fn
    from studio.render.post import apply_depth_blur, gaussian_blur

    sx = rgb_w.shape[1] / geom.width
    add = default_tv_blur_fn(cfg, None, None, model)
    blurred = apply_depth_blur(rgb_w, depth_w, lambda z: add(z) * sx, cfg)
    tv8 = to_uint8(np.clip(blurred, 0.0, 1.0))
    if not chroma:
        return tv8, None
    scale_one = abs(sx - 1.0) < 1e-9 and rgb_w.shape[0] == geom.height
    src = chroma_round_trip(tv8, full_range, phase=(geom.u0, geom.v0)) if scale_one else tv8
    sigma = float(model.panel_sigma()) * float(model.tv_px_per_camera_px()) * sx
    lin = gaussian_blur(srgb_to_linear(to_float(src)), sigma)
    return tv8, linear_to_srgb(np.clip(lin, 0.0, 1.0)).astype(np.float32)


def _no_blur(z: np.ndarray) -> np.ndarray:
    return np.zeros(np.shape(z), np.float32)


def _post_frame(i: int, do_tv: bool, do_plate: bool) -> dict[str, Any]:
    from studio.render import plate as plate_mod
    from studio.render import window as win

    J = _JOB
    cfg: Config = J["cfg"]
    camera: CameraModel = J["camera"]
    pose: TVPose = J["pose"]
    geom: WindowGeometry = J["window"]
    t0 = time.monotonic()
    rgb_w, pos_w = load_window_frame(J["color_paths"][i], J["position_paths"][i])
    # camera depth with the CALIBRATED pose (the render eye may differ from it by up to the reuse thresholds)
    depth_w = win.depth_from_position(pos_w, pose, cfg)
    out: dict[str, Any] = {"i": i, "load_s": time.monotonic() - t0}
    t1 = time.monotonic()
    tv_w, plate_w = window_blur_chain(rgb_w, depth_w, geom, cfg, J["model"], full_range=J["full_range"],
                                      chroma=do_plate)
    del rgb_w, pos_w
    out["blur_s"] = time.monotonic() - t1
    if do_tv:
        t1 = time.monotonic()
        tv = to_uint8(win.tv_image_from_window(tv_w, geom, cfg, margin_px=0))
        out["yuv"] = YUVFrame(tv.shape[1], tv.shape[0], rgb_to_yuv420(tv, J["full_range"]))
        if i == 0:
            out["tv0"] = tv
        out["tv_s"] = time.monotonic() - t1
    if do_plate:
        t2 = time.monotonic()
        rgb_c = win.camera_view_from_window(plate_w, geom, camera, pose, cfg)
        del plate_w
        # already blurred on the window (full σ(Z)): the plate chain only adds distortion, gain, seam, LUT
        plate = plate_mod.build_extension_plate(rgb_c, None, cfg, camera=camera, lut=J["lut"], gain=J["gain"],
                                                mask=J["mask"], blur_fn=_no_blur, pose=pose,
                                                seam_correction=J["seam_correction"])
        u8 = to_uint8(plate.rgb)
        r0, r1 = J["rows"]
        mm = np.load(J["plates_path"], mmap_mode="r+")
        mm[i] = u8[r0:r1]
        mm.flush()
        del mm
        th, tw = J["thumb_shape"]
        out["thumb"] = cv2.resize(u8, (tw, th), interpolation=cv2.INTER_AREA)
        b0, b1 = J["band_rows"]
        out["band"] = _luma_lin(u8[b0:b1]).astype(np.float16)
        out["plate_s"] = time.monotonic() - t2
    out["total_s"] = time.monotonic() - t0
    return out


# ---------------------------------------------------------------------------
# Post-processing of a window sequence
# ---------------------------------------------------------------------------

def _plate_rows(mask: np.ndarray, seam_y: np.ndarray, cfg: Config) -> tuple[int, int]:
    H = mask.shape[0]
    active = np.flatnonzero(mask.max(axis=1) > 0)
    if active.size == 0:
        raise ValueError("The extension mask is empty")
    lo = int(active[0])
    hi = int(active[-1]) + 1
    below = int(math.ceil(float(np.max(seam_y)) + float(cfg.compositing.seam_check_band_px[1]))) + 2
    return lo, min(H, max(hi, below))


def _band_rows(seam_y: np.ndarray, H: int, cfg: Config) -> tuple[int, int]:
    b = float(cfg.animation.seam_calm_band_px)
    return max(0, int(math.floor(float(seam_y.min()) - b))), min(H, int(math.ceil(float(seam_y.max()) + b)) + 1)


def _seam_y(art: CalibrationArtifacts, mask: np.ndarray) -> np.ndarray:
    W = mask.shape[1]
    if art.seam is not None:
        return seam_rows(art.seam, W)
    # without a seam: lowest row where the mask is at least 0.5, per column
    m = mask >= 0.5
    rows = np.where(m.any(axis=0), m.shape[0] - 1 - np.argmax(m[::-1], axis=0), 0)
    return rows.astype(np.float64)


def thumbnail_mask(camera: CameraModel, H_tv_to_cam: np.ndarray, mask: np.ndarray, cfg: Config,
                   shape: tuple[int, int]) -> np.ndarray:
    """(h, w) bool: thumbnail pixels fully on the filmed TV (inside the active area by `THUMB_INSET_TV_PX`) and
    fully below the extension mask."""
    th, tw = shape
    W, H = camera.width, camera.height
    xs = (np.arange(tw) + 0.5) * (W / tw) - 0.5
    ys = (np.arange(th) + 0.5) * (H / th) - 0.5
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    if np.any(camera.dist_np()):
        pts = cv2.undistortPoints(pts.reshape(-1, 1, 2), camera.K_np(), camera.dist_np(), P=camera.K_np()).reshape(-1, 2)
    tv = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.linalg.inv(np.asarray(H_tv_to_cam, np.float64)))
    tv = tv.reshape(th, tw, 2)
    Wtv, Htv = cfg.hardware.tv.resolution_px
    m = THUMB_INSET_TV_PX
    inside = (tv[..., 0] >= m) & (tv[..., 0] <= Wtv - 1 - m) & (tv[..., 1] >= m) & (tv[..., 1] <= Htv - 1 - m)
    ext = cv2.resize((np.asarray(mask, np.float32) > 0).astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA)
    ext = cv2.dilate((ext > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return inside & ~ext


def available_memory_bytes() -> Optional[int]:
    """Memory that new processes can still commit (Windows: available page file / commit limit; elsewhere:
    available physical memory), None when unknown."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = _MemStatus()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(min(st.ullAvailPageFile, st.ullAvailPhys + st.ullAvailPageFile // 2))
            return None
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        return None


def default_workers(window_pixels: Optional[int] = None) -> int:
    """`os.cpu_count() - 2`, limited by the memory: each process needs about MEMORY_PER_WINDOW_PIXEL bytes per
    pixel of the window render (measured: 3.3 GB peak commit for a 3880 x 3305 window)."""
    n = max(1, (os.cpu_count() or 2) - 2)
    if window_pixels:
        avail = available_memory_bytes()
        if avail is not None:
            n = min(n, max(1, int(MEMORY_SHARE * avail // (MEMORY_PER_WINDOW_PIXEL * int(window_pixels)))))
    return n


def post_window_sequence(result: SequenceResult, calibration_artifacts: CalibrationArtifacts, cfg: Config,
                         workers: Optional[int] = None, *, folder: Optional[str | Path] = None,
                         progress: Optional[ProgressFn] = None, reuse: bool = True, full_range: bool = True,
                         codec: str = "h264", blur_model: Any = None,
                         cancel: Any = None) -> PreparedBackdrop:
    """Post-process every frame of a window sequence (TV image + extension plate) and store the prepared backdrop
    (see the module docstring). `workers` ≤ 1 runs in this process. `progress(stage, done, total)` with stage
    "post" (frames done) and "encode". `folder`: default `backdrops/<scene>/<calibration stamp>`. `cancel`: a
    `threading.Event`; when set, the work stops after the frames in progress (`PostCancelled`, nothing stored)."""
    art = calibration_artifacts
    t_start = time.monotonic()
    camera = art.camera
    pose = art.pose.pose
    if art.mask is None:
        raise ValueError("The calibration has no extension mask")
    mask = to_float(np.asarray(art.mask))
    mask = np.ascontiguousarray(mask[..., 0] if mask.ndim == 3 else mask, dtype=np.float32)
    if mask.shape != (camera.height, camera.width):
        raise ValueError(f"Mask {mask.shape} != camera {camera.height}x{camera.width}")
    if len(result.color_paths) < result.frames or len(result.position_paths) < result.frames:
        raise ValueError("The sequence lists fewer images than frames")
    n = int(result.frames)
    if blur_model is None:
        from studio.geometry.optics import blur_model as make_model
        blur_model = make_model(cfg, camera, pose, art.optics)
    margin = int(blur_model.tv_margin_px())
    g = result.window
    Wtv, Htv = cfg.hardware.tv.resolution_px
    m_avail = min(-g.u0, -g.v0, g.width + g.u0 - Wtv, g.height + g.v0 - Htv)
    if m_avail < 0:
        raise ValueError(f"The window {g} does not contain the active area")
    if m_avail < margin:
        log.warning("Window %s holds a guard band of %d px instead of %d", g, m_avail, margin)
        margin = int(m_avail)

    out_dir = Path(folder) if folder is not None else backdrops_root(cfg) / result.scene_id / art.stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    video = video_settings(cfg, full_range=full_range, codec=codec)
    seam_y = _seam_y(art, mask)
    rows = _plate_rows(mask, seam_y, cfg)
    band = _band_rows(seam_y, camera.height, cfg)
    tv_key = tv_cache_key(result, blur_model, margin, cfg, video)
    plates_key = plates_cache_key(tv_key, art, rows, cfg, blur_model)
    blur = _blur_params(blur_model)
    th, tw = max(1, camera.height // THUMB_DIV), max(1, camera.width // THUMB_DIV)

    # -- cache lookup
    tv_src = plates_src = None
    if reuse:
        for f, meta in _candidates(out_dir.parent, out_dir):
            try:
                used = TVPose.model_validate(meta.get("pose_used"))
            except Exception:
                continue
            if tv_src is None and meta.get("tv_key") == tv_key \
                    and pose_reusable(used, pose, cfg, blur_model=blur_model) \
                    and blur_reusable(meta.get("blur"), blur) \
                    and (f / TV_LOOP_NAME).exists() and (f / TV_FIRST_NAME).exists():
                tv_src = (f, meta)
            if plates_src is None and meta.get("plates_key") == plates_key and \
                    all((f / x).exists() for x in (PLATES_NAME, MASK_ROWS_NAME, THUMBS_NAME, THUMB_MASK_NAME)):
                plates_src = (f, meta)
    do_tv, do_plate = tv_src is None, plates_src is None
    if tv_src is not None and tv_src[0] != out_dir:
        for name in (TV_LOOP_NAME, TV_FIRST_NAME):
            _link(tv_src[0] / name, out_dir / name)
    if plates_src is not None and plates_src[0] != out_dir:
        for name in (PLATES_NAME, MASK_ROWS_NAME, THUMBS_NAME, THUMB_MASK_NAME):
            _link(plates_src[0] / name, out_dir / name)

    timings: dict[str, Any] = {}
    seam_motion = closure = None
    if do_tv or do_plate:
        plates_path = out_dir / PLATES_NAME
        if do_plate:
            mm = np.lib.format.open_memmap(plates_path.with_suffix(".partial.npy"), mode="w+", dtype=np.uint8,
                                           shape=(n, rows[1] - rows[0], camera.width, 3))
            del mm
        job = {"cfg": cfg, "camera": camera, "pose": pose, "optics": art.optics,
               "window": result.window, "margin_px": margin, "full_range": full_range,
               "color_paths": [str(_resolve(result, p, cfg)) for p in result.color_paths[:n]],
               "position_paths": [str(_resolve(result, p, cfg)) for p in result.position_paths[:n]],
               "lut": art.lut, "gain": art.gain, "mask": mask, "seam_correction": art.seam_correction,
               "plates_path": str(plates_path.with_suffix(".partial.npy")), "rows": rows, "band_rows": band,
               "thumb_shape": (th, tw)}
        thumbs = np.zeros((n, th, tw, 3), np.uint8) if do_plate else None
        bands: list[Optional[np.ndarray]] = [None] * n
        stats = {"load_s": 0.0, "blur_s": 0.0, "tv_s": 0.0, "plate_s": 0.0, "total_s": 0.0}
        tv0: list[np.ndarray] = []
        done = [0]

        def collect(r: dict[str, Any]) -> None:
            for k in stats:
                stats[k] += float(r.get(k, 0.0))
            if "tv0" in r:
                tv0.append(r["tv0"])
            if do_plate:
                thumbs[r["i"]] = r["thumb"]
                bands[r["i"]] = r["band"]
            done[0] += 1
            if progress is not None:
                try:
                    progress("post", done[0], n)
                except Exception:
                    log.exception("progress callback")

        n_workers = default_workers(g.width * g.height) if workers is None else int(workers)
        n_workers = max(1, min(n_workers, n))
        t_post = time.monotonic()
        frames_gen = _run_frames(job, n, do_tv, do_plate, n_workers, collect, cancel)
        try:
            if do_tv:
                info = encode_tv_loop(frames_gen, out_dir / TV_LOOP_NAME, result.fps, cfg, full_range=full_range,
                                      codec=codec, frames=n)
                timings["encode"] = info
            else:
                for _ in frames_gen:
                    pass
        except BaseException:
            frames_gen.close()
            plates_path.with_suffix(".partial.npy").unlink(missing_ok=True)
            raise
        finally:
            frames_gen.close()
        timings.update({"post_wall_s": round(time.monotonic() - t_post, 3), "workers": n_workers,
                        "frames": n, **{f"sum_{k}": round(v, 3) for k, v in stats.items()},
                        "tv": do_tv, "plates": do_plate})
        if do_tv and tv0:
            write_image(out_dir / TV_FIRST_NAME, tv0[0])
        if do_plate:
            try:
                os.replace(plates_path.with_suffix(".partial.npy"), plates_path)
            except PermissionError as exc:   # Windows: the previous plates of this folder are still mapped
                raise RuntimeError(f"{plates_path} is still in use (close the previous PreparedBackdrop and its "
                                   "compositor first)") from exc
            np.save(out_dir / MASK_ROWS_NAME, mask[rows[0]:rows[1]].astype(np.float32))
            np.save(out_dir / THUMBS_NAME, thumbs)
            np.save(out_dir / THUMB_MASK_NAME, thumbnail_mask(camera, np.asarray(art.pose.H_tv_to_cam), mask, cfg,
                                                              (th, tw)))
            seam_motion = check_seam_motion([b.astype(np.float32) for b in bands], seam_y, cfg,
                                            row_offset=band[0]).as_dict()
            closure = check_loop_closure(list(thumbs), cfg).as_dict()
    if not do_plate:
        prev = plates_src[1]
        seam_motion, closure = prev.get("seam_motion"), prev.get("closure")
    meta = {"version": LOOP_VERSION, "scene_id": result.scene_id, "stamp": art.stamp, "frames": n,
            "fps": float(result.fps), "row_offset": rows[0], "rows": rows[1] - rows[0], "width": camera.width,
            "height": camera.height, "band_rows": list(band), "thumb_shape": [th, tw], "margin_px": margin,
            "pose_used": _pose_json(pose), "render": result.model_dump(mode="json"),
            "relight_key": None if result.relight is None else result.relight.cache_key(),
            "tv_key": tv_key, "plates_key": plates_key, "lut_gain_hash": art.arrays_hash(),
            "blur": blur, "video": video,
            "reused": {"tv": not do_tv, "plates": not do_plate,
                       "tv_from": None if tv_src is None else tv_src[0].name,
                       "plates_from": None if plates_src is None else plates_src[0].name},
            "timings": {**timings, "total_s": round(time.monotonic() - t_start, 3)},
            "seam_motion": seam_motion, "closure": closure,
            "created": datetime.now().isoformat(timespec="seconds")}
    (out_dir / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    prepared = PreparedBackdrop.load(out_dir)
    prepared.reused = {"tv": not do_tv, "plates": not do_plate}
    return prepared


def _run_frames(job: dict[str, Any], n: int, do_tv: bool, do_plate: bool, workers: int,
                collect: Callable[[dict[str, Any]], None], cancel: Any = None) -> Iterator[YUVFrame]:
    """Post-process frames 0..n−1 (in a pool when workers > 1); yields the TV frames IN ORDER (when do_tv) while
    at most `IN_FLIGHT_PER_WORKER × workers` frames are in progress or waiting."""
    if workers <= 1:
        saved = dict(_JOB)
        _init_worker(job)
        try:
            for i in range(n):
                if cancel is not None and cancel.is_set():
                    raise PostCancelled()
                r = _post_frame(i, do_tv, do_plate)
                collect(r)
                if do_tv:
                    yield r["yuv"]
        finally:
            _JOB.clear()
            _JOB.update(saved)
        return
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(job,))
    try:
        pending: dict[int, Future] = {}
        next_submit = next_emit = 0
        limit = IN_FLIGHT_PER_WORKER * workers
        while next_emit < n:
            if cancel is not None and cancel.is_set():
                raise PostCancelled()
            while next_submit < n and len(pending) < limit:
                pending[next_submit] = pool.submit(_post_frame, next_submit, do_tv, do_plate)
                next_submit += 1
            r = pending.pop(next_emit).result()   # in order: the encoder needs frame k before frame k + 1
            next_emit += 1
            collect(r)
            if do_tv:
                yield r.pop("yuv")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
