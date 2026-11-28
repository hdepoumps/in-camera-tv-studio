"""Blender render engine: extended-window renders of the scenes' Blender versions (ARCHITECTURE.md §11-12).

`BlenderEngine(cfg)` writes a JSON job (window, eye C, frames, preset, relight) and runs Blender in the background:

    <blender> -b [scene.blend] --factory-startup --python-exit-code 1 --python blender/vs_blender/job.py -- job.json

- Executable, device, timeout and presets come from `render.blender`. The Blender process is started with
  `subprocess.Popen` and only THAT process is ever stopped (on timeout, through its own Popen object): never by
  name, the presenter may have Blender or ComfyUI open.
- Blender's output is streamed to `blender.log` in the render folder; `VS_PROGRESS {...}` lines give the progress
  (optional `on_progress(done, total)` callback).
- Scenes: `cfg.scenes.folder/<id>/scene.json`, section "blender" (`blend`, `build`, `loop_frames`, `fps`,
  `relight`). A missing .blend is built first when `build` is set (build mode of the job). Test-only inline objects
  (`test_points`, `test_planes`, `world`) are rendered from an empty scene when there is no .blend.
- Outputs per frame: `frame_{index:05d}.png` (16-bit encoded sRGB) and `frame_{index:05d}_position.exr` (Position
  pass, float32, Blender world axes), read back by `load_window_frame` (own OpenEXR scanline reader: OpenCV only
  reads R/G/B/A channels, the pass has X/Y/Z).
- `render()` implements the `RenderEngine` protocol: frame 0 of the window, returned as the requested view through
  `studio.render.window` (one Blender run serves both views: the last window render is cached).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
import warnings
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional, Sequence

import numpy as np

from studio.config import project_path
from studio.contracts import CameraModel, Config, RelightParams, SequenceResult, TVPose
from studio.image_io import read_image, to_float
from studio.render import window as win

View = Literal["tv", "camera"]

JOB_SCRIPT = Path(__file__).resolve().parents[2] / "blender" / "vs_blender" / "job.py"
CLIP_START_M = 0.05            # near clip of the window camera (objects closer than 5 cm to the lens: none)
CLIP_END_FACTOR = 10.0         # far clip = this × render.infinite_depth_m
PROGRESS_PREFIX = "VS_PROGRESS"
_KILL_WAIT_S = 10.0            # wait for our own killed process to exit
_WAIT_STEP_S = 0.5             # polling step of the inactivity timeout
# Disk space of one rendered frame per window pixel: 16-bit PNG colour (measured 45.7 MB for 3840 x 3265 = 3.6 B/px)
# + float32 ZIP position pass (8.7 MB = 0.7 B/px), with a margin for busy scenes.
RENDER_BYTES_PER_PIXEL = 5.0
DISK_MARGIN = 1.25             # free space required = estimate x this
RENDER_FOLDER_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}-[A-Za-z0-9_]+$")   # folders written by `_out_folder`

TEXT_NOT_FOUND = "Blender was not found ({path}): set render.blender.executable in config/local.yaml."
TEXT_FAILED = "Blender stopped with an error (exit code {code}): see the log {log}."
TEXT_TIMEOUT = "Blender printed nothing for {seconds} s: the Blender process was stopped."
TEXT_NO_SECTION = "The scene {scene} has no Blender version."
TEXT_NO_BLEND = "The Blender file of the scene {scene} is missing and the scene has no build script."
TEXT_BUILD_FAILED = "Building the Blender file of the scene {scene} failed: see the log {log}."
TEXT_UNKNOWN_PRESET = "Unknown Blender render preset: {preset}."
TEXT_MISSING_OUTPUT = "Blender did not write frame {index}: see the log {log}."
TEXT_SCENE_NOT_FOUND = "Scene not found: {scene}."
TEXT_CANCELLED = "Blender render cancelled: the Blender process was stopped."
TEXT_DISK_FULL = ("Not enough free disk space for the Blender render: about {need} GB needed in {folder}, {free} GB "
                  "free. Free some space (old renders are in {renders}).")


class BlenderError(RuntimeError):
    """A Blender render failed. `text` is an English, presenter-facing template translated by `studio.i18n.tr`;
    `str(error)` is the English text with `params` interpolated."""

    def __init__(self, text: str, **params: Any) -> None:
        self.text = text
        self.params = params
        super().__init__(text.format(**params) if params else text)

    def translated(self, locale: str = "en") -> str:
        from studio.i18n import tr
        return tr(self.text, locale, **self.params)


# ---------------------------------------------------------------------------
# OpenEXR reader (scanline images, single or multi-part; NONE / RLE / ZIPS / ZIP; HALF / FLOAT / UINT)
# ---------------------------------------------------------------------------

_EXR_MAGIC = 20000630
_LINES_PER_BLOCK = {0: 1, 1: 1, 2: 1, 3: 16}
_PIXEL_DTYPES = {0: np.dtype("<u4"), 1: np.dtype("<f2"), 2: np.dtype("<f4")}


def _exr_header(data: bytes, p: int) -> tuple[dict[str, tuple[str, bytes]], int]:
    hdr: dict[str, tuple[str, bytes]] = {}
    while data[p] != 0:
        e = data.index(b"\0", p)
        name = data[p:e].decode("latin-1")
        p = e + 1
        e = data.index(b"\0", p)
        typ = data[p:e].decode("latin-1")
        p = e + 1
        (size,) = struct.unpack_from("<i", data, p)
        p += 4
        hdr[name] = (typ, data[p:p + size])
        p += size
    return hdr, p + 1


def _exr_channels(raw: bytes) -> list[tuple[str, int]]:
    out, q = [], 0
    while raw[q] != 0:
        e = raw.index(b"\0", q)
        name = raw[q:e].decode("utf-8", errors="replace")
        q = e + 1
        pixel_type, _plinear, x_sampling, y_sampling = struct.unpack_from("<iB3xii", raw, q)
        q += 16
        if x_sampling != 1 or y_sampling != 1:
            raise ValueError(f"OpenEXR: sub-sampled channel {name!r} is not supported")
        out.append((name, pixel_type))
    return out


def _undo_predictor_and_interleave(buf: bytes) -> bytes:
    t = np.frombuffer(buf, dtype=np.uint8).copy()
    if t.size == 0:
        return b""
    t[1:] -= np.uint8(128)                      # modulo 256
    t = np.cumsum(t, dtype=np.uint8)            # wraps modulo 256: undoes the delta predictor
    half = (t.size + 1) // 2
    out = np.empty_like(t)
    out[0::2] = t[:half]
    out[1::2] = t[half:]
    return out.tobytes()


def _rle_decompress(buf: bytes, expected: int) -> bytes:
    out = bytearray()
    i = 0
    while i < len(buf) and len(out) < expected:
        count = struct.unpack_from("<b", buf, i)[0]
        i += 1
        if count < 0:
            out += buf[i:i - count]
            i -= count
        else:
            out += bytes([buf[i]]) * (count + 1)
            i += 1
    return bytes(out)


def read_exr(path: str | Path) -> dict[str, np.ndarray]:
    """All channels of a scanline OpenEXR file (every part), as float32 (H, W) arrays keyed by channel name."""
    data = Path(path).read_bytes()
    magic, version = struct.unpack_from("<ii", data, 0)
    if magic != _EXR_MAGIC:
        raise ValueError(f"Not an OpenEXR file: {path}")
    if version & 0x200 or version & 0x800:
        raise ValueError(f"OpenEXR: tiled or deep images are not supported: {path}")
    multipart = bool(version & 0x1000)
    p = 8
    headers = []
    while True:
        hdr, p = _exr_header(data, p)
        headers.append(hdr)
        if not multipart or data[p] == 0:
            p += 1 if multipart else 0
            break
    parts = []
    for hdr in headers:
        x0, y0, x1, y1 = struct.unpack("<4i", hdr["dataWindow"][1])
        comp = hdr["compression"][1][0]
        if comp not in _LINES_PER_BLOCK:
            raise ValueError(f"OpenEXR: compression {comp} is not supported (use NONE, RLE, ZIPS or ZIP): {path}")
        if "type" in hdr and hdr["type"][1].rstrip(b"\0") not in (b"scanlineimage",):
            raise ValueError(f"OpenEXR: only scanline images are supported: {path}")
        lpb = _LINES_PER_BLOCK[comp]
        W, H = x1 - x0 + 1, y1 - y0 + 1
        n_chunks = (struct.unpack("<i", hdr["chunkCount"][1])[0] if "chunkCount" in hdr
                    else (H + lpb - 1) // lpb)
        offsets = np.frombuffer(data, dtype="<u8", count=n_chunks, offset=p)
        p += 8 * n_chunks
        parts.append((hdr, comp, lpb, W, H, x0, y0, offsets))

    out: dict[str, np.ndarray] = {}
    for hdr, comp, lpb, W, H, x0, y0, offsets in parts:
        channels = _exr_channels(hdr["channels"][1])
        arrays = {name: np.zeros((H, W), np.float32) for name, _ in channels}
        for off in offsets:
            q = int(off) + (4 if multipart else 0)
            y, size = struct.unpack_from("<ii", data, q)
            q += 8
            chunk = data[q:q + size]
            rows = min(lpb, y0 + H - y)
            expected = rows * W * sum(_PIXEL_DTYPES[t].itemsize for _, t in channels)
            if size == expected or comp == 0:
                raw = chunk
            elif comp in (2, 3):
                raw = _undo_predictor_and_interleave(zlib.decompress(chunk))
            else:
                raw = _undo_predictor_and_interleave(_rle_decompress(chunk, expected))
            types = {t for _, t in channels}
            if len(types) == 1:                 # one pixel type: (rows, channels, W) in one view
                block = np.frombuffer(raw, dtype=_PIXEL_DTYPES[types.pop()], count=rows * len(channels) * W)
                block = block.reshape(rows, len(channels), W)
                for k, (name, _) in enumerate(channels):
                    arrays[name][y - y0:y - y0 + rows] = block[:, k]
                continue
            pos = 0
            for r in range(rows):
                for name, t in channels:
                    dt = _PIXEL_DTYPES[t]
                    arrays[name][y - y0 + r] = np.frombuffer(raw, dtype=dt, count=W, offset=pos)
                    pos += W * dt.itemsize
        out.update(arrays)
    return out


_COMPRESSIONS = {"NONE": 0, "RLE": 1, "ZIPS": 2, "ZIP": 3}


def _predictor_and_interleave(raw: bytes) -> bytes:
    t = np.frombuffer(raw, dtype=np.uint8)
    inter = np.concatenate([t[0::2], t[1::2]]).astype(np.int64)
    d = inter.copy()
    d[1:] = (inter[1:] - inter[:-1] + 128) & 0xFF
    return d.astype(np.uint8).tobytes()


def _rle_compress(buf: bytes) -> bytes:
    out = bytearray()
    i, n = 0, len(buf)
    while i < n:
        j = i + 1
        while j < n and j - i < 128 and buf[j] == buf[i]:
            j += 1
        if j - i >= 3:
            out += struct.pack("<b", j - i - 1) + buf[i:i + 1]
            i = j
            continue
        j = i
        while j < n and j - i < 127 and not (j + 2 < n and buf[j] == buf[j + 1] == buf[j + 2]):
            j += 1
        out += struct.pack("<b", -(j - i)) + buf[i:j]
        i = j
    return bytes(out)


def write_exr(path: str | Path, channels: dict[str, np.ndarray], pixel_type: Literal["FLOAT", "HALF"] = "FLOAT",
              compression: Literal["NONE", "RLE", "ZIPS", "ZIP"] = "ZIP") -> None:
    """Write (H, W) arrays as a single-part scanline OpenEXR file (channels sorted by name, as the format wants).
    The OpenCV 5.1 wheel has no OpenEXR codec: this writer and `read_exr` replace it."""
    names = sorted(channels)
    arrays = [np.asarray(channels[n]) for n in names]
    H, W = arrays[0].shape
    pt = {"FLOAT": 2, "HALF": 1}[pixel_type]
    dt = _PIXEL_DTYPES[pt]
    comp = _COMPRESSIONS[compression]
    lpb = _LINES_PER_BLOCK[comp]

    def attr(name: str, typ: str, value: bytes) -> bytes:
        return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(value)) + value

    chlist = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", pt, 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<4i", 0, 0, W - 1, H - 1)
    header = (attr("channels", "chlist", chlist) + attr("compression", "compression", bytes([comp]))
              + attr("dataWindow", "box2i", box) + attr("displayWindow", "box2i", box)
              + attr("lineOrder", "lineOrder", b"\0") + attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
              + attr("screenWindowCenter", "v2f", struct.pack("<2f", 0.0, 0.0))
              + attr("screenWindowWidth", "float", struct.pack("<f", 1.0)) + b"\0")
    chunks = []
    for y in range(0, H, lpb):
        rows = range(y, min(H, y + lpb))
        raw = b"".join(np.ascontiguousarray(a[r], dtype=dt).tobytes() for r in rows for a in arrays)
        if comp in (2, 3):
            data = zlib.compress(_predictor_and_interleave(raw))
        elif comp == 1:
            data = _rle_compress(_predictor_and_interleave(raw))
        else:
            data = raw
        if len(data) >= len(raw):
            data = raw
        chunks.append(struct.pack("<ii", y, len(data)) + data)
    start = 8 + len(header) + 8 * len(chunks)
    offsets, pos = [], start
    for c in chunks:
        offsets.append(pos)
        pos += len(c)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<ii", _EXR_MAGIC, 2) + header + np.asarray(offsets, "<u8").tobytes()
                     + b"".join(chunks))


def read_position_exr(path: str | Path) -> np.ndarray:
    """Position pass (H, W, 3) float32 from an EXR written by `vs_blender` (channels X/Y/Z, possibly prefixed,
    or R/G/B)."""
    ch = read_exr(path)
    for names in (("X", "Y", "Z"), ("R", "G", "B")):
        found = []
        for n in names:
            key = n if n in ch else next((k for k in ch if k.endswith("." + n) and "Position" in k), None)
            found.append(key)
        if all(found):
            return np.stack([ch[k] for k in found], axis=-1)
    raise ValueError(f"No position channels in {path}: {sorted(ch)}")


# ---------------------------------------------------------------------------
# Process guard: stop OUR process and the processes it started, never anything else
# ---------------------------------------------------------------------------

class _ProcessGuard:
    """Ties a Popen we started to a kill switch covering it and its own descendants.

    Windows: a Job Object (the process is assigned right after start; `TerminateJobObject` stops exactly the
    processes of that job, and closing the job handle with KILL_ON_JOB_CLOSE stops them if this Python dies).
    POSIX: the process is started in its own session; its process group is killed. Fallback: `Popen.kill()`.
    No process is ever looked up by name.
    """

    def __init__(self) -> None:
        self._job = None

    @staticmethod
    def popen_kwargs() -> dict[str, Any]:
        if sys.platform == "win32":
            return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        return {"start_new_session": True}

    def attach(self, proc: subprocess.Popen) -> None:
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.OpenProcess.restype = wintypes.HANDLE
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return

            class _Basic(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class _Io(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

            class _Extended(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", _Io),
                            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

            info = _Extended()
            info.BasicLimitInformation.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
            handle = k32.OpenProcess(0x0001 | 0x0100, False, proc.pid)   # PROCESS_TERMINATE | SET_QUOTA
            ok = bool(handle) and k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(handle))
            if handle:
                k32.CloseHandle(wintypes.HANDLE(handle))
            if ok:
                self._job = (k32, job)
            else:
                k32.CloseHandle(wintypes.HANDLE(job))
        except (OSError, AttributeError, ValueError):
            self._job = None

    def kill(self, proc: subprocess.Popen) -> None:
        if self._job is not None:
            k32, job = self._job
            from ctypes import wintypes
            k32.TerminateJobObject(wintypes.HANDLE(job), 1)
        elif sys.platform != "win32":
            import signal
            try:
                os.killpg(proc.pid, signal.SIGKILL)      # the session / group created for this process only
            except (ProcessLookupError, PermissionError):
                pass
        if proc.poll() is None:
            proc.kill()

    def close(self) -> None:
        if self._job is not None:
            k32, job = self._job
            from ctypes import wintypes
            k32.CloseHandle(wintypes.HANDLE(job))
            self._job = None


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def find_blender(cfg: Config) -> Optional[str]:
    """Path of the Blender executable of `render.blender.executable` (absolute path or a name on PATH), else None."""
    exe = str(cfg.render.blender.executable or "")
    if not exe:
        return None
    p = Path(exe)
    if p.is_absolute() or len(p.parts) > 1:
        return str(p) if p.exists() else None
    return shutil.which(exe)


def _pose_key(camera: CameraModel, pose: TVPose, margin_px: int) -> tuple:
    return (tuple(np.round(pose.rvec, 12)), tuple(np.round(pose.tvec, 12)), camera.width, camera.height,
            tuple(np.ravel(camera.K)), tuple(camera.dist), int(margin_px))


class BlenderEngine:
    """Blender renders of the extended window (see the module docstring).

    `command`: command prefix replacing `[blender executable]` (tests run a stand-in this way);
    `on_progress(done, total)`: called from the log thread for each rendered frame;
    `preset`: preset used by `render()` (RenderEngine protocol).
    """

    def __init__(self, cfg: Config, *, command: Optional[Sequence[str]] = None,
                 on_progress: Optional[Callable[[int, int], None]] = None, preset: str = "draft"):
        self.cfg = cfg
        self.command = list(command) if command is not None else None
        self.on_progress = on_progress
        self.preset = preset
        self.last_progress: tuple[int, int] = (0, 0)
        self._cache: dict[tuple, SequenceResult] = {}
        self._lock = threading.Lock()
        self._cancel = threading.Event()   # `cancel()`: the running job stops (our own process only)
        self._jobs = 0                     # Blender jobs running (in any thread)
        self._idle = threading.Condition()

    # -- cancellation -------------------------------------------------------------

    def cancel(self) -> None:
        """Stop the running Blender job (and refuse new ones until `reset_cancel`). Thread-safe."""
        self._cancel.set()

    def reset_cancel(self) -> None:
        self._cancel.clear()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def busy(self) -> bool:
        with self._idle:
            return self._jobs > 0

    def wait_idle(self, timeout_s: float) -> bool:
        """Wait until no Blender job of this engine runs (True), at most `timeout_s` (False)."""
        with self._idle:
            return self._idle.wait_for(lambda: self._jobs == 0, timeout=timeout_s)

    # -- executable and scenes ------------------------------------------------

    def available(self) -> bool:
        return self.command is not None or find_blender(self.cfg) is not None

    def _command(self) -> list[str]:
        if self.command is not None:
            return list(self.command)
        exe = find_blender(self.cfg)
        if exe is None:
            raise BlenderError(TEXT_NOT_FOUND, path=self.cfg.render.blender.executable)
        return [exe]

    def scene_folder(self, scene_id: str) -> Path:
        return project_path(self.cfg, self.cfg.scenes.folder) / scene_id

    def scene_section(self, scene_id: str) -> dict[str, Any]:
        """The "blender" section of `scene.json` (BlenderSection of web/src/shared/scene-types.ts)."""
        path = self.scene_folder(scene_id) / "scene.json"
        if not path.exists():
            raise BlenderError(TEXT_SCENE_NOT_FOUND, scene=scene_id)
        scene = json.loads(path.read_text(encoding="utf-8"))
        section = scene.get("blender")
        if not section:
            raise BlenderError(TEXT_NO_SECTION, scene=scene_id)
        return section

    @staticmethod
    def _has_inline(section: dict[str, Any]) -> bool:
        return bool(section.get("test_points") or section.get("test_planes"))

    def ensure_blend(self, scene_id: str, log_folder: Optional[Path] = None) -> Optional[Path]:
        """Path of the scene's .blend, built first when missing and `build` is set. None for an inline test scene
        without a .blend (rendered from an empty scene)."""
        section = self.scene_section(scene_id)
        folder = self.scene_folder(scene_id)
        blend = folder / section["blend"] if section.get("blend") else None
        if blend is not None and blend.exists():
            return blend
        if section.get("build"):
            if blend is None:
                blend = folder / "scene.blend"
            # Logs hold absolute paths: never in the (committed) scene folder.
            log_dir = (Path(log_folder) if log_folder is not None else
                       project_path(self.cfg, self.cfg.animation.backdrops_folder) / scene_id / "build")
            log_dir.mkdir(parents=True, exist_ok=True)
            job = {"mode": "build", "build_script": str(folder / section["build"]), "blend": str(blend),
                   "scene_folder": str(folder), "result_path": str(log_dir / "build_result.json"),
                   # read by the toolkit's scene_io.load_build_args (rig geometry, seam band, thresholds)
                   "config": self.cfg.model_dump(mode="json")}
            log = log_dir / "blender_build.log"
            try:
                self.run_job(job, log_dir / "build_job.json", log)
            except BlenderError as e:
                if e.text == TEXT_TIMEOUT:
                    raise
                raise BlenderError(TEXT_BUILD_FAILED, scene=scene_id, log=str(log)) from e
            if not blend.exists():
                raise BlenderError(TEXT_BUILD_FAILED, scene=scene_id, log=str(log))
            return blend
        if self._has_inline(section):
            return None
        raise BlenderError(TEXT_NO_BLEND, scene=scene_id)

    # -- process ----------------------------------------------------------------

    def run_job(self, job: dict[str, Any], job_path: Path, log_path: Path, blend: Optional[Path] = None,
                timeout_s: Optional[float] = None) -> dict[str, Any]:
        """Write `job` to `job_path`, run Blender on it (log streamed to `log_path`), return the result JSON
        (`job["result_path"]`, {} when absent). Raises BlenderError on failure or timeout (only our own process
        is stopped)."""
        if self._cancel.is_set():
            raise BlenderError(TEXT_CANCELLED)
        with self._idle:
            self._jobs += 1
        try:
            return self._run_job(job, job_path, log_path, blend, timeout_s)
        finally:
            with self._idle:
                self._jobs -= 1
                self._idle.notify_all()

    def _run_job(self, job: dict[str, Any], job_path: Path, log_path: Path, blend: Optional[Path],
                 timeout_s: Optional[float]) -> dict[str, Any]:
        job_path = Path(job_path)
        job_path.parent.mkdir(parents=True, exist_ok=True)
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
        cmd = self._command() + ["-b", "--factory-startup"]
        if blend is not None:
            cmd.append(str(blend))
        cmd += ["--python-exit-code", "1", "--python", str(JOB_SCRIPT), "--", str(job_path)]
        timeout = float(timeout_s if timeout_s is not None else self.cfg.render.blender.timeout_s)
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as log:
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            guard = _ProcessGuard()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    text=True, encoding="utf-8", errors="replace",
                                    cwd=str(project_path(self.cfg, ".")), **guard.popen_kwargs())
            guard.attach(proc)
            self._last_output = time.monotonic()
            reader = threading.Thread(target=self._pump, args=(proc, log), daemon=True)
            reader.start()
            cancelled = False
            try:
                # `timeout` is a time WITHOUT any output (a hung Blender), not a cap on the whole job: a 250-frame
                # Cycles loop takes hours but prints for every sample and frame. `cancel()` stops it at once.
                while True:
                    try:
                        code = proc.wait(timeout=_WAIT_STEP_S)
                        break
                    except subprocess.TimeoutExpired:
                        if self._cancel.is_set():
                            cancelled = True
                            raise
                        if time.monotonic() - self._last_output > timeout:
                            raise
            except subprocess.TimeoutExpired:
                guard.kill(proc)                 # our own process (and what it started) only
                try:
                    proc.wait(timeout=_KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    pass
                reader.join(timeout=_KILL_WAIT_S)
                if cancelled:
                    log.write(f"\n[virtual studio] cancelled: process {proc.pid} killed\n")
                    raise BlenderError(TEXT_CANCELLED)
                log.write(f"\n[virtual studio] no output for {timeout:g} s: process {proc.pid} killed\n")
                raise BlenderError(TEXT_TIMEOUT, seconds=f"{timeout:g}")
            finally:
                guard.close()
            reader.join(timeout=_KILL_WAIT_S)
        if code != 0:
            raise BlenderError(TEXT_FAILED, code=code, log=str(log_path))
        result_path = job.get("result_path")
        if result_path and Path(result_path).exists():
            return json.loads(Path(result_path).read_text(encoding="utf-8"))
        return {}

    def _pump(self, proc: subprocess.Popen, log) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self._last_output = time.monotonic()
            log.write(line)
            log.flush()
            if line.startswith(PROGRESS_PREFIX):
                try:
                    info = json.loads(line[len(PROGRESS_PREFIX):].strip())
                    self.last_progress = (int(info["done"]), int(info["total"]))
                    if self.on_progress is not None:
                        self.on_progress(*self.last_progress)
                except (ValueError, KeyError, TypeError):
                    pass

    # -- renders ------------------------------------------------------------------

    def _preset(self, preset: str) -> dict[str, Any]:
        presets = self.cfg.render.blender.presets
        if preset not in presets:
            raise BlenderError(TEXT_UNKNOWN_PRESET, preset=preset)
        return dict(presets[preset])

    def default_margin_px(self, camera: CameraModel, pose: TVPose) -> int:
        """Guard band of the window: `render.tv_guard_sigmas` × the largest added blur (TV pixels)."""
        from studio.geometry.optics import blur_model
        return blur_model(self.cfg, camera, pose).tv_margin_px()

    def renders_root(self, scene_id: str) -> Path:
        return project_path(self.cfg, self.cfg.animation.backdrops_folder) / scene_id / "renders"

    def check_disk_space(self, folder: Path, frames: int, size: tuple[int, int]) -> int:
        """Raise BlenderError (translated) when the disk of `folder` cannot hold `frames` window frames of `size`
        (estimate RENDER_BYTES_PER_PIXEL x pixels x DISK_MARGIN). Returns the estimate in bytes."""
        need = int(frames * size[0] * size[1] * RENDER_BYTES_PER_PIXEL)
        probe = Path(folder)
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free
        except OSError:
            return need
        if free < need * DISK_MARGIN:
            gb = 1024 ** 3
            raise BlenderError(TEXT_DISK_FULL, need=f"{need * DISK_MARGIN / gb:.1f}", free=f"{free / gb:.1f}",
                               folder=str(probe), renders=str(Path(folder).parent))
        return need

    def prune_renders(self, scene_id: str, keep: Optional[int] = None,
                      protect: Iterable[str | Path] = ()) -> list[Path]:
        """Delete the oldest window renders of a scene: keep the `keep` most recent (`animation.keep_renders`;
        0 = keep everything), those referenced by a prepared backdrop (plates_meta.json) and `protect`. Only
        folders written by this engine (`RENDER_FOLDER_RE`) inside `<backdrops>/<scene>/renders` are touched.
        Returns the deleted folders."""
        keep = int(self.cfg.animation.keep_renders if keep is None else keep)
        root = self.renders_root(scene_id)
        if keep <= 0 or not root.is_dir():
            return []
        keep_set = {Path(p).resolve() for p in protect}
        scene_root = root.parent
        for meta_path in scene_root.glob("*/plates_meta.json"):
            try:
                folder = (json.loads(meta_path.read_text(encoding="utf-8")).get("render") or {}).get("folder")
            except (OSError, ValueError):
                continue
            if folder:
                keep_set.add(Path(folder).resolve())
        ours = sorted((d for d in root.iterdir() if d.is_dir() and RENDER_FOLDER_RE.fullmatch(d.name)),
                      key=lambda d: d.name, reverse=True)
        deleted = []
        for d in ours[keep:]:
            r = d.resolve()
            if r in keep_set or not r.is_relative_to(root.resolve()):
                continue
            shutil.rmtree(r, ignore_errors=True)
            deleted.append(d)
        return deleted

    def _out_folder(self, scene_id: str, preset: str) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        return project_path(self.cfg, self.cfg.animation.backdrops_folder) / scene_id / "renders" / f"{stamp}-{preset}"

    def render_window_sequence(self, scene_id: str, camera: CameraModel, pose: TVPose,
                               frames: Optional[Iterable[int]] = None, preset: str = "draft",
                               relight: Optional[RelightParams] = None, out_folder: Optional[str | Path] = None, *,
                               margin_px: Optional[int] = None, scale: Optional[float] = None,
                               timeout_s: Optional[float] = None) -> SequenceResult:
        """Render the extended window of `scene_id` from the camera centre of `pose`, one image per frame.

        `frames`: loop indices (default: the whole loop, `blender.loop_frames`); `preset`: key of
        `render.blender.presets`; `margin_px`: window guard band (default `default_margin_px`); `scale`: overrides
        the preset scale (the window mapping stays exact at any scale)."""
        section = self.scene_section(scene_id)
        p = self._preset(preset)
        if scale is not None:
            p["scale"] = float(scale)
        m = self.default_margin_px(camera, pose) if margin_px is None else int(margin_px)
        geometry = win.window_geometry(camera, pose, self.cfg, m)
        size = win.render_size(geometry, float(p.get("scale", 1.0)))
        loop = int(section.get("loop_frames", 1) or 1)
        idx = [int(f) for f in (frames if frames is not None else range(loop))]
        folder = Path(out_folder) if out_folder is not None else self._out_folder(scene_id, preset)
        self.check_disk_space(folder, len(idx), size)
        folder.mkdir(parents=True, exist_ok=True)
        for i in idx:                    # a reused folder must not pass the output check with old frames
            for stale in (folder / f"frame_{i:05d}.png", folder / f"frame_{i:05d}_position.exr"):
                stale.unlink(missing_ok=True)
        (folder / "result.json").unlink(missing_ok=True)
        blend = self.ensure_blend(scene_id, folder)
        tv = self.cfg.hardware.tv
        inline = {k: section[k] for k in ("test_points", "test_planes", "world") if k in section}
        job = {
            "mode": "render",
            "scene_id": scene_id,
            "scene_folder": str(self.scene_folder(scene_id)),
            "window": geometry.model_dump(),
            "render_size": list(size),
            "eye_tv": pose.camera_center_tv().tolist(),
            "tv": {"resolution_px": list(tv.resolution_px), "active_area_m": list(tv.active_area_m)},
            "clip": [CLIP_START_M, CLIP_END_FACTOR * self.cfg.render.infinite_depth_m],
            "frames": idx,
            "preset": p,
            "device": self.cfg.render.blender.device,
            "relight": relight.model_dump() if relight is not None else None,
            "relight_section": section.get("relight") or {},
            "clear_scene": blend is None,
            "inline": inline,
            "output_folder": str(folder),
            "result_path": str(folder / "result.json"),
        }
        log = folder / "blender.log"
        t0 = time.monotonic()
        if timeout_s is None and p.get("timeout_s") is not None:
            timeout_s = float(p["timeout_s"])   # inactivity timeout of the preset (short for draft / preview)
        self.run_job(job, folder / "job.json", log, blend=blend, timeout_s=timeout_s)
        seconds = time.monotonic() - t0
        colors, positions = [], []
        for i in idx:
            c, q = folder / f"frame_{i:05d}.png", folder / f"frame_{i:05d}_position.exr"
            if not c.exists() or not q.exists():
                raise BlenderError(TEXT_MISSING_OUTPUT, index=i, log=str(log))
            colors.append(str(c))
            positions.append(str(q))
        result = SequenceResult(scene_id=scene_id, folder=str(folder), window=geometry, frames=len(idx),
                                fps=float(section.get("fps", self.cfg.hardware.camera.fps)), color_paths=colors,
                                position_paths=positions, pose=pose, relight=relight, preset=preset,
                                render_seconds=seconds)
        (folder / "sequence.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        if out_folder is None:
            try:
                self.prune_renders(scene_id, protect=[folder])
            except OSError as exc:   # never fail a finished render on the clean-up
                warnings.warn(f"Old renders of {scene_id} not cleaned up: {exc}", RuntimeWarning, stacklevel=2)
        return result

    @staticmethod
    def load_window_frame(result: SequenceResult, index: int) -> tuple[np.ndarray, np.ndarray]:
        """(rgb float32 encoded sRGB (h, w, 3), position float32 (h, w, 3), Blender world axes) of frame `index`
        (position in the sequence)."""
        def resolve(p: str) -> Path:
            q = Path(p)
            return q if q.is_absolute() else Path(result.folder) / q
        rgb = to_float(read_image(resolve(result.color_paths[index])))
        pos = read_position_exr(resolve(result.position_paths[index]))
        if pos.shape[:2] != rgb.shape[:2]:
            raise ValueError(f"Position pass {pos.shape[:2]} and colour {rgb.shape[:2]} sizes differ")
        return rgb, pos

    def window_result(self, scene_id: str, camera: CameraModel, pose: TVPose, margin_px: int = 0,
                      preset: Optional[str] = None) -> SequenceResult:
        """Frame 0 of the window (cached for the same scene, camera, pose and margin)."""
        m = max(int(margin_px), self.default_margin_px(camera, pose))
        key = (scene_id, preset or self.preset) + _pose_key(camera, pose, m)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None and all(Path(p).exists() for p in cached.color_paths + cached.position_paths):
            return cached
        result = self.render_window_sequence(scene_id, camera, pose, frames=[0], preset=preset or self.preset,
                                             margin_px=m)
        with self._lock:
            self._cache.clear()
            self._cache[key] = result
        return result

    def render_sync(self, scene_id: str, view: View, camera: CameraModel, pose: TVPose,
                    margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
        result = self.window_result(scene_id, camera, pose, margin_px)
        rgb_w, pos_w = self.load_window_frame(result, 0)
        depth_w = win.depth_from_position(pos_w, pose, self.cfg)
        g = result.window
        if view == "tv":
            return (win.tv_image_from_window(rgb_w, g, self.cfg, margin_px),
                    win.tv_depth_from_window(depth_w, g, self.cfg, margin_px))
        if view == "camera":
            return (win.camera_view_from_window(rgb_w, g, camera, pose, self.cfg),
                    win.camera_depth_from_window(depth_w, g, camera, pose, self.cfg))
        raise ValueError(f"Unknown view: {view!r}")

    async def render(self, scene_id: str, view: View, camera: CameraModel, pose: TVPose,
                     margin_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """RenderEngine protocol: (rgb float32 encoded sRGB, depth float32 camera z) of frame 0 in `view`
        (TV view with a `margin_px` guard band, or pinhole camera view)."""
        return await asyncio.to_thread(self.render_sync, scene_id, view, camera, pose, margin_px)
