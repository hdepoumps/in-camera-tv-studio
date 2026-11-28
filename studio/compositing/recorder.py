"""Recorder of the final video (composed RGB uint8 frames).

ffmpeg subprocess: rawvideo rgb24 on stdin → `cfg.recording.codec` (crf, preset), yuv420p, RGB → YUV conversion
with the BT.709 matrix in limited range, BT.709 tags (primaries, transfer, matrix).

Crash safety: the take is written directly in the destination folder as a FRAGMENTED MP4 `<name>.recording.mp4`
(a fragment per keyframe, `recording.keyframe_interval_s`): if Python, ffmpeg or the PC stops, what was recorded
up to the last fragment stays readable. A clean `close()` remuxes it (no re-encoding) into `<name>.mp4` with the
index at the start (`+faststart`), adds the audio track when there is one, and removes the intermediate files.
Nothing is written to the temporary folder.

Constant frame rate on the wall clock: `write(image, t)` places each frame at its timestamp `t` (seconds, the
source clock): a frame that arrives late after a gap is preceded by copies of the previous one (at most
`recording.max_gap_fill_s`), a frame that arrives too early for its slot is dropped. The file therefore lasts as
long as the take, whatever the delivered rate, and the audio stays in sync. `duplicated`, `dropped` and
`lost_s` count these corrections.

Optional audio (`cfg.recording.audio.enabled`): sounddevice capture ON THE MAIN PC into `<name>.audio.wav`, muxed
as AAC at `close()`. The picture arrives `recording.audio.offset_s` after the moment it shows (camera, laptop,
network): the audio is shifted by that much, measured from the arrival of the first frame.
Fallback: cv2.VideoWriter (mp4v, no BT.709 tags, no audio, not crash-safe) when ffmpeg cannot be found.
Problems the presenter should know about are listed in `notices` (English `Instruction`s, translated at display).
"""
from __future__ import annotations

import logging
import math
import queue
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from studio.contracts import Config, Frame, Instruction

log = logging.getLogger(__name__)

MSG_NO_FFMPEG = "ffmpeg not found: recording with OpenCV (no colour tags, no audio)"
MSG_AUDIO_OFF = "Audio recording unavailable: {reason}"
MSG_AUDIO_MUX_FAILED = "Could not add the audio track: the video was saved without sound"
MSG_FINALISE_FAILED = ("The video could not be finalised: the recording is kept as {file} (readable, without the "
                       "index at the start)")

PART_SUFFIX = ".recording"   # <name>.recording.mp4 while recording
AUDIO_SUFFIX = ".audio"      # <name>.audio.wav while recording


class _AudioCapture:
    """Microphone capture (sounddevice) into a 16-bit WAV, written by a worker thread.

    `started_at`: monotonic time of the first audio buffer (the start of the WAV)."""

    def __init__(self, path: Path, cfg: Config):
        import sounddevice as sd  # optional dependency

        a = cfg.recording.audio
        info = sd.query_devices(a.device, "input")
        self.channels = max(1, min(2, int(info["max_input_channels"])))
        self.rate = int(a.sample_rate_hz)
        self.started_at: Optional[float] = None
        self._queue: queue.Queue = queue.Queue()
        self._wav = wave.open(str(path), "wb")
        self._wav.setnchannels(self.channels)
        self._wav.setsampwidth(2)
        self._wav.setframerate(self.rate)
        self._running = True
        self._thread = threading.Thread(target=self._write, daemon=True)
        self._thread.start()
        self._stream = sd.InputStream(samplerate=self.rate, channels=self.channels, dtype="int16",
                                      device=a.device, callback=self._callback)
        self._stream.start()

    def _callback(self, data, frames, _time, _status):
        if self.started_at is None:
            self.started_at = time.monotonic() - frames / float(self.rate)
        self._queue.put(bytes(data))

    def _write(self):
        while self._running or not self._queue.empty():
            try:
                self._wav.writeframes(self._queue.get(timeout=0.1))
            except queue.Empty:
                pass

    def close(self):
        self._stream.stop()
        self._stream.close()
        self._running = False
        self._thread.join()
        self._wav.close()


def audio_alignment(audio_start: float, first_frame_arrival: float, offset_s: float) -> float:
    """Seconds to CUT from the start of the audio (negative: silence to add) so that it lines up with the video.

    The first frame arrived at `first_frame_arrival` but shows the moment `first_frame_arrival − offset_s`; the
    WAV starts at `audio_start` (same monotonic clock)."""
    return (first_frame_arrival - offset_s) - audio_start


class Recorder:
    def __init__(self, path: str | Path, width: int, height: int, fps: float, cfg: Config, *,
                 ffmpeg: Optional[str] = None, force_opencv: bool = False):
        """`ffmpeg`: executable path (default `shutil.which("ffmpeg")`); `force_opencv`: use the fallback."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.cfg = cfg
        self.frame_count = 0
        self.duplicated = 0          # copies written to fill gaps of the stream (constant frame rate)
        self.dropped = 0             # frames that arrived too early for their slot
        self.lost_s = 0.0            # gap time beyond recording.max_gap_fill_s (not filled)
        self.notices: list[Instruction] = []
        self._closed = False
        self._t0: Optional[float] = None
        self._first_arrival: Optional[float] = None
        self._offset_frames = 0      # slots lost in unfilled gaps (the timeline restarts after them)
        self._last: Optional[bytes] = None
        self._audio: Optional[_AudioCapture] = None
        self._wav: Optional[Path] = None
        self._proc: Optional[subprocess.Popen] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._ffmpeg_log = None
        self.ffmpeg = None if force_opencv else (ffmpeg or shutil.which("ffmpeg"))
        self.part_path = self.path.with_name(self.path.stem + PART_SUFFIX + self.path.suffix)
        self._log_path = self.path.with_name(self.path.stem + ".ffmpeg.log")

        if cfg.recording.audio.enabled:
            if self.ffmpeg is None:
                self.notices.append(Instruction(text=MSG_AUDIO_OFF, level="alert", params={"reason": "ffmpeg"}))
            else:
                try:
                    self._wav = self.path.with_name(self.path.stem + AUDIO_SUFFIX + ".wav")
                    self._audio = _AudioCapture(self._wav, cfg)
                except Exception as ex:  # noqa: BLE001 - sounddevice missing or device unavailable
                    log.warning("Audio disabled: %s", ex)
                    self.notices.append(Instruction(text=MSG_AUDIO_OFF, level="alert", params={"reason": str(ex)}))
                    self._audio = None
                    if self._wav is not None and self._wav.exists():
                        self._wav.unlink()
                    self._wav = None

        if self.ffmpeg:
            rec = cfg.recording
            if self.width % 2 or self.height % 2:
                raise ValueError("yuv420p needs an even width and height")
            gop = max(1, int(round(rec.keyframe_interval_s * self.fps)))
            cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}",
                   "-r", f"{self.fps:g}", "-i", "-",
                   "-vf", ("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                           "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"),
                   "-c:v", rec.codec, "-crf", str(rec.crf), "-preset", rec.preset, "-pix_fmt", "yuv420p",
                   "-g", str(gop),
                   "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                   "-color_range", "tv", "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                   "-flush_packets", "1", "-f", "mp4", str(self.part_path)]
            self._ffmpeg_log = open(self._log_path, "wb")
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                          stderr=self._ffmpeg_log)
        else:
            log.warning("ffmpeg not found: falling back to cv2.VideoWriter (mp4v, no BT.709 tags, no audio)")
            self.notices.append(Instruction(text=MSG_NO_FFMPEG, level="alert"))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (self.width, self.height))
            if not self._writer.isOpened():
                raise IOError(f"cv2.VideoWriter cannot write {self.path}")

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps

    def _write_raw(self, data: bytes, image: Optional[np.ndarray] = None) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.write(data)
            except (BrokenPipeError, OSError) as ex:
                raise IOError(f"ffmpeg stopped: {self._read_log()}") from ex
        else:
            if image is None:
                image = np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3)
            self._writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        self.frame_count += 1

    def write(self, img: np.ndarray | Frame, t: Optional[float] = None) -> None:
        """Append an RGB uint8 (height, width, 3) frame. `t` (seconds, the source clock; a `Frame` brings its own):
        the frame is placed at its time slot (constant frame rate, see the module docstring); without `t`, every
        frame takes the next slot."""
        if self._closed:
            raise RuntimeError("Recorder closed")
        if isinstance(img, Frame):
            t = img.t if t is None else t
            img = img.image
        if img.shape != (self.height, self.width, 3) or img.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 {self.height}x{self.width}x3 frame, got {img.dtype} {img.shape}")
        if self._first_arrival is None:
            self._first_arrival = time.monotonic()
        data = np.ascontiguousarray(img).tobytes()
        if t is not None:
            if self._t0 is None:
                self._t0 = float(t)
            slot = int(math.floor((float(t) - self._t0) * self.fps + 0.5)) - self._offset_frames
            if slot < self.frame_count:            # its slot is already filled (faster than the nominal rate)
                self.dropped += 1
                return
            gap = slot - self.frame_count
            if gap > 0 and self._last is not None:
                fill = min(gap, int(round(self.cfg.recording.max_gap_fill_s * self.fps)))
                for _ in range(fill):
                    self._write_raw(self._last)
                self.duplicated += fill
                if gap > fill:                     # long interruption: not filled, the timeline restarts
                    self.lost_s += (gap - fill) / self.fps
                    self._offset_frames += gap - fill
        self._write_raw(data, img)
        self._last = data

    def _read_log(self) -> str:
        try:
            return self._log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            return ""

    def _finalise(self) -> None:
        """Fragmented `<name>.recording.mp4` (+ WAV) → `<name>.mp4` with the index at the start (no re-encoding)."""
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(self.part_path)]
        with_audio = self._wav is not None and self._wav.exists() and self._wav.stat().st_size > 44
        if with_audio:
            started = self._audio.started_at if self._audio is not None else None
            cut = 0.0
            if started is not None and self._first_arrival is not None:
                cut = audio_alignment(started, self._first_arrival, self.cfg.recording.audio.offset_s)
            cmd += (["-ss", f"{cut:.3f}"] if cut >= 0 else ["-itsoffset", f"{-cut:.3f}"]) + ["-i", str(self._wav)]
            cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-t", f"{self.duration_s:.3f}"]
        else:
            cmd += ["-map", "0:v:0", "-c:v", "copy"]
        cmd += ["-movflags", "+faststart", str(self.path)]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and self.path.exists() and self.path.stat().st_size > 0:
            self.part_path.unlink(missing_ok=True)
            if self._wav is not None:
                self._wav.unlink(missing_ok=True)
            return
        err = res.stderr.decode(errors="replace")[-500:]
        if with_audio:   # try again without the audio track
            log.warning("Audio mux failed, video only: %s", err)
            self.notices.append(Instruction(text=MSG_AUDIO_MUX_FAILED, level="alert"))
            res = subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(self.part_path),
                                  "-map", "0:v:0", "-c:v", "copy", "-movflags", "+faststart", str(self.path)],
                                 capture_output=True)
            if res.returncode == 0 and self.path.exists() and self.path.stat().st_size > 0:
                self.part_path.unlink(missing_ok=True)
                return
            err = res.stderr.decode(errors="replace")[-500:]
        # the fragmented file is a valid MP4: it becomes the result
        log.warning("Remux failed, keeping the fragmented recording: %s", err)
        shutil.move(str(self.part_path), str(self.path))
        self.notices.append(Instruction(text=MSG_FINALISE_FAILED, level="alert", params={"file": str(self.path)}))

    def close(self) -> tuple[Path, float]:
        """Finish the file; returns (path, duration in seconds). Raises IOError when ffmpeg failed (the fragmented
        recording, if any, stays in the destination folder)."""
        if self._closed:
            return self.path, self.duration_s
        self._closed = True
        if self._audio is not None:
            self._audio.close()
        if self._proc is not None:
            self._proc.stdin.close()
            code = self._proc.wait()
            self._ffmpeg_log.close()
            if code != 0:
                raise IOError(f"ffmpeg failed ({code}): {self._read_log()}")
            self._finalise()
            self._log_path.unlink(missing_ok=True)
        elif self._writer is not None:
            self._writer.release()
        return self.path, self.duration_s

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
