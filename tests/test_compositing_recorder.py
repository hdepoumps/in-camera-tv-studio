"""Tests of the recorder (studio.compositing.recorder)."""
from __future__ import annotations

import json
import shutil
import subprocess
import time

import cv2
import numpy as np
import pytest

from studio.compositing import recorder as recorder_module
from studio.compositing.recorder import Recorder
from studio.config import load_config
from studio.i18n import tr

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def frames(n, H, W):
    out = []
    for i in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        img[..., 0] = (40 + 10 * i) % 256
        img[..., 1] = 128
        img[..., 2] = np.linspace(0, 255, W, dtype=np.uint8)[None, :]
        out.append(img)
    return out


@pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="ffmpeg / ffprobe not found")
def test_ffmpeg_mp4_is_readable(tmp_path):
    cfg = load_config(use_local=False, overrides={"recording": {"preset": "ultrafast", "audio": {"enabled": False}}})
    H, W = 192, 108
    path = tmp_path / "sub folder é" / "take.mp4"
    with Recorder(path, W, H, 25, cfg) as rec:
        for img in frames(10, H, W):
            rec.write(img)
    out, duration = rec.close()
    assert out == path and path.exists()
    assert duration == pytest.approx(10 / 25)
    assert rec.notices == []
    res = subprocess.run([FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,pix_fmt,codec_name,nb_read_frames,color_space,color_primaries,"
                          "color_transfer,color_range", "-of", "json", str(path)],
                         capture_output=True, check=True)
    stream = json.loads(res.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (W, H)
    assert int(stream["nb_read_frames"]) == 10
    assert stream["pix_fmt"] == "yuv420p" and stream["codec_name"] == "h264"
    assert stream["color_space"] == "bt709" and stream["color_primaries"] == "bt709"
    assert stream["color_transfer"] == "bt709" and stream["color_range"] == "tv"
    # Colours: decoding with the BT.709 matrix gives back the encoded values.
    dec = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-frames:v", "1",
                          "-vf", "scale=in_color_matrix=bt709:in_range=tv", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-"], capture_output=True, check=True).stdout
    img = np.frombuffer(dec, np.uint8).reshape(H, W, 3)
    assert abs(int(img[H // 2, W // 2, 1]) - 128) <= 4
    assert abs(int(img[H // 2, W // 2, 0]) - 40) <= 4


def test_opencv_fallback(tmp_path):
    cfg = load_config(use_local=False)
    H, W = 96, 64
    rec = Recorder(tmp_path / "fallback.mp4", W, H, 25, cfg, force_opencv=True)
    assert [n.text for n in rec.notices] == [recorder_module.MSG_NO_FFMPEG]
    for img in frames(10, H, W):
        rec.write(img)
    out, duration = rec.close()
    assert duration == pytest.approx(0.4)
    cap = cv2.VideoCapture(str(out))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 10


def test_invalid_frame_and_closed(tmp_path):
    cfg = load_config(use_local=False)
    rec = Recorder(tmp_path / "x.mp4", 64, 96, 25, cfg, force_opencv=True)
    with pytest.raises(ValueError):
        rec.write(np.zeros((96, 64, 3), np.float32))
    rec.close()
    with pytest.raises(RuntimeError):
        rec.write(np.zeros((96, 64, 3), np.uint8))


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not found")
def test_audio_unavailable_gives_a_notice(tmp_path, monkeypatch):
    """Audio enabled but the capture cannot start (sounddevice missing or no device): video only + notice."""
    class Broken:
        def __init__(self, *a, **k):
            raise OSError("no input device")

    monkeypatch.setattr(recorder_module, "_AudioCapture", Broken)
    cfg = load_config(use_local=False, overrides={"recording": {"preset": "ultrafast", "audio": {"enabled": True}}})
    rec = Recorder(tmp_path / "a.mp4", 64, 96, 25, cfg)
    rec.write(np.zeros((96, 64, 3), np.uint8))
    path, _ = rec.close()
    assert path.exists()
    assert rec.notices[0].text == recorder_module.MSG_AUDIO_OFF and rec.notices[0].params["reason"]


def test_notices_are_translated():
    for msg in (recorder_module.MSG_NO_FFMPEG, recorder_module.MSG_AUDIO_OFF, recorder_module.MSG_AUDIO_MUX_FAILED):
        assert tr(msg, "fr", reason="x") != msg.format(reason="x")
    assert "x" in tr(recorder_module.MSG_AUDIO_OFF, "fr", reason="x")


def _count_frames(path):
    res = subprocess.run([FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_frames", "-of", "json", str(path)], capture_output=True)
    if res.returncode != 0:
        return None
    streams = json.loads(res.stdout).get("streams") or []
    return int(streams[0]["nb_read_frames"]) if streams else None


@pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="ffmpeg / ffprobe not found")
def test_constant_frame_rate_on_the_frame_clock(tmp_path):
    """Frames delivered at 24 fps, with a 1 s gap, into a 25 fps file: the file lasts as long as the take."""
    cfg = load_config(use_local=False, overrides={"recording": {"preset": "ultrafast", "audio": {"enabled": False}}})
    H, W = 96, 64
    rec = Recorder(tmp_path / "cfr.mp4", W, H, 25, cfg)
    imgs = frames(48, H, W)
    ts = [i / 24 for i in range(24)] + [2.0 + i / 24 for i in range(24)]   # 1 s of stream lost in between
    for img, t in zip(imgs, ts):
        rec.write(img, t)
    path, duration = rec.close()
    take = ts[-1] - ts[0] + 1 / 25
    assert duration == pytest.approx(take, abs=1.5 / 25)
    assert rec.duplicated >= 24 and rec.dropped == 0
    assert _count_frames(path) == rec.frame_count
    assert not rec.part_path.exists() and not list(tmp_path.glob("*.log"))


def test_frames_faster_than_the_rate_are_dropped(tmp_path):
    cfg = load_config(use_local=False)
    rec = Recorder(tmp_path / "fast.mp4", 64, 96, 25, cfg, force_opencv=True)
    for i, img in enumerate(frames(30, 96, 64)):
        rec.write(img, i / 30)                    # a 30 fps source into a 25 fps file
    rec.close()
    assert rec.dropped >= 4 and rec.frame_count == pytest.approx(25, abs=1)


@pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="ffmpeg / ffprobe not found")
def test_a_crash_keeps_what_was_recorded(tmp_path):
    """ffmpeg killed in the middle of a take (power cut, crash): the fragmented file in the destination folder stays
    readable. Before: a plain MP4 in %TEMP% had no moov atom and nothing could be read."""
    cfg = load_config(use_local=False, overrides={"recording": {"preset": "ultrafast", "keyframe_interval_s": 1.0,
                                                                "audio": {"enabled": False}}})
    H, W = 96, 64
    rec = Recorder(tmp_path / "crash.mp4", W, H, 25, cfg)
    assert rec.part_path.parent == tmp_path
    for img in frames(150, H, W):
        rec.write(img)
    rec._proc.stdin.flush()
    time.sleep(1.0)
    rec._proc.kill()
    rec._proc.wait()
    n = _count_frames(rec.part_path)
    assert n is not None and n >= 25, n


def test_audio_alignment():
    # audio started 0.5 s before the first frame arrived; the picture is 0.25 s late: cut 0.25 s of audio
    assert recorder_module.audio_alignment(10.0, 10.5, 0.25) == pytest.approx(0.25)
    # the first frame shows a moment before the audio started: silence must be added (negative cut)
    assert recorder_module.audio_alignment(10.0, 10.1, 0.25) == pytest.approx(-0.15)
