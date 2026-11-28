"""Synchronisation between the displayed pattern and the filmed frames, through the identification code (§4)."""
from __future__ import annotations

import time
from typing import Callable, Literal, Optional

import numpy as np

from studio.contracts import Config, Frame, FrameSource, Instruction

CodeReader = Callable[[np.ndarray], Optional[int]]
TimeoutReason = Literal["not_seen", "unstable", "no_frames", "source_ended"]

# Presenter-facing messages (English keys, translated by studio.i18n at display time; French in locales/fr/capture.json).
TIMEOUT_MESSAGES: dict[str, str] = {
    "not_seen": "The camera did not see the pattern \"{name}\" (id {id}): check that it films the whole TV",
    "unstable": "The pattern \"{name}\" (id {id}) was seen but not long enough: check the camera stream",
    "no_frames": "No frame from the camera: check its connection",
    "source_ended": "The camera stream ended before the pattern \"{name}\" (id {id})",
}


# Upper bound of a wait in wall-clock time, as a multiple of the frame-clock timeout.
WALL_CLOCK_FACTOR = 3.0


class PatternTimeoutError(TimeoutError):
    """The pattern was not captured in time. `instruction` is a translatable message for the presenter."""

    def __init__(self, pattern_id: int, reason: TimeoutReason, detail: str) -> None:
        super().__init__(f"Pattern {pattern_id}: {reason.replace('_', ' ')} ({detail})")
        self.pattern_id = int(pattern_id)
        self.reason: TimeoutReason = reason
        # {name}: the caller replaces it with the pattern's display name
        self.instruction = Instruction(text=TIMEOUT_MESSAGES[reason], level="alert", step="calibration",
                                       params={"id": int(pattern_id), "name": str(int(pattern_id))})


def wait_for_pattern(source: FrameSource, pattern_id: int, cfg: Config, n_frames: Optional[int] = None,
                     timeout: Optional[float] = None, code_required: bool = True, *,
                     code_reader: Optional[CodeReader] = None, flush: bool = True) -> list[Frame]:
    """Read the source until pattern `pattern_id` is seen, wait for it to settle, return `n_frames` frames.

    - Start: first frame carrying code `pattern_id` (frame clock `Frame.t`).
    - Settle: frames earlier than start + `patterns.settle_time_s` are ignored.
    - Collection: `n_frames` (default `patterns.frames_per_pattern`) frames carrying that code; a frame whose code is
      unreadable is skipped; another code read after the start (late frame) restarts the wait.
    - `code_required=False` (black pattern, codes hard to read): the start is the disappearance of the previous code
      (unreadable code or `pattern_id`), and the frames kept are those showing no other code.
    - `PatternTimeoutError` (a `TimeoutError`) when the pattern is not collected within `timeout` (default
      `capture.max_latency_s` + settle time + duration of the frames), measured on the frame clock from the first
      frame read; also when no frame arrives during that time (wall clock) or when the source ended
      (`source.finished`). The frame clock is made robust: a step backwards or a jump longer than the timeout
      (source restarted, clock reset) counts as one frame period; and the wait never lasts longer than
      `WALL_CLOCK_FACTOR` × timeout of wall clock (simulated sources render slower than real time).
    - `flush`: when the source has a queue (`flush()`, e.g. `RelaySource`), the queued frames, older than the
      display, are dropped first; otherwise a `max_latency_s` backlog could exhaust the timeout.
    - `code_reader`: replaces `studio.patterns.codes.read_code` (tests, relay-side code results).
    """
    if code_reader is None:
        from studio.patterns.codes import read_code

        def code_reader(image: np.ndarray) -> Optional[int]:
            return read_code(image, cfg)

    n = int(cfg.patterns.frames_per_pattern if n_frames is None else n_frames)
    if n < 1:
        raise ValueError("n_frames must be at least 1")
    fps = float(cfg.hardware.camera.fps)
    settle = float(cfg.patterns.settle_time_s)
    delay = float(cfg.capture.max_latency_s + settle + n / fps) if timeout is None else float(timeout)
    pause = 0.5 / fps   # half a frame period when the source has nothing
    period = 1.0 / fps

    def shows_pattern(code: Optional[int]) -> bool:
        return code == pattern_id or (not code_required and code is None)

    if flush and callable(getattr(source, "flush", None)):
        source.flush()

    t_start: Optional[float] = None
    last_wall = time.monotonic()
    wall_deadline = last_wall + WALL_CLOCK_FACTOR * delay
    clock = 0.0                      # elapsed frame-clock time since the first frame, robust to jumps
    prev_t: Optional[float] = None
    kept: list[Frame] = []
    n_read = 0
    last_code: Optional[int] = None

    def fail(reason: TimeoutReason) -> PatternTimeoutError:
        return PatternTimeoutError(pattern_id, reason, f"timeout {delay:.2f} s, {n_read} frames read, "
                                                       f"{len(kept)}/{n} kept, last code read: {last_code}")

    while True:
        frame = source.read()
        now = time.monotonic()
        if frame is None:
            if getattr(source, "finished", False):
                raise fail("source_ended")
            if now - last_wall > delay:
                raise fail("no_frames")
            if now > wall_deadline:
                raise fail("not_seen" if t_start is None else "unstable")
            time.sleep(pause)
            continue
        last_wall = now
        n_read += 1
        if prev_t is not None:
            dt = float(frame.t) - prev_t
            clock += dt if 0.0 <= dt <= delay else period
        prev_t = float(frame.t)
        if clock > delay or now > wall_deadline:
            raise fail("not_seen" if t_start is None else "unstable")
        code = code_reader(frame.image)
        last_code = code
        if code is not None and code != pattern_id:
            # Previous pattern still on screen (or a late frame): (re)start the wait.
            t_start = None
            kept.clear()
            continue
        if t_start is None:
            if not shows_pattern(code):
                continue
            t_start = clock
        if clock - t_start < settle:
            continue
        if shows_pattern(code):
            kept.append(frame)
            if len(kept) >= n:
                return kept
