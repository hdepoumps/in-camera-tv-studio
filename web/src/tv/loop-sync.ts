// Pure timing logic of the looping backdrop (ARCHITECTURE.md §12): loop index, wrap (gapless) check, report
// throttling and the page <-> server clock offset. No DOM: unit-tested in node.
//
// Single page timebase: performance.now() (ms). requestVideoFrameCallback's expectedDisplayTime and the
// requestAnimationFrame timestamps are in that timebase, and so are tv.ping / tv.loop_frame page_time_ms.
// Single time REFERENCE: every page_time_ms of tv.shown / tv.loop_frame is a presentation time
// (`presentationTimeMs` for the rAF-driven paths).

/** tv.loop_frame period while a loop plays ("about every 0.5 s", ARCHITECTURE.md §12). */
export const LOOP_REPORT_PERIOD_MS = 500;
/** tv.ping period. */
export const PING_PERIOD_MS = 2000;
/** Clock samples kept; the one with the smallest round trip gives the offset. */
export const CLOCK_SAMPLES = 8;

// Wrap check thresholds, in units of the loop's own frame period (dimensionless, see contract gaps: candidates
// for animation.* keys of config/studio.yaml).
/** A wrap interval may exceed the longest normal frame interval by this fraction of a frame period. */
export const WRAP_TOLERANCE_FRAMES = 0.25;
/** Number of bad wraps that switches the page to the decoded (WebCodecs) loop. */
export const BAD_WRAPS_BEFORE_FALLBACK = 2;
/** Normal frame intervals remembered to know the display cadence (e.g. 2-3 vsyncs for 25 fps on 60 Hz). */
const CADENCE_WINDOW = 50;
/** An interval longer than this many frame periods (outside wraps) is a stall. */
const STALL_FRAMES = 2.5;

/** Loop frame index of a media time (frame k is presented from k / fps). */
export function loopIndex(mediaTime: number, fps: number, frames: number): number {
  if (!(fps > 0) || !(frames > 0) || !Number.isFinite(mediaTime)) return 0;
  const k = Math.round(mediaTime * fps);
  return ((k % frames) + frames) % frames;
}

/** True when a tv.loop_frame report is due. */
export function reportDue(lastReportMs: number | null, nowMs: number, periodMs = LOOP_REPORT_PERIOD_MS): boolean {
  return lastReportMs === null || nowMs - lastReportMs >= periodMs || nowMs < lastReportMs;
}

/** Global frame number shown at `nowMs` by a decoded loop started at `t0Ms` (frame 0 shown from t0). */
export function scheduledFrame(nowMs: number, t0Ms: number, fps: number): number {
  return Math.max(0, Math.floor(((nowMs - t0Ms) * fps) / 1000 + 1e-9));
}

// ---------------------------------------------------------------------------
// One time reference: the PRESENTATION time
// ---------------------------------------------------------------------------
//
// requestVideoFrameCallback gives `expectedDisplayTime`, the time the frame becomes visible. A requestAnimationFrame
// timestamp is the START of the frame being prepared: what is drawn in that callback is presented one vsync later.
// Every page_time_ms sent to the server (tv.shown of a pattern, tv.loop_frame of either loop backend) is a
// presentation time, so the display latency measured on the patterns applies unchanged to the loop reports.

/** Vsync intervals remembered (median: robust to a dropped frame). */
export const VSYNC_WINDOW = 31;
/** Vsync interval assumed before any measurement (60 Hz). */
export const DEFAULT_VSYNC_MS = 1000 / 60;
/** rAF intervals outside [min, max] ms are not vsync intervals (tab hidden, long task): ignored. */
const VSYNC_MIN_MS = 4;
const VSYNC_MAX_MS = 50;

/** Display refresh interval estimated from consecutive requestAnimationFrame timestamps. */
export class VsyncEstimator {
  private intervals: number[] = [];
  private last: number | null = null;

  /** Feed one rAF timestamp (ms). */
  tick(rafMs: number): void {
    if (!Number.isFinite(rafMs)) return;
    if (this.last !== null) this.add(rafMs - this.last);
    this.last = rafMs;
  }

  /** Feed one measured interval (ms) between two consecutive rAF callbacks. */
  add(intervalMs: number): void {
    if (!(intervalMs >= VSYNC_MIN_MS && intervalMs <= VSYNC_MAX_MS)) return;
    this.intervals.push(intervalMs);
    if (this.intervals.length > VSYNC_WINDOW) this.intervals.shift();
  }

  /** Median interval (ms), DEFAULT_VSYNC_MS before any sample. */
  intervalMs(): number {
    if (!this.intervals.length) return DEFAULT_VSYNC_MS;
    const s = [...this.intervals].sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }

  get count(): number {
    return this.intervals.length;
  }
}

/** Presentation time (ms) of what was drawn in the rAF callback of timestamp `rafMs`: one vsync later. */
export function presentationTimeMs(rafMs: number, vsyncMs: number): number {
  return rafMs + (Number.isFinite(vsyncMs) && vsyncMs > 0 ? vsyncMs : DEFAULT_VSYNC_MS);
}

// ---------------------------------------------------------------------------
// Wrap check of <video loop>
// ---------------------------------------------------------------------------

/** One requestVideoFrameCallback call. */
export interface FrameSample {
  mediaTime: number; // s
  presentedFrames: number;
  displayTimeMs: number; // expectedDisplayTime (performance.now() timebase)
}

/** gap: frame N−1 held too long; repeat: frame N−1 or frame 0 presented twice; skipped_*: a frame missing. */
export type WrapVerdict = "ok" | "gap" | "repeat" | "skipped_end" | "skipped_start" | "unknown";

export interface WrapReport {
  lastIndex: number;
  firstIndex: number;
  intervalMs: number;
  /** longest normal interval seen (display cadence), ms */
  cadenceMs: number;
  verdict: WrapVerdict;
}

export interface WrapStats {
  frames: number; // callbacks seen
  wraps: number; // wraps judged (verdict != unknown)
  badWraps: number;
  worstWrapMs: number;
  stalls: number;
  lastVerdict: WrapVerdict | null;
  /** frame rate measured from the media time over the callbacks */
  measuredFps: number | null;
}

/**
 * Watches the frames presented by a looping <video> and judges every wrap (last frame -> first frame): the wrap is
 * gapless when frame N−1 is followed by frame 0 within the normal display cadence. requestVideoFrameCallback may skip
 * callbacks when the main thread is busy (presentedFrames jumps by more than one): such wraps are "unknown".
 * A frame presented again (same media time, presentedFrames + 1) next to the wrap makes that wrap bad ("repeat");
 * elsewhere it counts as a stall.
 */
export class WrapMonitor {
  readonly stats: WrapStats = {
    frames: 0,
    wraps: 0,
    badWraps: 0,
    worstWrapMs: 0,
    stalls: 0,
    lastVerdict: null,
    measuredFps: null,
  };
  private prev: FrameSample | null = null;
  private cadence: number[] = [];
  private first: FrameSample | null = null;
  private repeatBeforeWrap = false; // frame N−1 was presented twice
  private afterWrap = false; // the last sample is the first frame after a judged wrap

  constructor(
    readonly fps: number,
    readonly frames: number,
  ) {}

  get periodMs(): number {
    return 1000 / this.fps;
  }

  /** Longest recent normal interval (display cadence), at least one frame period. */
  cadenceMs(): number {
    return Math.max(this.periodMs, ...this.cadence);
  }

  /** True once the native loop showed enough bad wraps: switch to the decoded loop. */
  shouldFallBack(): boolean {
    return this.stats.badWraps >= BAD_WRAPS_BEFORE_FALLBACK;
  }

  push(s: FrameSample): WrapReport | null {
    this.stats.frames++;
    const p = this.prev;
    this.prev = s;
    if (!this.first) this.first = s;
    if (!p) return null;
    const dPresented = s.presentedFrames - p.presentedFrames;
    const interval = s.displayTimeMs - p.displayTimeMs;
    const half = 0.5 / this.fps;
    const wrapped = s.mediaTime < p.mediaTime - half;
    if (!wrapped) {
      const dMedia = s.mediaTime - p.mediaTime;
      this.updateRate(s);
      const idx = loopIndex(s.mediaTime, this.fps, this.frames);
      if (Math.abs(dMedia) < 1e-6 && dPresented >= 1) {
        // the same frame presented again
        if (this.afterWrap && idx === 0) {
          if (this.stats.lastVerdict === "ok") {
            this.stats.lastVerdict = "repeat";
            this.stats.badWraps++;
          }
          this.afterWrap = false;
        } else if (idx === this.frames - 1) {
          this.repeatBeforeWrap = true;
        } else {
          this.stats.stalls++;
        }
        return null;
      }
      this.afterWrap = false;
      if (idx !== this.frames - 1) this.repeatBeforeWrap = false;
      if (dPresented === 1 && dMedia > 0) {
        if (interval > STALL_FRAMES * this.periodMs) this.stats.stalls++;
        else {
          this.cadence.push(interval);
          if (this.cadence.length > CADENCE_WINDOW) this.cadence.shift();
        }
      }
      return null;
    }
    const lastIndex = loopIndex(p.mediaTime, this.fps, this.frames);
    const firstIndex = loopIndex(s.mediaTime, this.fps, this.frames);
    const cadence = this.cadenceMs();
    let verdict: WrapVerdict;
    if (dPresented !== 1) verdict = "unknown";
    else if (lastIndex !== this.frames - 1) verdict = "skipped_end";
    else if (firstIndex !== 0) verdict = "skipped_start";
    else if (interval > cadence + WRAP_TOLERANCE_FRAMES * this.periodMs) verdict = "gap";
    else if (this.repeatBeforeWrap) verdict = "repeat";
    else verdict = "ok";
    this.repeatBeforeWrap = false;
    this.afterWrap = verdict !== "unknown";
    this.stats.lastVerdict = verdict;
    if (verdict !== "unknown") {
      this.stats.wraps++;
      if (verdict !== "ok") this.stats.badWraps++;
      this.stats.worstWrapMs = Math.max(this.stats.worstWrapMs, interval);
    }
    this.updateRate(s);
    return { lastIndex, firstIndex, intervalMs: interval, cadenceMs: cadence, verdict };
  }

  /** Presented frames per second since the first callback (should equal the loop fps). */
  private updateRate(s: FrameSample): void {
    const f = this.first!;
    const span = (s.displayTimeMs - f.displayTimeMs) / 1000;
    if (span > 0) this.stats.measuredFps = (s.presentedFrames - f.presentedFrames) / span;
  }
}

// ---------------------------------------------------------------------------
// Clock offset (tv.ping / tv.pong)
// ---------------------------------------------------------------------------

export interface ClockSample {
  /** server time (ms) minus page time (ms) at the middle of the round trip */
  offsetMs: number;
  rttMs: number;
  atPageMs: number;
}

/** Offset from one ping/pong: the server read its clock (`serverTimeS`, seconds) half-way through the round trip. */
export function clockSample(pingPageMs: number, serverTimeS: number, nowPageMs: number): ClockSample | null {
  if (![pingPageMs, serverTimeS, nowPageMs].every(Number.isFinite)) return null;
  const rtt = nowPageMs - pingPageMs;
  if (rtt < 0) return null;
  return { offsetMs: serverTimeS * 1000 - (pingPageMs + rtt / 2), rttMs: rtt, atPageMs: nowPageMs };
}

/** Keeps the last CLOCK_SAMPLES samples; the best estimate is the one with the shortest round trip. */
export class ClockEstimator {
  private samples: ClockSample[] = [];

  add(s: ClockSample | null): void {
    if (!s) return;
    this.samples.push(s);
    if (this.samples.length > CLOCK_SAMPLES) this.samples.shift();
  }

  best(): ClockSample | null {
    let b: ClockSample | null = null;
    for (const s of this.samples) if (!b || s.rttMs < b.rttMs) b = s;
    return b;
  }

  get count(): number {
    return this.samples.length;
  }
}
