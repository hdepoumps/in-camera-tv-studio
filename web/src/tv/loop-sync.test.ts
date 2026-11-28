import { describe, expect, it } from "vitest";
import {
  BAD_WRAPS_BEFORE_FALLBACK,
  ClockEstimator,
  clockSample,
  DEFAULT_VSYNC_MS,
  loopIndex,
  presentationTimeMs,
  VsyncEstimator,
  reportDue,
  scheduledFrame,
  WrapMonitor,
  type FrameSample,
} from "./loop-sync";

const FPS = 25;
const FRAMES = 10;

/** Frames of a loop presented on a display with the given vsync period; `extraAtWrapMs` delays frame 0. */
function playback(loops: number, vsyncMs: number, extraAtWrapMs = 0, skipLast = false): FrameSample[] {
  const out: FrameSample[] = [];
  let presented = 0;
  let delay = 0;
  for (let g = 0; g < loops * FRAMES; g++) {
    const k = g % FRAMES;
    if (skipLast && k === FRAMES - 1 && g >= FRAMES) continue;
    if (k === 0 && g > 0) delay += extraAtWrapMs;
    const ideal = (g * 1000) / FPS + delay;
    const display = Math.ceil(ideal / vsyncMs - 1e-9) * vsyncMs; // first vsync after the frame is due
    presented++;
    out.push({ mediaTime: k / FPS, presentedFrames: presented, displayTimeMs: display });
  }
  return out;
}

describe("loop index", () => {
  it("maps media time to the frame index modulo the loop", () => {
    expect(loopIndex(0, FPS, FRAMES)).toBe(0);
    expect(loopIndex(0.04, FPS, FRAMES)).toBe(1);
    expect(loopIndex(0.3599, FPS, FRAMES)).toBe(9);
    expect(loopIndex(0.4, FPS, FRAMES)).toBe(0);
    expect(loopIndex(NaN, FPS, FRAMES)).toBe(0);
    expect(loopIndex(3, FPS, 1)).toBe(0);
  });

  it("schedules decoded frames on the page clock", () => {
    expect(scheduledFrame(1000, 1000, FPS)).toBe(0);
    expect(scheduledFrame(1039.9, 1000, FPS)).toBe(0);
    expect(scheduledFrame(1040, 1000, FPS)).toBe(1);
    expect(scheduledFrame(900, 1000, FPS)).toBe(0);
  });

  it("throttles the loop reports", () => {
    expect(reportDue(null, 10)).toBe(true);
    expect(reportDue(0, 499)).toBe(false);
    expect(reportDue(0, 500)).toBe(true);
    expect(reportDue(1000, 10)).toBe(true); // clock went backwards (should not happen): report anyway
  });
});

describe("wrap monitor", () => {
  const run = (samples: FrameSample[]) => {
    const m = new WrapMonitor(FPS, FRAMES);
    const reports = samples.map((s) => m.push(s)).filter((r) => r !== null);
    return { m, reports };
  };

  it("accepts gapless wraps at 50 Hz and 60 Hz", () => {
    for (const vsync of [20, 1000 / 60]) {
      const { m, reports } = run(playback(4, vsync));
      expect(reports.map((r) => r!.verdict)).toEqual(["ok", "ok", "ok"]);
      expect(m.shouldFallBack()).toBe(false);
      expect(m.stats.measuredFps).toBeCloseTo(FPS, 0);
    }
  });

  it("flags a stall at the wrap (last frame held) and asks for the fallback", () => {
    const { m, reports } = run(playback(4, 20, 80));
    expect(reports.every((r) => r!.verdict === "gap")).toBe(true);
    expect(m.stats.badWraps).toBe(3);
    expect(m.stats.badWraps).toBeGreaterThanOrEqual(BAD_WRAPS_BEFORE_FALLBACK);
    expect(m.shouldFallBack()).toBe(true);
    expect(m.stats.worstWrapMs).toBeGreaterThanOrEqual(120);
  });

  it("flags a skipped last frame", () => {
    const { reports } = run(playback(3, 20, 0, true));
    expect(reports.map((r) => r!.verdict)).toEqual(["ok", "skipped_end"]); // the first loop is complete
  });

  /** Insert, after sample `at`, the same frame presented again one vsync later (later samples shifted). */
  function repeatAfter(s: FrameSample[], at: number, vsyncMs: number): FrameSample[] {
    const out = s.slice(0, at + 1);
    out.push({ ...s[at], presentedFrames: s[at].presentedFrames + 1, displayTimeMs: s[at].displayTimeMs + vsyncMs });
    for (const x of s.slice(at + 1)) out.push({ ...x, presentedFrames: x.presentedFrames + 1, displayTimeMs: x.displayTimeMs + vsyncMs });
    return out;
  }

  it("flags a last frame presented twice before the wrap", () => {
    const s = repeatAfter(playback(2, 20), FRAMES - 1, 20);
    const { m, reports } = run(s);
    expect(reports.map((r) => r!.verdict)).toEqual(["repeat"]);
    expect(m.stats.badWraps).toBe(1);
  });

  it("flags a first frame presented twice after the wrap", () => {
    const s = repeatAfter(playback(2, 20), FRAMES, 20);
    const { m, reports } = run(s);
    expect(reports.map((r) => r!.verdict)).toEqual(["ok"]); // judged at the wrap, then corrected
    expect(m.stats.lastVerdict).toBe("repeat");
    expect(m.stats.badWraps).toBe(1);
  });

  it("counts a repeated frame inside the loop as a stall, not a bad wrap", () => {
    const { m } = run(repeatAfter(playback(2, 20), 4, 20));
    expect(m.stats.stalls).toBe(1);
    expect(m.stats.badWraps).toBe(0);
  });

  it("does not judge a wrap when callbacks were skipped", () => {
    const s = playback(2, 20);
    s[FRAMES].presentedFrames += 1; // one presented frame without callback right at the wrap
    for (let i = FRAMES + 1; i < s.length; i++) s[i].presentedFrames += 1;
    const { m, reports } = run(s);
    expect(reports.map((r) => r!.verdict)).toEqual(["unknown"]);
    expect(m.stats.wraps).toBe(0);
  });
});

describe("clock offset", () => {
  it("takes the server time at the middle of the round trip", () => {
    // ping at page 1000 ms, server answers 12.345 s, pong received at page 1020 ms
    const s = clockSample(1000, 12.345, 1020)!;
    expect(s.rttMs).toBe(20);
    expect(s.offsetMs).toBeCloseTo(12345 - 1010, 9);
    expect(clockSample(1000, 1, 990)).toBeNull();
    expect(clockSample(NaN, 1, 990)).toBeNull();
  });

  it("keeps the sample with the shortest round trip", () => {
    const c = new ClockEstimator();
    c.add(clockSample(0, 10, 40));
    c.add(clockSample(100, 10.1, 104));
    c.add(clockSample(200, 10.2, 230));
    expect(c.best()!.rttMs).toBe(4);
    for (let i = 0; i < 20; i++) c.add(clockSample(1000 + i, 11, 1000 + i + 50));
    expect(c.count).toBe(8);
    expect(c.best()!.rttMs).toBe(50);
  });
});

describe("one time reference (presentation time)", () => {
  it("a rAF-drawn frame is presented one vsync after its rAF time", () => {
    expect(presentationTimeMs(1000, 20)).toBe(1020);
    expect(presentationTimeMs(1000, Number.NaN)).toBeCloseTo(1000 + DEFAULT_VSYNC_MS, 9);
  });

  it("estimates the vsync interval robustly from rAF timestamps", () => {
    const v = new VsyncEstimator();
    expect(v.intervalMs()).toBeCloseTo(DEFAULT_VSYNC_MS, 9);
    let t = 0;
    for (let i = 0; i < 40; i++) {
      t += i === 17 ? 40 : 20; // one dropped frame (50 Hz output)
      v.tick(t);
    }
    v.tick(t + 5000); // tab hidden: ignored
    expect(v.intervalMs()).toBe(20);
  });

  it("pattern and loop reports then share the reference of expectedDisplayTime", () => {
    // a 50 Hz display: a pattern drawn before the rAF at t1 = 100 ms is visible at 120 ms, like the frame the
    // <video> reports with expectedDisplayTime = 120 ms. Without the conversion the latency measured on patterns
    // (with rAF times) would be one vsync too long for the loop (a 0.5 frame bias of the plate index at 25 fps).
    const v = new VsyncEstimator();
    for (let k = 0; k <= 10; k++) v.tick(k * 20);
    const patternShown = presentationTimeMs(100, v.intervalMs());
    const expectedDisplayTime = 120;
    expect(patternShown).toBe(expectedDisplayTime);
  });
});
