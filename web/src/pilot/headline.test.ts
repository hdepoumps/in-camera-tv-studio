// Headline text (one "You can start recording", useful idle hint) and its size rules; backdrop progress and the
// "Backdrop on the TV" criterion.
import { describe, expect, it } from "vitest";
import type { SessionState, SessionStep } from "../shared/protocol";
import {
  BACKDROP_CRITERION,
  backdropOnTvCriterion,
  backdropProgress,
  EtaEstimator,
  parseBackdropProgress,
  progressFromStepDetail,
  stageFraction,
  stageOf,
  showBackdropProgress,
  withBackdropCriterion,
} from "./backdrop";
import { headline, HEADLINE_LABELS, headlineStyle, LONGEST_WORD_CAP } from "./headline";
import { applyMessage, INITIAL_LINK, type LinkState } from "./link";

function session(over: Partial<SessionState> = {}): SessionState {
  return {
    state: "idle",
    steps: [],
    light: "red",
    scene_id: null,
    seam_y_px: null,
    seam_points_px: null,
    warmup_remaining_s: null,
    recording: { active: false, duration_s: 0, file: null },
    checks: {},
    criteria: [],
    mode: "real",
    locale: "en",
    ...over,
  };
}

const connected = (state: SessionState): LinkState =>
  applyMessage({ ...INITIAL_LINK, connected: true }, { type: "state", state }, 0);

const step = (key: string, status: SessionStep["status"], detail?: string): SessionStep => ({
  key,
  title: key,
  status,
  detail,
});

describe("headline", () => {
  it("tells what to do when connected and idle (never 'waiting for the server')", () => {
    expect(headline(connected(session())).text).toBe(HEADLINE_LABELS.chooseBackdrop);
    expect(headline(connected(session({ scene_id: "fanfa-bodega" }))).text).toBe(HEADLINE_LABELS.pressCalibrate);
    expect(headline({ ...INITIAL_LINK, connected: true }).text).toBe(HEADLINE_LABELS.chooseBackdrop);
    expect(headline(INITIAL_LINK).text).toBe(HEADLINE_LABELS.connecting);
  });

  it("shows the running step, then the last instruction", () => {
    let l = connected(session({ steps: [step("warmup", "running", "TV warming up")] }));
    expect(headline(l)).toMatchObject({ text: "TV warming up", step: "warmup", local: false });
    l = applyMessage(l, { type: "instruction", text: "Sit down", level: "action", step: "seating" }, 1);
    expect(headline(l)).toMatchObject({ text: "Sit down", level: "action", readyBanner: false });
  });

  it("says 'You can start recording' once", () => {
    let l = connected(session({ light: "green", state: "recalibration" }));
    l = applyMessage(l, { type: "instruction", text: "You can start recording.", level: "action", step: "ready" }, 1);
    l = applyMessage(l, { type: "ready_to_shoot" }, 2);
    const h = headline(l);
    expect(h).toMatchObject({ text: HEADLINE_LABELS.ready, bannerOnly: true, readyBanner: true });
    // another instruction after the green light: shown, with the banner below it
    l = applyMessage(l, { type: "instruction", text: "Keep still", level: "info", step: "seating" }, 3);
    expect(headline(l)).toMatchObject({ text: "Keep still", bannerOnly: false, readyBanner: true });
  });

  it("drops a stale ready instruction once recording", () => {
    let l = connected(session({ light: "green" }));
    l = applyMessage(l, { type: "instruction", text: "You can start recording.", level: "action", step: "ready" }, 1);
    l = applyMessage(l, { type: "ready_to_shoot" }, 2);
    l = applyMessage(l, { type: "state", state: session({ light: "green", recording: { active: true, duration_s: 1, file: "a" } }) }, 3);
    expect(headline(l)).toMatchObject({ text: HEADLINE_LABELS.recording, readyBanner: false });
  });
});

describe("headline size", () => {
  it("steps the font down with the length and reports the longest word", () => {
    expect(headlineStyle("Ready").size).toBe("short");
    expect(headlineStyle("Tu peux lancer l'enregistrement")).toEqual({ size: "short", longestWord: 16, breakable: false });
    expect(headlineStyle("x ".repeat(25)).size).toBe("medium");
    expect(headlineStyle("word ".repeat(20)).size).toBe("long");
  });

  it("caps the longest word for paths and URLs, which may then break", () => {
    const s = headlineStyle("Open http://192.168.1.20:8765/tv/very/long/path on the TV");
    expect(s.longestWord).toBe(LONGEST_WORD_CAP);
    expect(s.breakable).toBe(true);
  });
});

describe("backdrop progress", () => {
  it("reads done/total pairs, fractions and percents", () => {
    expect(parseBackdropProgress({})).toBeNull();
    expect(
      parseBackdropProgress({ backdrop_progress: { phase: "render", render: { done: 50, total: 200 }, eta_s: 90 } }),
    ).toEqual({ phase: "render", renderPct: 25, postPct: null, etaS: 90 });
    expect(parseBackdropProgress({ backdrop: { render_fraction: 1, post_pct: 40, remaining_s: 12 } })).toEqual({
      phase: null,
      renderPct: 100,
      postPct: 40,
      etaS: 12,
    });
    expect(parseBackdropProgress({ backdrop_progress: { render: 0.5, post_processing: { done: 1, total: 4 } } })).toMatchObject({
      renderPct: 50,
      postPct: 25,
    });
    expect(parseBackdropProgress({ backdrop: "not an object" })).toBeNull();
  });

  it("gives the fraction of the current stage", () => {
    expect(stageFraction({ phase: "render", renderPct: 40, postPct: null, etaS: null })).toBeCloseTo(0.4);
    expect(stageFraction({ phase: "post", renderPct: 100, postPct: 50, etaS: null })).toBeCloseTo(0.5);
    expect(stageFraction({ phase: "done", renderPct: null, postPct: null, etaS: null })).toBe(1);
    expect(stageOf({ phase: null, renderPct: 100, postPct: 10, etaS: null })).toBe("post");
  });

  it("reads the progress from the translated backdrop step detail (server texts)", () => {
    expect(progressFromStepDetail("render 40 % (100/250 frames)")).toEqual({
      phase: "render",
      renderPct: 40,
      postPct: null,
      etaS: null,
    });
    expect(progressFromStepDetail("préparation 10 % (25/250 images)")).toEqual({
      phase: "post",
      renderPct: 100,
      postPct: 10,
      etaS: null,
    });
    expect(progressFromStepDetail("Rendering the backdrop")).toBeNull();
    expect(progressFromStepDetail(undefined)).toBeNull();
    const l = connected(session({ steps: [step("backdrop", "running", "rendu 50 % (125/250 images)")] }));
    expect(backdropProgress(l)).toMatchObject({ phase: "render", renderPct: 50 });
    // a structured measurement wins
    const m = applyMessage(l, { type: "measurements", measurements: { backdrop_progress: { phase: "post", post: 0.2 } } }, 1);
    expect(backdropProgress(m)).toMatchObject({ phase: "post", postPct: 20 });
    expect(backdropProgress(connected(session({ steps: [step("backdrop", "ok", "render 100 % (1/1 frames)")] })))).toBeNull();
  });

  it("estimates the time left from the progress rate", () => {
    const e = new EtaEstimator();
    expect(e.update(0.1, 0)).toBeNull();
    expect(e.update(0.3, 10_000)).toBeCloseTo(35, 6); // 0.2 in 10 s, 0.7 left
    expect(e.update(0.05, 20_000)).toBeNull(); // a new preparation started
    expect(e.update(1, 30_000)).toBe(0);
    const f = new EtaEstimator();
    f.update(0.5, 0, "render");
    expect(f.update(0.9, 4_000, "render")).toBeCloseTo(1, 6);
    expect(f.update(0.1, 5_000, "post")).toBeNull(); // new stage: the estimate restarts
  });

  it("is shown while the backdrop step runs", () => {
    const p = parseBackdropProgress({ backdrop_progress: { phase: "render", render: 0.2 } });
    expect(showBackdropProgress(connected(session({ steps: [step("backdrop", "running")] })), p)).toBe(true);
    expect(showBackdropProgress(connected(session({ steps: [step("backdrop", "ok")] })), p)).toBe(false);
    expect(showBackdropProgress(connected(session()), p)).toBe(true);
    expect(showBackdropProgress(connected(session()), null)).toBe(false);
  });
});

describe("Backdrop on the TV criterion", () => {
  it("is absent before a scene or a backdrop step exists", () => {
    expect(backdropOnTvCriterion(connected(session()))).toBeNull();
    expect(backdropOnTvCriterion(INITIAL_LINK)).toBeNull();
  });

  it("follows the backdrop step and the TV link", () => {
    let l = connected(session({ scene_id: "s", steps: [step("backdrop", "todo")] }));
    expect(backdropOnTvCriterion(l)).toMatchObject({ name: BACKDROP_CRITERION, ok: false });
    l = connected(session({ scene_id: "s", steps: [step("backdrop", "ok")] }));
    expect(backdropOnTvCriterion(l)).toMatchObject({ ok: true, value: "✓" });
    l = applyMessage(l, { type: "measurements", measurements: { tv_loop: { index: 42 } } }, 1);
    expect(backdropOnTvCriterion(l)).toMatchObject({ ok: true, value: "#42" });
    l = applyMessage(l, { type: "measurements", measurements: { tv: { state: "disconnected" } } }, 2);
    expect(backdropOnTvCriterion(l)).toMatchObject({ ok: false, message: "The TV page is not connected" });
  });

  it("defers to a server criterion of the same name", () => {
    const server = { name: BACKDROP_CRITERION, ok: true, message: "" };
    const l = connected(session({ scene_id: "s", steps: [step("backdrop", "failed")], criteria: [server] }));
    expect(withBackdropCriterion(l)).toEqual([server]);
    const l2 = connected(session({ scene_id: "s", steps: [step("backdrop", "failed", "Render failed")] }));
    expect(withBackdropCriterion(l2).at(-1)).toMatchObject({ ok: false, message: "Render failed" });
  });
});
