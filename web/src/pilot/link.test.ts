// Pure pilot logic: link reducer, timers, ready message, scenes and configuration parsing.
import { describe, expect, it } from "vitest";
import type { SessionState } from "../shared/protocol";
import {
  applyMessage,
  deviceStatus,
  extractState,
  INITIAL_LINK,
  isReadyToRecord,
  MAX_INTERPOLATION_S,
  parseMessage,
  reconnectDelay,
  timers,
} from "./link";
import { formatDuration, normalizeScenes, pilotConfigFrom, sceneLabel, seamPolyline } from "./utils";

function session(over: Partial<SessionState> = {}): SessionState {
  return {
    state: "idle",
    steps: [{ key: "warmup", title: "TV warm-up", status: "running" }],
    light: "red",
    scene_id: null,
    seam_y_px: 546,
    seam_points_px: null,
    warmup_remaining_s: null,
    recording: { active: false, duration_s: 0, file: null },
    checks: {},
    criteria: [],
    mode: "simulation",
    locale: "en",
    ...over,
  };
}

describe("link reducer", () => {
  it("stores the state and the light", () => {
    const l = applyMessage(INITIAL_LINK, { type: "state", state: session({ light: "orange" }) }, 1000);
    expect(l.state?.light).toBe("orange");
    expect(l.light).toBe("orange");
    expect(l.stateReceivedAt).toBe(1000);
  });

  it("ready_to_shoot shows the message until the light leaves green", () => {
    let l = applyMessage(INITIAL_LINK, { type: "state", state: session({ light: "green", state: "recalibration" }) }, 0);
    expect(isReadyToRecord(l)).toBe(false);
    l = applyMessage(l, { type: "alert", code: "camera_moved", text: "The camera moved" }, 1);
    l = applyMessage(l, { type: "ready_to_shoot" }, 2);
    expect(isReadyToRecord(l)).toBe(true);
    expect(l.alerts).toEqual([]);
    l = applyMessage(l, { type: "light", color: "orange" }, 3);
    expect(l.readyAt).toBeNull();
    expect(isReadyToRecord(l)).toBe(false);
  });

  it("hides the ready message while recording", () => {
    let l = applyMessage(INITIAL_LINK, { type: "ready_to_shoot" }, 0);
    l = applyMessage(l, { type: "state", state: session({ light: "green", recording: { active: true, duration_s: 3, file: "a.mp4" } }) }, 1);
    expect(isReadyToRecord(l)).toBe(false);
  });

  it("deduplicates alerts by code, newest first, capped", () => {
    let l = INITIAL_LINK;
    l = applyMessage(l, { type: "alert", code: "a", text: "A1" }, 1);
    l = applyMessage(l, { type: "alert", code: "b", text: "B" }, 2);
    l = applyMessage(l, { type: "alert", code: "a", text: "A2" }, 3);
    expect(l.alerts.map((a) => a.text)).toEqual(["A2", "B"]);
    for (let i = 0; i < 10; i++) l = applyMessage(l, { type: "alert", code: `x${i}`, text: "x" }, 10 + i);
    expect(l.alerts.length).toBe(6);
  });

  it("keeps the latest instruction and merges measurements", () => {
    let l = applyMessage(INITIAL_LINK, { type: "instruction", text: "Sit down", level: "action", step: "seating" }, 5);
    l = applyMessage(l, { type: "measurements", measurements: { head_top_px: 700 } }, 6);
    l = applyMessage(l, { type: "measurements", measurements: { margin_px: 80 } }, 7);
    expect(l.instruction?.text).toBe("Sit down");
    expect(l.measurements).toEqual({ head_top_px: 700, margin_px: 80 });
  });

  it("interpolates the warm-up countdown and the recording timer", () => {
    const l = applyMessage(
      INITIAL_LINK,
      { type: "state", state: session({ warmup_remaining_s: 60, recording: { active: true, duration_s: 10, file: null } }) },
      1000,
    );
    const t = timers(l, 3000);
    expect(t.warmupRemaining).toBeCloseTo(58, 9);
    expect(t.recordingDuration).toBeCloseTo(12, 9);
    expect(t.recordingStalled).toBe(false);
    expect(timers(l, 1000 + 120000).warmupRemaining).toBe(0);
  });

  it("stops the recording timer when the server stops sending the recording state", () => {
    const l = applyMessage(
      INITIAL_LINK,
      { type: "state", state: session({ recording: { active: true, duration_s: 10, file: null } }) },
      1000,
    );
    const t = timers(l, 1000 + 60000); // one minute without any state: the stream was lost
    expect(t.recordingDuration).toBeCloseTo(10 + MAX_INTERPOLATION_S, 9);
    expect(t.recordingStalled).toBe(true);
  });

  it("reports the relay and TV link states", () => {
    let l = applyMessage(INITIAL_LINK, { type: "measurements", measurements: { relay: { connected: true } } }, 1);
    l = applyMessage(l, { type: "measurements", measurements: { tv: { state: "refused" } } }, 2);
    expect(deviceStatus(l)).toEqual({ relay: "connected", tv: "refused" });
    expect(deviceStatus(INITIAL_LINK)).toEqual({ relay: null, tv: null });
  });

  it("parses messages and wrapped states, rejects garbage", () => {
    expect(parseMessage('{"type":"light","color":"green"}')).toEqual({ type: "light", color: "green" });
    expect(parseMessage("not json")).toBeNull();
    expect(parseMessage(new ArrayBuffer(4))).toBeNull();
    const s = session();
    expect(extractState(s)).toEqual(s);
    expect(extractState({ state: s })).toEqual(s);
    expect(extractState({ foo: 1 })).toBeNull();
  });

  it("backs off exponentially up to a cap", () => {
    expect(reconnectDelay(1)).toBe(500);
    expect(reconnectDelay(2)).toBe(1000);
    expect(reconnectDelay(20)).toBe(8000);
  });
});

describe("pilot helpers", () => {
  it("reads camera size and head margin from the server configuration", () => {
    const c = pilotConfigFrom({ hardware: { camera: { resolution_px: [720, 1280] } }, thresholds: { head_margin_px: 55 } });
    expect(c).toEqual({ camera_px: [720, 1280], head_margin_px: 55, online: true, missing: [] });
    expect(pilotConfigFrom({}).missing).toEqual(["hardware.camera.resolution_px", "thresholds.head_margin_px"]);
  });

  it("normalises scenes and translates their names", () => {
    const scenes = normalizeScenes({
      scenes: [
        { id: "fanfa-bodega", name: "Bodega", brand: "fanfa", translations: { fr: { name: "La bodega" } } },
        "plain-id",
        { name: "no id" },
      ],
    });
    expect(scenes.map((s) => s.id)).toEqual(["fanfa-bodega", "plain-id"]);
    expect(sceneLabel(scenes[0], "fr")).toBe("La bodega");
    expect(sceneLabel(scenes[0], "en")).toBe("Bodega");
    expect(sceneLabel(scenes[1], "fr")).toBe("plain-id");
  });

  it("builds the seam polyline from points or the mean height", () => {
    expect(seamPolyline([[0, 1], [10, 2]], 5, 1080)).toEqual([[0, 1], [10, 2]]);
    expect(seamPolyline(null, 546, 1080)).toEqual([[-0.5, 546], [1079.5, 546]]);
    expect(seamPolyline(null, null, 1080)).toBeNull();
  });

  it("formats durations", () => {
    expect(formatDuration(0)).toBe("00:00");
    expect(formatDuration(75.9)).toBe("01:15");
    expect(formatDuration(3725)).toBe("1:02:05");
  });
});
