// Pure state of the /ws/pilot link (no React, no DOM): what the pilot page knows about the session.
import type { InstructionLevel, LightColor, MessageToPilot, SessionState } from "../shared/protocol";

export interface CurrentInstruction {
  text: string; // already translated by the server (ui.locale)
  level: InstructionLevel;
  step?: string;
  receivedAt: number; // Date.now()
}

export interface ShownAlert {
  code: string;
  text: string;
  receivedAt: number;
}

export interface LinkState {
  connected: boolean;
  /** Consecutive failed connection attempts (0 once the link is up). */
  attempts: number;
  state: SessionState | null;
  /** Date.now() when the last `state` arrived (local interpolation of the timers). */
  stateReceivedAt: number;
  instruction: CurrentInstruction | null;
  light: LightColor | null;
  alerts: ShownAlert[];
  measurements: Record<string, unknown>;
  /** Date.now() of the last `ready_to_shoot`, null when the light is no longer green. */
  readyAt: number | null;
  /** Incremented on each (re)connection: restarts the MJPEG stream. */
  generation: number;
}

export const INITIAL_LINK: LinkState = {
  connected: false,
  attempts: 0,
  state: null,
  stateReceivedAt: 0,
  instruction: null,
  light: null,
  alerts: [],
  measurements: {},
  readyAt: null,
  generation: 0,
};

export const MAX_ALERTS = 6;
/** The server sends the recording state about every second: beyond this silence the timer stops (stream lost). */
export const MAX_INTERPOLATION_S = 3;
export const RECONNECT_MIN_MS = 500;
export const RECONNECT_MAX_MS = 8000;

/** Exponential back-off delay before reconnection attempt number `failures` (1-based). */
export function reconnectDelay(failures: number): number {
  return Math.min(RECONNECT_MAX_MS, RECONNECT_MIN_MS * 2 ** Math.max(0, failures - 1));
}

/** Accepts a bare SessionState or one wrapped in {state: {...}} (the /api/state response shape is not pinned). */
export function extractState(json: unknown): SessionState | null {
  if (!json || typeof json !== "object") return null;
  const o = json as Record<string, unknown>;
  if (Array.isArray(o.steps) && typeof o.state === "string") return o as unknown as SessionState;
  if (o.state && typeof o.state === "object") return extractState(o.state);
  return null;
}

/** Applies one server message to the link state. */
export function applyMessage(l: LinkState, msg: MessageToPilot, now: number): LinkState {
  switch (msg.type) {
    case "state": {
      const light = msg.state.light ?? l.light;
      // "Ready to shoot" only holds while the light stays green.
      return { ...l, state: msg.state, stateReceivedAt: now, light, readyAt: light === "green" ? l.readyAt : null };
    }
    case "instruction":
      return { ...l, instruction: { text: msg.text, level: msg.level, step: msg.step, receivedAt: now } };
    case "light":
      return { ...l, light: msg.color, readyAt: msg.color === "green" ? l.readyAt : null };
    case "alert":
      return {
        ...l,
        alerts: [{ code: msg.code, text: msg.text, receivedAt: now }, ...l.alerts.filter((a) => a.code !== msg.code)].slice(
          0,
          MAX_ALERTS,
        ),
      };
    case "measurements":
      return { ...l, measurements: { ...l.measurements, ...msg.measurements } };
    case "ready_to_shoot":
      // A fresh green light: earlier alerts (camera moved, light changed…) were handled by the recalibration.
      return { ...l, readyAt: now, light: "green", alerts: [] };
    default:
      return l;
  }
}

/** Parses a WebSocket text frame into a server message, or null. */
export function parseMessage(data: unknown): MessageToPilot | null {
  if (typeof data !== "string") return null;
  try {
    const msg = JSON.parse(data) as MessageToPilot;
    return msg && typeof msg === "object" && typeof msg.type === "string" ? msg : null;
  } catch {
    return null;
  }
}

/** True when the "You can start recording" message must be shown. */
export function isReadyToRecord(l: LinkState): boolean {
  const recording = l.state?.recording?.active ?? false;
  const light = l.light ?? l.state?.light ?? null;
  return !recording && light === "green" && (l.readyAt !== null || l.state?.state === "ready");
}

/** Remaining warm-up and recording duration, interpolated locally since the last `state`.
 * The recording timer is interpolated for MAX_INTERPOLATION_S at most: when the server stops sending the recording
 * state (camera stream lost, server stuck), the timer stops instead of counting a take that receives nothing. */
export function timers(
  l: LinkState,
  now: number,
): { warmupRemaining: number | null; recordingDuration: number; recordingStalled: boolean } {
  const elapsed = Math.max(0, (now - l.stateReceivedAt) / 1000);
  const warm = l.state?.warmup_remaining_s ?? null;
  const rec = l.state?.recording ?? { active: false, duration_s: 0, file: null };
  const stalled = rec.active && elapsed > MAX_INTERPOLATION_S;
  return {
    warmupRemaining: warm === null ? null : Math.max(0, warm - elapsed),
    recordingDuration: rec.active ? rec.duration_s + Math.min(elapsed, MAX_INTERPOLATION_S) : rec.duration_s,
    recordingStalled: stalled,
  };
}

/** Status of the laptop relay and of the TV page, from the `relay` and `tv` measurements. */
export function deviceStatus(l: LinkState): { relay: "connected" | "disconnected" | null; tv: string | null } {
  const relay = l.measurements.relay as { connected?: boolean } | undefined;
  const tv = l.measurements.tv as { state?: string } | undefined;
  return {
    relay: relay && typeof relay.connected === "boolean" ? (relay.connected ? "connected" : "disconnected") : null,
    tv: tv && typeof tv.state === "string" ? tv.state : null,
  };
}
