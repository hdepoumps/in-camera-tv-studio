// Pilot helpers: useful configuration (GET /api/config), scenes (GET /api/scenes), WebAudio beep, clock, formatting.
import { useEffect, useState } from "react";
import { getLocale } from "../shared/i18n";

export interface PilotConfig {
  camera_px: [number, number]; // width, height of the camera stream (frame of the seam points)
  head_margin_px: number;
  online: boolean;
  /** Fields missing from /api/config, replaced by the fallback. */
  missing: string[];
}

/** Copy of config/studio.yaml, used only when /api/config does not answer. */
export const PILOT_CONFIG_FALLBACK: PilotConfig = { camera_px: [1080, 1920], head_margin_px: 40, online: false, missing: [] };

/** Reads the pilot subset of a serialized Config (bare or wrapped in {config}). */
export function pilotConfigFrom(json: unknown): PilotConfig {
  let cfg = (json && typeof json === "object" ? json : {}) as Record<string, any>;
  if (!cfg.hardware && cfg.config) cfg = cfg.config;
  const res = cfg?.hardware?.camera?.resolution_px;
  const margin = cfg?.thresholds?.head_margin_px;
  const resOk = Array.isArray(res) && res.length >= 2 && res.slice(0, 2).every((x: unknown) => typeof x === "number" && x > 0);
  const marginOk = typeof margin === "number" && Number.isFinite(margin);
  return {
    camera_px: resOk ? [res[0], res[1]] : PILOT_CONFIG_FALLBACK.camera_px,
    head_margin_px: marginOk ? margin : PILOT_CONFIG_FALLBACK.head_margin_px,
    online: true,
    missing: [...(resOk ? [] : ["hardware.camera.resolution_px"]), ...(marginOk ? [] : ["thresholds.head_margin_px"])],
  };
}

export async function loadPilotConfig(): Promise<PilotConfig> {
  try {
    const res = await fetch("/api/config", { headers: { Accept: "application/json" } });
    if (!res.ok) throw new Error(String(res.status));
    return pilotConfigFrom(await res.json());
  } catch {
    return PILOT_CONFIG_FALLBACK;
  }
}

export interface ListedScene {
  id: string;
  name: string; // English
  brand?: string;
  translations?: Record<string, { name?: string; description?: string }>;
}

/** Normalises the /api/scenes response (list of strings, of scene summaries, or {scenes: [...]}). */
export function normalizeScenes(json: unknown): ListedScene[] {
  const o = json as Record<string, unknown> | null;
  const list = Array.isArray(json) ? json : o && typeof o === "object" && Array.isArray(o.scenes) ? (o.scenes as unknown[]) : [];
  const out: ListedScene[] = [];
  for (const e of list) {
    if (typeof e === "string") out.push({ id: e, name: e });
    else if (e && typeof e === "object") {
      const s = e as Record<string, unknown>;
      const id = String(s.id ?? s.scene_id ?? "");
      if (!id) continue;
      const translations =
        s.translations && typeof s.translations === "object" ? (s.translations as ListedScene["translations"]) : undefined;
      out.push({
        id,
        name: typeof s.name === "string" ? s.name : id,
        brand: typeof s.brand === "string" ? s.brand : undefined,
        translations,
      });
    }
  }
  return out;
}

/** Scene name in the given locale: scene.translations[locale].name when present, else the English name. */
export function sceneLabel(scene: ListedScene, locale: string): string {
  return scene.translations?.[locale]?.name || scene.name;
}

export async function loadScenes(): Promise<ListedScene[]> {
  try {
    const res = await fetch("/api/scenes", { headers: { Accept: "application/json" } });
    return res.ok ? normalizeScenes(await res.json()) : [];
  } catch {
    return [];
  }
}

/** Seam polyline in camera pixels: the seam points when known, else a horizontal line at seam_y_px. */
export function seamPolyline(points: number[][] | null, seamY: number | null, width: number): number[][] | null {
  if (points && points.length >= 2) return points;
  if (seamY !== null && Number.isFinite(seamY)) return [[-0.5, seamY], [width - 0.5, seamY]];
  return null;
}

// ---- Beep: the AudioContext only works after a user gesture.
let audioContext: AudioContext | null = null;

/** Call on the first gesture (click, key) to unlock sound. */
export function unlockAudio(): void {
  try {
    const Ctor: typeof AudioContext | undefined = window.AudioContext ?? (window as any).webkitAudioContext;
    if (!Ctor) return;
    if (!audioContext) audioContext = new Ctor();
    if (audioContext.state === "suspended") void audioContext.resume();
  } catch {
    /* no sound available */
  }
}

export function audioUnlocked(): boolean {
  return audioContext !== null && audioContext.state === "running";
}

/** Two short soft notes: "ready to shoot". */
export function beep(): void {
  const ctx = audioContext;
  if (!ctx || ctx.state !== "running") return;
  const t0 = ctx.currentTime;
  [880, 1320].forEach((freq, i) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    const start = t0 + i * 0.22;
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(0.18, start + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, start + 0.2);
    osc.connect(gain).connect(ctx.destination);
    osc.start(start);
    osc.stop(start + 0.22);
  });
}

/** Date.now() refreshed every `period_ms` while `active`. */
export function useClock(active: boolean, period_ms = 250): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), period_ms);
    return () => clearInterval(id);
  }, [active, period_ms]);
  return now;
}

/** mm:ss (or h:mm:ss). */
export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  const two = (x: number) => String(x).padStart(2, "0");
  return h > 0 ? `${h}:${two(m)}:${two(r)}` : `${two(m)}:${two(r)}`;
}

/** Locale-aware value formatting for the criteria table. */
export function formatValue(v: number | string | undefined | null): string {
  if (v === undefined || v === null) return "—";
  if (typeof v === "string") return v;
  if (!Number.isFinite(v)) return String(v);
  const digits = Number.isInteger(v) ? 0 : 2;
  return new Intl.NumberFormat(getLocale() === "fr" ? "fr-FR" : "en-GB", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(v);
}
