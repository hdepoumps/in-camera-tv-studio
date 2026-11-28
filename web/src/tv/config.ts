// Defensive read of /api/config: only the values the TV page needs are extracted.
// Every hardware value or threshold comes from the config; without it the page runs in a degraded mode
// (mid-grey idle screen, no render service).
import type { TVInfo } from "../shared/protocol";

export interface TVPageConfig {
  resolution_px: [number, number] | null; // hardware.tv.resolution_px
  active_area_m: [number, number] | null; // hardware.tv.active_area_m
  neutral_background: [number, number, number] | null; // patterns.neutral_background, encoded sRGB 0..1
  infinite_depth_m: number | null; // render.infinite_depth_m
  locale: string | null; // ui.locale
}

let pending: Promise<TVPageConfig> | null = null;

function pair(v: unknown): [number, number] | null {
  return Array.isArray(v) && v.length === 2 && v.every((x) => typeof x === "number") ? [v[0], v[1]] : null;
}

function triple(v: unknown): [number, number, number] | null {
  return Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === "number") ? [v[0], v[1], v[2]] : null;
}

/** Extract the TV page values from the /api/config payload (the config itself or an envelope {config: ...}). */
export function extractConfig(raw: unknown): TVPageConfig {
  type Any = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  const r = raw as Any | null;
  const root = (r && typeof r === "object" && "config" in r && typeof r.config === "object" ? r.config : r) as Any;
  const tv = root?.hardware?.tv;
  const depth = root?.render?.infinite_depth_m;
  const locale = root?.ui?.locale;
  return {
    resolution_px: pair(tv?.resolution_px),
    active_area_m: pair(tv?.active_area_m),
    neutral_background: triple(root?.patterns?.neutral_background),
    infinite_depth_m: typeof depth === "number" ? depth : null,
    locale: typeof locale === "string" ? locale : null,
  };
}

/** TV page config (cached; retried on the next call after a failure). */
export function getConfig(): Promise<TVPageConfig> {
  if (!pending) {
    pending = fetch("/api/config", { cache: "no-store" })
      .then((r) => {
        if (!r.ok) throw new Error(`/api/config: HTTP ${r.status}`);
        return r.json();
      })
      .then(extractConfig)
      .catch((e) => {
        pending = null;
        throw e;
      });
  }
  return pending;
}

/** TVInfo from the message, else from the config (fallback if a sender omits the "tv" field). */
export async function tvInfoOrConfig(tv: Partial<TVInfo> | undefined): Promise<TVInfo> {
  if (tv?.resolution_px && tv?.active_area_m) return { resolution_px: tv.resolution_px, active_area_m: tv.active_area_m };
  const c = await getConfig();
  if (!c.resolution_px || !c.active_area_m) throw new Error("TV info missing from the message and from /api/config");
  return { resolution_px: c.resolution_px, active_area_m: c.active_area_m };
}

/** CSS colour of an encoded sRGB triple 0..1. */
export function cssColor(rgb: [number, number, number]): string {
  const f = (x: number) => Math.round(Math.max(0, Math.min(1, x)) * 255);
  return `rgb(${f(rgb[0])}, ${f(rgb[1])}, ${f(rgb[2])})`;
}
