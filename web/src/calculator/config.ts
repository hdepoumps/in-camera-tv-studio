// Calculator defaults read from GET /api/config (config/studio.yaml on the server side).
// The fallback below is ONLY used when the server is absent; the page then shows "offline".
import type { Assumptions, CalcHardware } from "./calc";

export interface CalculatorConfig {
  assumptions: Assumptions;
  hardware: CalcHardware;
  /** Fields missing from the server response, replaced by the fallback (reported on screen). */
  missing: string[];
  /** Server default UI locale (cfg.ui.locale), adopted only when the user never picked one. */
  locale?: string;
}

/** Copy of config/studio.yaml, used only offline. */
export const OFFLINE_FALLBACK: CalculatorConfig = {
  assumptions: {
    camera_height_m: 1.15,
    camera_to_presenter_m: 2.0,
    presenter_to_screen_m: 0.35,
    head_top_height_m: 1.37,
    head_margin_m: 0.05,
    table_height_m: 0.75,
    camera_to_table_m: 1.7,
  },
  hardware: {
    tv: { resolution_px: [3840, 2160], active_area_m: [1.66, 0.934], active_bottom_height_m: 0.53, bezel_m: 0.008 },
    camera: { resolution_px: [1080, 1920], focal_mm_equiv: 60, aperture_equiv: 6.3, focal_px_estimate: 3200 },
    thresholds: { tv_blur_min_px: 2.0, tv_blur_target_px: 3.0, head_margin_px: 40 },
  },
  missing: [],
};

type Raw = Record<string, unknown>;
const obj = (v: unknown): Raw => (v && typeof v === "object" && !Array.isArray(v) ? (v as Raw) : {});

/** Converts the /api/config response (serialized Config, bare or wrapped in {config}); missing fields fall back. */
export function fromServerConfig(json: unknown): CalculatorConfig {
  let cfg = obj(json);
  if (!cfg.hardware && cfg.config) cfg = obj(cfg.config);
  const F = OFFLINE_FALLBACK;
  const missing: string[] = [];
  const num = (v: unknown, fallback: number, name: string): number => {
    if (typeof v === "number" && Number.isFinite(v)) return v;
    missing.push(name);
    return fallback;
  };
  const pair = (v: unknown, fallback: [number, number], name: string): [number, number] => {
    if (Array.isArray(v) && v.length >= 2 && typeof v[0] === "number" && typeof v[1] === "number") return [v[0], v[1]];
    missing.push(name);
    return fallback;
  };
  const hw = obj(cfg.hardware);
  const tv = obj(hw.tv);
  const cam = obj(hw.camera);
  const th = obj(cfg.thresholds);
  const sa = obj(cfg.setup_assumptions);
  const assumptions = { ...F.assumptions };
  for (const key of Object.keys(assumptions) as (keyof Assumptions)[]) {
    assumptions[key] = num(sa[key], F.assumptions[key], `setup_assumptions.${key}`);
  }
  const ft = F.hardware.tv;
  const fc = F.hardware.camera;
  const fth = F.hardware.thresholds;
  return {
    assumptions,
    hardware: {
      tv: {
        resolution_px: pair(tv.resolution_px, ft.resolution_px, "hardware.tv.resolution_px"),
        active_area_m: pair(tv.active_area_m, ft.active_area_m, "hardware.tv.active_area_m"),
        active_bottom_height_m: num(tv.active_bottom_height_m, ft.active_bottom_height_m, "hardware.tv.active_bottom_height_m"),
        bezel_m: num(tv.bezel_m, ft.bezel_m, "hardware.tv.bezel_m"),
      },
      camera: {
        resolution_px: pair(cam.resolution_px, fc.resolution_px, "hardware.camera.resolution_px"),
        focal_mm_equiv: num(cam.focal_mm_equiv, fc.focal_mm_equiv, "hardware.camera.focal_mm_equiv"),
        aperture_equiv: num(cam.aperture_equiv, fc.aperture_equiv, "hardware.camera.aperture_equiv"),
        focal_px_estimate: num(cam.focal_px_estimate, fc.focal_px_estimate, "hardware.camera.focal_px_estimate"),
      },
      thresholds: {
        tv_blur_min_px: num(th.tv_blur_min_px, fth.tv_blur_min_px, "thresholds.tv_blur_min_px"),
        tv_blur_target_px: num(th.tv_blur_target_px, fth.tv_blur_target_px, "thresholds.tv_blur_target_px"),
        head_margin_px: num(th.head_margin_px, fth.head_margin_px, "thresholds.head_margin_px"),
      },
    },
    missing,
    locale: typeof obj(cfg.ui).locale === "string" ? (obj(cfg.ui).locale as string) : undefined,
  };
}

export async function loadConfig(signal?: AbortSignal): Promise<{ config: CalculatorConfig; online: boolean }> {
  try {
    const res = await fetch("/api/config", { signal, headers: { Accept: "application/json" } });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return { config: fromServerConfig(await res.json()), online: true };
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    return { config: OFFLINE_FALLBACK, online: false };
  }
}
