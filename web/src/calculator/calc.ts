// Setup Calculator: pure geometric and optical formulas (no React, network or DOM).
// Same formulas and same result fields as studio/geometry/calculator.py (SetupResult in studio/contracts.py).
// Notation: c = camera height, d_s = camera -> presenter distance, g = presenter -> screen gap,
// D = d_s + g = camera -> screen distance, h = height of a point of the presenter (top of the head).
// Heights are measured from the floor, distances in metres.

/** Reference image height of `focal_px_estimate` (ARCHITECTURE.md §1: fx = focal_px_estimate · H / 1920). */
export const FOCAL_REFERENCE_HEIGHT_PX = 1920;

/** Mirror of SetupAssumptions (studio/contracts.py). */
export interface Assumptions {
  camera_height_m: number;
  camera_to_presenter_m: number;
  presenter_to_screen_m: number;
  head_top_height_m: number;
  head_margin_m: number;
  table_height_m: number;
  camera_to_table_m: number;
}

/** Keys of Assumptions in SetupAssumptions order (exact body of POST /api/calculator, extra fields are forbidden). */
export const ASSUMPTION_KEYS: (keyof Assumptions)[] = [
  "camera_height_m",
  "camera_to_presenter_m",
  "presenter_to_screen_m",
  "head_top_height_m",
  "head_margin_m",
  "table_height_m",
  "camera_to_table_m",
];

/** Subset of the configuration (hardware.tv, hardware.camera, thresholds) used by the calculator. */
export interface CalcHardware {
  tv: {
    resolution_px: [number, number]; // width, height
    active_area_m: [number, number]; // width, height
    active_bottom_height_m: number;
    bezel_m: number; // drawings only
  };
  camera: {
    resolution_px: [number, number]; // width, height (portrait)
    focal_mm_equiv: number;
    aperture_equiv: number;
    focal_px_estimate: number;
  };
  thresholds: {
    tv_blur_min_px: number;
    tv_blur_target_px: number;
    head_margin_px: number;
  };
}

export type MoireVerdict = "ok" | "borderline" | "risk";

/**
 * A setup instruction (mirror of studio.contracts.Instruction). `text` is English, the translation key, and uses
 * the SAME templates as studio.geometry.calculator.setup_instructions (one French catalog serves both). Numeric
 * `params` are interpolated at display time with `decimals[name]` fraction digits (0 when absent).
 */
export interface CalcInstruction {
  text: string;
  level: "info" | "action" | "alert";
  step: "setup";
  params?: Record<string, number>;
  decimals?: Record<string, number>;
}

/** Mirror of SetupResult (studio/contracts.py); `instructions` are structured here (translated by the UI). */
export interface Result {
  head_on_tv_m: number;
  screen_top_min_m: number;
  screen_top_actual_m: number;
  head_margin_on_tv_m: number;
  field_at_tv_m: [number, number]; // width, height of the field of view at the TV plane
  seam_px: number; // from the top of the image (OpenCV pixel centres)
  seam_pct: number; // percent of the image height, measured from the top edge (y = -0.5)
  tv_blur_px: number;
  min_gap_2px_m: number; // presenter -> screen gap giving thresholds.tv_blur_min_px
  min_gap_3px_m: number; // presenter -> screen gap giving thresholds.tv_blur_target_px
  table_hides_bottom: boolean;
  table_on_tv_m: number;
  side_extension_needed: boolean;
  moire_verdict: MoireVerdict;
  instructions: CalcInstruction[];
}

/** Guard against divisions by zero (sliders at 0): never NaN or infinity. */
const EPS = 1e-9;
const div = (a: number, b: number): number => a / (Math.abs(b) < EPS ? (b < 0 ? -EPS : EPS) : b);

/** Estimated camera (ARCHITECTURE.md §1): fx = fy, cx = (W − 1) / 2, cy = (H − 1) / 2. */
export function estimatedCamera(hw: CalcHardware): { fx: number; cx: number; cy: number; width: number; height: number } {
  const [width, height] = hw.camera.resolution_px;
  return {
    fx: (hw.camera.focal_px_estimate * height) / FOCAL_REFERENCE_HEIGHT_PX,
    cx: (width - 1) / 2,
    cy: (height - 1) / 2,
    width,
    height,
  };
}

/** Height where the ray camera -> point (height y, distance d from the camera) crosses the TV plane (distance D). */
export function projectOnTV(c: number, y: number, d: number, D: number): number {
  return c + (y - c) * div(D, d);
}

/** TV pixel pitch in mm (active width / horizontal resolution). */
export function tvPitchMm(hw: CalcHardware): number {
  return div(hw.tv.active_area_m[0] * 1000, hw.tv.resolution_px[0]);
}

/** Optical blur of the panel in TV pixels: b = f·g / (N·(d_s − f)·p_TV), with f, d_s, g in mm. */
export function tvBlurPx(gap_m: number, camera_to_presenter_m: number, hw: CalcHardware): number {
  const f = hw.camera.focal_mm_equiv;
  const N = hw.camera.aperture_equiv;
  const ds = camera_to_presenter_m * 1000;
  const g = gap_m * 1000;
  return div(f * g, N * Math.max(ds - f, EPS) * tvPitchMm(hw));
}

/** Presenter -> screen gap (m) giving a panel blur of `blur_px` TV pixels at fixed d_s (inverse of tvBlurPx). */
export function gapForBlur(blur_px: number, camera_to_presenter_m: number, hw: CalcHardware): number {
  const f = hw.camera.focal_mm_equiv;
  const N = hw.camera.aperture_equiv;
  const ds = camera_to_presenter_m * 1000;
  return div(blur_px * N * Math.max(ds - f, EPS) * tvPitchMm(hw), f) / 1000;
}

/** Gap giving `blur_px` when camera and TV stay fixed (D constant, d_s = D − g): g = b·N·p·(D − f) / (f + b·N·p). */
export function gapForBlurFixedD(blur_px: number, camera_to_screen_m: number, hw: CalcHardware): number {
  const f = hw.camera.focal_mm_equiv;
  const bNp = blur_px * hw.camera.aperture_equiv * tvPitchMm(hw);
  return div(bNp * (camera_to_screen_m * 1000 - f), f + bNp) / 1000;
}

/** Distance in cm rounded up to the next centimetre, at least 1 (one instruction must be enough). */
export const ceilCm = (m: number): number => Math.max(1, Math.ceil(Math.round(m * 100 * 1e6) / 1e6));

/** Top of the head in the image (pixels from the top), assumed horizontal pinhole camera. */
export function headTopPx(a: Assumptions, hw: CalcHardware): number {
  const cam = estimatedCamera(hw);
  return cam.cy - cam.fx * div(a.head_top_height_m - a.camera_height_m, a.camera_to_presenter_m);
}

/** Pinhole projection (assumed pose, horizontal view) of a point (X lateral, Y height, Z distance) to image pixels. */
export function projectToImage(hw: CalcHardware, c: number, X: number, Y: number, Z: number): [number, number] {
  const cam = estimatedCamera(hw);
  return [cam.cx + cam.fx * div(X, Z), cam.cy - cam.fx * div(Y - c, Z)];
}

/** Intermediate values shared by compute() and setupInstructions(). */
interface Numbers {
  D: number;
  seam_px: number;
  head_on_tv_m: number;
  screen_top_min_m: number;
  screen_top_actual_m: number;
  tv_blur_px: number;
  moire_verdict: MoireVerdict;
  table_on_tv_m: number;
  field_width_m: number;
}

/** Installation instructions: same templates, conditions and order as studio.geometry.calculator.setup_instructions. */
function setupInstructions(a: Assumptions, hw: CalcHardware, n: Numbers): CalcInstruction[] {
  const th = hw.thresholds;
  const c = a.camera_height_m;
  const ds = a.camera_to_presenter_m;
  const g = a.presenter_to_screen_m;
  const D = n.D;
  const bottom = hw.tv.active_bottom_height_m;
  const out: CalcInstruction[] = [];
  const step = "setup" as const;

  // Moire: the chair moves, camera and TV stay fixed (D constant).
  const gTarget = gapForBlurFixedD(th.tv_blur_target_px, D, hw);
  if (n.moire_verdict !== "ok") {
    out.push({
      text: "Move the chair back by {cm} cm: too close to the screen for moire",
      level: n.moire_verdict === "risk" ? "alert" : "action",
      step,
      params: { cm: ceilCm(gTarget - g) },
    });
    out.push({
      text: "Panel blur: {blur} TV pixels (target {target}, minimum {minimum}).",
      level: "info",
      step,
      params: { blur: n.tv_blur_px, target: th.tv_blur_target_px, minimum: th.tv_blur_min_px },
      decimals: { blur: 1, target: 1, minimum: 1 },
    });
  }

  // Head: its projection must stay below the top of the screen, with the margin.
  if (n.screen_top_actual_m < n.screen_top_min_m - 1e-9) {
    const missing = n.screen_top_min_m - n.screen_top_actual_m;
    out.push({
      text: "The head projects to {head} m on the TV: the top of the screen must be at least {required} m above the floor (it is at {actual} m).",
      level: "alert",
      step,
      params: { head: n.head_on_tv_m, required: n.screen_top_min_m, actual: n.screen_top_actual_m },
      decimals: { head: 3, required: 3, actual: 3 },
    });
    out.push({ text: "Raise the TV by {cm} cm", level: "action", step, params: { cm: ceilCm(missing) } });
    if (D / ds > 1) {
      out.push({ text: "Or raise the camera by {cm} cm", level: "action", step, params: { cm: ceilCm(missing / (D / ds - 1)) } });
    }
    // Moving the presenter closer to the screen lowers the projection of the head, if moire allows it.
    const hRel = a.head_top_height_m - c;
    const available = n.screen_top_actual_m - a.head_margin_m - c;
    if (hRel > 0 && available > 0) {
      const gMax = D - (hRel * D) / available;
      if (gTarget <= gMax && gMax < g) {
        out.push({ text: "Or move the chair {cm} cm closer to the screen", level: "action", step, params: { cm: ceilCm(g - gMax) } });
      }
    }
  }

  // Head margin in the image, in pixels.
  const marginPx = headTopPx(a, hw) - n.seam_px;
  if (marginPx < th.head_margin_px) {
    out.push({
      text: "Head margin below the seam: {px} px (minimum {minimum} px).",
      level: "action",
      step,
      params: { px: Math.round(marginPx), minimum: Math.round(th.head_margin_px) },
    });
  }

  // Table: it must hide the bottom of the screen.
  if (n.table_on_tv_m < bottom) {
    const requiredH = c + ((bottom - c) * a.camera_to_table_m) / D;
    out.push({
      text: "The table does not hide the bottom of the screen: raise it by {cm} cm",
      level: "action",
      step,
      params: { cm: ceilCm(requiredH - a.table_height_m) },
    });
    if (c > a.table_height_m && c > bottom) {
      const requiredD = ((c - a.table_height_m) * D) / (c - bottom);
      if (a.camera_to_table_m < requiredD && requiredD < ds) {
        out.push({
          text: "Or move the table {cm} cm further from the camera",
          level: "action",
          step,
          params: { cm: ceilCm(requiredD - a.camera_to_table_m) },
        });
      }
    }
  }

  if (n.field_width_m > hw.tv.active_area_m[0]) {
    out.push({
      text: "The field at the TV plane ({field} m) is wider than the screen ({width} m): a side extension is needed, or move the camera closer.",
      level: "action",
      step,
      params: { field: n.field_width_m, width: hw.tv.active_area_m[0] },
      decimals: { field: 2, width: 2 },
    });
  }

  if (out.length === 0) {
    out.push({ text: "Setup OK: seam, head margin, table and moire are all fine.", level: "info", step });
  }
  return out;
}

/** Computes the whole Setup Calculator (same formulas as studio.geometry.calculator.compute). */
export function compute(a: Assumptions, hw: CalcHardware): Result {
  const c = a.camera_height_m;
  const ds = a.camera_to_presenter_m;
  const g = a.presenter_to_screen_m;
  const D = ds + g;
  const cam = estimatedCamera(hw);
  const [tvWidth, tvHeight] = hw.tv.active_area_m;
  const bottom = hw.tv.active_bottom_height_m;
  const th = hw.thresholds;

  // Head projected on the TV and required screen top.
  const head_on_tv_m = projectOnTV(c, a.head_top_height_m, ds, D);
  const screen_top_min_m = head_on_tv_m + a.head_margin_m;
  const screen_top_actual_m = bottom + tvHeight;
  const head_margin_on_tv_m = screen_top_actual_m - head_on_tv_m;

  // Seam (top edge of the active area) in the image, pixels from the top.
  const seam_px = cam.cy - cam.fx * div(screen_top_actual_m - c, D);
  const seam_pct = (100 * (seam_px + 0.5)) / cam.height; // top edge of the image at y = -0.5 (OpenCV convention)

  // Camera field of view at the TV plane.
  const field_at_tv_m: [number, number] = [div(D * cam.width, cam.fx), div(D * cam.height, cam.fx)];

  // Panel blur and minimum gaps.
  const tv_blur_px = tvBlurPx(g, ds, hw);
  const min_gap_2px_m = gapForBlur(th.tv_blur_min_px, ds, hw);
  const min_gap_3px_m = gapForBlur(th.tv_blur_target_px, ds, hw);
  const moire_verdict: MoireVerdict =
    tv_blur_px >= th.tv_blur_target_px ? "ok" : tv_blur_px >= th.tv_blur_min_px ? "borderline" : "risk";

  // Table: front edge projected on the TV plane.
  const table_on_tv_m = projectOnTV(c, a.table_height_m, a.camera_to_table_m, D);
  const table_hides_bottom = table_on_tv_m >= bottom;

  const side_extension_needed = field_at_tv_m[0] > tvWidth;

  const instructions = setupInstructions(a, hw, {
    D,
    seam_px,
    head_on_tv_m,
    screen_top_min_m,
    screen_top_actual_m,
    tv_blur_px,
    moire_verdict,
    table_on_tv_m,
    field_width_m: field_at_tv_m[0],
  });

  return {
    head_on_tv_m,
    screen_top_min_m,
    screen_top_actual_m,
    head_margin_on_tv_m,
    field_at_tv_m,
    seam_px,
    seam_pct,
    tv_blur_px,
    min_gap_2px_m,
    min_gap_3px_m,
    table_hides_bottom,
    table_on_tv_m,
    side_extension_needed,
    moire_verdict,
    instructions,
  };
}

// ---- Comparison with the Python implementation (POST /api/calculator)

export interface FieldDiff {
  field: string;
  local: number | boolean | string;
  server: number | boolean | string | undefined;
  diff: number | null;
  ok: boolean;
}

/** Numeric tolerance: absolute + relative (both implementations use double precision). */
export function numericallyClose(a: number, b: number, absTol = 1e-6, relTol = 1e-6): boolean {
  return Math.abs(a - b) <= absTol + relTol * Math.abs(b);
}

/**
 * Absolute tolerances per field (e.g. {default_abs: 0.001, seam_px: 0.5}) for rounded reference values,
 * as in tests/calculator_cases.json. Without them, the comparison is at double precision.
 */
export type Tolerances = Record<string, number>;

/** Field-by-field comparison of a local Result and the server response (instructions excluded: free text). */
export function compareResults(local: Result, server: Record<string, unknown>, tolerances?: Tolerances): FieldDiff[] {
  const close = (key: string, a: number, b: number): boolean => {
    if (!tolerances) return numericallyClose(a, b);
    const tol = tolerances[key] ?? tolerances.default_abs ?? 1e-6;
    return Math.abs(a - b) <= tol;
  };
  const rows: FieldDiff[] = [];
  for (const [key, value] of Object.entries(local)) {
    if (key === "instructions") continue;
    const s = server[key];
    if (Array.isArray(value)) {
      (value as number[]).forEach((v, i) => {
        const sv = Array.isArray(s) ? s[i] : undefined;
        const ok = typeof sv === "number" && close(key, v, sv);
        rows.push({
          field: `${key}[${i}]`,
          local: v,
          server: typeof sv === "number" ? sv : undefined,
          diff: typeof sv === "number" ? v - sv : null,
          ok,
        });
      });
    } else if (typeof value === "number") {
      const ok = typeof s === "number" && close(key, value, s);
      rows.push({ field: key, local: value, server: typeof s === "number" ? s : undefined, diff: typeof s === "number" ? value - s : null, ok });
    } else {
      const sv = typeof s === "boolean" || typeof s === "string" ? s : undefined;
      rows.push({ field: key, local: value as boolean | string, server: sv, diff: null, ok: s === value });
    }
  }
  return rows;
}
