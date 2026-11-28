// Colour and luminance helpers (ARCHITECTURE.md §2). Pure functions, no three.js.
// Encoded sRGB -> linear (IEC 61966-2-1) -> relative luminance Y (Rec. 709 / D65 primaries) -> CIE 1976 L*.

/** "#rrggbb" or "#rgb" (leading # optional) -> [r, g, b] integers 0..255. */
export function hexToRgb8(hex: string): [number, number, number] {
  let h = hex.trim().replace(/^#/, "");
  if (/^[0-9a-fA-F]{3}$/.test(h))
    h = h
      .split("")
      .map((c) => c + c)
      .join("");
  if (!/^[0-9a-fA-F]{6}$/.test(h)) throw new Error(`Invalid hex colour: "${hex}"`);
  const n = parseInt(h, 16);
  return [(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff];
}

/** [r, g, b] 0..255 -> "#rrggbb" (values rounded and clamped). */
export function rgb8ToHex(r: number, g: number, b: number): string {
  const f = (x: number) =>
    Math.max(0, Math.min(255, Math.round(x)))
      .toString(16)
      .padStart(2, "0");
  return `#${f(r)}${f(g)}${f(b)}`;
}

/** sRGB decode: encoded value 0..1 -> linear 0..1. */
export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** sRGB encode: linear 0..1 -> encoded value 0..1. */
export function linearToSrgb(c: number): number {
  return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

/** 256-entry table: sRGB byte -> linear. */
const LINEAR_TABLE: Float64Array = (() => {
  const t = new Float64Array(256);
  for (let i = 0; i < 256; i++) t[i] = srgbToLinear(i / 255);
  return t;
})();

const LAB_EPSILON = 216 / 24389; // (6/29)^3
const LAB_KAPPA = 24389 / 27;

/** Relative luminance Y (0..1) -> CIE L* (0..100). */
export function lstarFromY(Y: number): number {
  return Y > LAB_EPSILON ? 116 * Math.cbrt(Y) - 16 : LAB_KAPPA * Y;
}

/** Relative luminance Y of an 8-bit sRGB colour. */
export function yFromRgb8(r: number, g: number, b: number): number {
  const L = (x: number) => LINEAR_TABLE[Math.max(0, Math.min(255, Math.round(x)))];
  return 0.2126 * L(r) + 0.7152 * L(g) + 0.0722 * L(b);
}

/** CIE L* of an 8-bit sRGB colour. */
export function lstarFromRgb8(r: number, g: number, b: number): number {
  return lstarFromY(yFromRgb8(r, g, b));
}

/** CIE L* of an sRGB hex colour. */
export function hexToLstar(hex: string): number {
  const [r, g, b] = hexToRgb8(hex);
  return lstarFromRgb8(r, g, b);
}

/**
 * Gradient background colour (ARCHITECTURE.md §1) for a ray direction in the TV frame:
 * s = clamp((elevation_deg + 30) / 60, 0, 1), elevation = asin(d_y) of the unit ray, colour = mix(bottom, top, s)
 * interpolated in ENCODED sRGB. Returns encoded sRGB 0..1. Reference for the GLSL shader in scene.ts.
 */
export function gradientColor(
  direction: [number, number, number],
  bottomHex: string,
  topHex: string,
): [number, number, number] {
  const n = Math.hypot(direction[0], direction[1], direction[2]);
  if (!(n > 0)) throw new Error("gradientColor: zero direction");
  const dy = Math.max(-1, Math.min(1, direction[1] / n));
  const elevationDeg = (Math.asin(dy) * 180) / Math.PI;
  const s = Math.max(0, Math.min(1, (elevationDeg + 30) / 60));
  const b = hexToRgb8(bottomHex);
  const t = hexToRgb8(topHex);
  return [0, 1, 2].map((i) => (b[i] + (t[i] - b[i]) * s) / 255) as [number, number, number];
}

export interface LuminanceAnalysis {
  meanLstar: number;
  minLstar: number;
  /** share (0..1) of the analysed pixels below opts.thresholdLstar; NaN when no threshold was given */
  fractionBelow: number;
  /** 100 bins of width 1 in L*: [0,1), [1,2), ..., [99,100] */
  histogram: number[];
}

/**
 * Luminance analysis of an 8-bit RGBA image (alpha ignored).
 * `step`: one pixel out of `step` is analysed (linear scan), default 1.
 * `thresholdLstar`: must come from the config (`scenes.min_lstar`); without it `fractionBelow` is NaN
 * (no threshold is hard-coded here).
 */
export function analyzeLuminance(
  rgba: Uint8ClampedArray,
  opts?: { thresholdLstar?: number; step?: number },
): LuminanceAnalysis {
  const threshold = opts?.thresholdLstar;
  const step = Math.max(1, Math.floor(opts?.step ?? 1));
  const nPixels = Math.floor(rgba.length / 4);
  const histogram = new Array<number>(100).fill(0);
  let sum = 0;
  let min = Infinity;
  let below = 0;
  let n = 0;
  for (let i = 0; i < nPixels; i += step) {
    const o = i * 4;
    const Y = 0.2126 * LINEAR_TABLE[rgba[o]] + 0.7152 * LINEAR_TABLE[rgba[o + 1]] + 0.0722 * LINEAR_TABLE[rgba[o + 2]];
    const L = lstarFromY(Y);
    sum += L;
    if (L < min) min = L;
    if (threshold !== undefined && L < threshold) below++;
    histogram[Math.max(0, Math.min(99, Math.floor(L)))]++;
    n++;
  }
  if (n === 0) return { meanLstar: NaN, minLstar: NaN, fractionBelow: NaN, histogram };
  return {
    meanLstar: sum / n,
    minLstar: min,
    fractionBelow: threshold === undefined ? NaN : below / n,
    histogram,
  };
}
