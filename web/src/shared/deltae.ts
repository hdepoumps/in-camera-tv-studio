// CIE Lab and CIEDE2000 colour difference (ARCHITECTURE.md §2: encoded sRGB -> XYZ D65 -> Lab -> CIEDE2000).
// Same numbers as the Python reference `studio.color.delta_e` (colour-science): the IEC 61966-2-1 sRGB matrix (4
// decimals, as colour-science uses it) and the D65 white point of the CIE 1931 2° observer, xy = (0.3127, 0.3290).
// Pure functions, no DOM.
import { srgbToLinear } from "./colors";

export type Lab = [number, number, number];

/** sRGB (linear) -> XYZ, IEC 61966-2-1 (the matrix of colour.RGB_COLOURSPACES["sRGB"]). */
const RGB_TO_XYZ = [
  [0.4124, 0.3576, 0.1805],
  [0.2126, 0.7152, 0.0722],
  [0.0193, 0.1192, 0.9505],
] as const;

/** D65 white (CIE 1931 2°): XYZ of xy = (0.3127, 0.3290) with Y = 1. */
const WHITE_XY: [number, number] = [0.3127, 0.329];
const WHITE: [number, number, number] = [WHITE_XY[0] / WHITE_XY[1], 1, (1 - WHITE_XY[0] - WHITE_XY[1]) / WHITE_XY[1]];

const EPSILON = 216 / 24389;
const KAPPA = 24389 / 27;

function labF(t: number): number {
  return t > EPSILON ? Math.cbrt(t) : (KAPPA * t + 16) / 116;
}

/** Linear sRGB 0..1 -> CIE Lab (D65). */
export function linearRgbToLab(r: number, g: number, b: number): Lab {
  const M = RGB_TO_XYZ;
  const X = M[0][0] * r + M[0][1] * g + M[0][2] * b;
  const Y = M[1][0] * r + M[1][1] * g + M[1][2] * b;
  const Z = M[2][0] * r + M[2][1] * g + M[2][2] * b;
  const fx = labF(X / WHITE[0]);
  const fy = labF(Y / WHITE[1]);
  const fz = labF(Z / WHITE[2]);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

/** Encoded sRGB 0..1 -> CIE Lab (D65). */
export function srgbToLab(r: number, g: number, b: number): Lab {
  return linearRgbToLab(srgbToLinear(r), srgbToLinear(g), srgbToLinear(b));
}

/** 256-entry table: sRGB byte -> linear. */
const LINEAR8: Float64Array = (() => {
  const t = new Float64Array(256);
  for (let i = 0; i < 256; i++) t[i] = srgbToLinear(i / 255);
  return t;
})();

/** Encoded 8-bit sRGB -> CIE Lab (D65). */
export function srgb8ToLab(r: number, g: number, b: number): Lab {
  const c = (x: number) => LINEAR8[Math.max(0, Math.min(255, Math.round(x)))];
  return linearRgbToLab(c(r), c(g), c(b));
}

const DEG = Math.PI / 180;
const POW25_7 = Math.pow(25, 7);

/** CIEDE2000 (kL = kC = kH = 1), Sharma, Wu & Dalal (2005). */
export function deltaE2000(lab1: Lab, lab2: Lab): number {
  const [L1, a1, b1] = lab1;
  const [L2, a2, b2] = lab2;
  const C1 = Math.hypot(a1, b1);
  const C2 = Math.hypot(a2, b2);
  const Cm = (C1 + C2) / 2;
  const Cm7 = Math.pow(Cm, 7);
  const G = 0.5 * (1 - Math.sqrt(Cm7 / (Cm7 + POW25_7)));
  const a1p = (1 + G) * a1;
  const a2p = (1 + G) * a2;
  const C1p = Math.hypot(a1p, b1);
  const C2p = Math.hypot(a2p, b2);
  const hue = (b: number, a: number) => {
    if (b === 0 && a === 0) return 0;
    const h = Math.atan2(b, a) / DEG;
    return h < 0 ? h + 360 : h;
  };
  const h1p = hue(b1, a1p);
  const h2p = hue(b2, a2p);

  const dLp = L2 - L1;
  const dCp = C2p - C1p;
  let dhp = 0;
  if (C1p * C2p !== 0) {
    dhp = h2p - h1p;
    if (dhp > 180) dhp -= 360;
    else if (dhp < -180) dhp += 360;
  }
  const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin((dhp / 2) * DEG);

  const Lpm = (L1 + L2) / 2;
  const Cpm = (C1p + C2p) / 2;
  let hpm = h1p + h2p;
  if (C1p * C2p !== 0) {
    if (Math.abs(h1p - h2p) <= 180) hpm = (h1p + h2p) / 2;
    else hpm = h1p + h2p < 360 ? (h1p + h2p + 360) / 2 : (h1p + h2p - 360) / 2;
  }
  const T =
    1 -
    0.17 * Math.cos((hpm - 30) * DEG) +
    0.24 * Math.cos(2 * hpm * DEG) +
    0.32 * Math.cos((3 * hpm + 6) * DEG) -
    0.2 * Math.cos((4 * hpm - 63) * DEG);
  const dTheta = 30 * Math.exp(-Math.pow((hpm - 275) / 25, 2));
  const Cpm7 = Math.pow(Cpm, 7);
  const RC = 2 * Math.sqrt(Cpm7 / (Cpm7 + POW25_7));
  const Lm50 = (Lpm - 50) * (Lpm - 50);
  const SL = 1 + (0.015 * Lm50) / Math.sqrt(20 + Lm50);
  const SC = 1 + 0.045 * Cpm;
  const SH = 1 + 0.015 * Cpm * T;
  const RT = -Math.sin(2 * dTheta * DEG) * RC;
  const l = dLp / SL;
  const c = dCp / SC;
  const h = dHp / SH;
  return Math.sqrt(l * l + c * c + h * h + RT * c * h);
}

/** CIEDE2000 between two encoded 8-bit sRGB colours. */
export function deltaE2000Rgb8(a: [number, number, number], b: [number, number, number]): number {
  return deltaE2000(srgb8ToLab(a[0], a[1], a[2]), srgb8ToLab(b[0], b[1], b[2]));
}

export interface DeltaEStats {
  mean: number;
  max: number;
  /** 95th percentile, from a histogram with bins of `P95_BIN` ΔE (exact to that resolution) */
  p95: number;
  count: number;
  /** mean signed difference b − a in 8-bit codes per channel (R, G, B): a range or gamma error shows here */
  bias: [number, number, number];
}

/** Histogram resolution and range of the p95 estimate (ΔE units). */
const P95_BIN = 0.01;
const P95_RANGE = 100;
const P95_FRACTION = 0.95;

export interface CompareOptions {
  /** one pixel out of `step` in each direction (default 1: every pixel) */
  step?: number;
  /** called with (x, y, ΔE) for each compared pixel (heat maps) */
  onPixel?: (x: number, y: number, de: number) => void;
}

/**
 * ΔE2000 statistics between two RGBA images of the same size (alpha ignored), e.g. a decoded video frame against
 * its source PNG. Lab values are cached per colour (images have far fewer distinct colours than pixels).
 */
export function compareImages(
  a: Uint8ClampedArray | Uint8Array,
  b: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  opts: CompareOptions = {},
): DeltaEStats {
  if (a.length < width * height * 4 || b.length < width * height * 4) throw new Error("compareImages: buffer too small");
  const step = Math.max(1, Math.floor(opts.step ?? 1));
  const cache = new Map<number, Lab>();
  const lab = (buf: Uint8ClampedArray | Uint8Array, o: number): Lab => {
    const key = (buf[o] << 16) | (buf[o + 1] << 8) | buf[o + 2];
    let v = cache.get(key);
    if (!v) {
      v = srgb8ToLab(buf[o], buf[o + 1], buf[o + 2]);
      cache.set(key, v);
    }
    return v;
  };
  const bins = new Uint32Array(Math.ceil(P95_RANGE / P95_BIN) + 1);
  let sum = 0;
  let max = 0;
  let n = 0;
  const bias = [0, 0, 0];
  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      const o = (y * width + x) * 4;
      const de =
        a[o] === b[o] && a[o + 1] === b[o + 1] && a[o + 2] === b[o + 2] ? 0 : deltaE2000(lab(a, o), lab(b, o));
      sum += de;
      if (de > max) max = de;
      bins[Math.min(bins.length - 1, Math.floor(de / P95_BIN))]++;
      bias[0] += b[o] - a[o];
      bias[1] += b[o + 1] - a[o + 1];
      bias[2] += b[o + 2] - a[o + 2];
      n++;
      opts.onPixel?.(x, y, de);
    }
  }
  if (n === 0) return { mean: 0, max: 0, p95: 0, count: 0, bias: [0, 0, 0] };
  let acc = 0;
  let p95 = 0;
  const target = P95_FRACTION * n;
  for (let i = 0; i < bins.length; i++) {
    acc += bins[i];
    if (acc >= target) {
      p95 = (i + 1) * P95_BIN;
      break;
    }
  }
  return { mean: sum / n, max, p95: Math.min(p95, max), count: n, bias: [bias[0] / n, bias[1] / n, bias[2] / n] };
}
