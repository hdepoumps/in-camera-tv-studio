// Reference values computed with the Python reference (studio.color.delta_e, colour-science 0.4.7).
import { describe, expect, it } from "vitest";
import { compareImages, deltaE2000, deltaE2000Rgb8, srgb8ToLab, srgbToLab, type Lab } from "./deltae";

const LAB_REFERENCE: [[number, number, number], Lab][] = [
  [[0, 0, 0], [0, 0, 0]],
  [[255, 255, 255], [100.0, 0.00772827, 0.00353528]],
  [[128, 128, 128], [53.58501345, 0.00463596, 0.00212071]],
  [[255, 0, 0], [53.23288179, 80.11117774, 67.22370367]],
  [[0, 255, 0], [87.73703347, -86.182855, 83.18783466]],
  [[0, 0, 255], [32.30258667, 79.19808023, -107.8503557]],
  [[200, 150, 100], [65.75812596, 12.76420462, 33.5652178]],
  [[12, 34, 56], [12.65718955, 0.12670836, -16.83129489]],
  [[250, 240, 10], [92.86805026, -16.35294957, 90.45484483]],
  [[90, 200, 230], [75.57271824, -22.67529932, -24.28344599]],
];

const DE_REFERENCE: [[number, number, number], [number, number, number], number][] = [
  [[128, 128, 128], [129, 128, 128], 0.5749833437691577],
  [[200, 150, 100], [198, 152, 101], 1.347146080378692],
  [[255, 0, 0], [250, 10, 5], 0.9391499915228335],
  [[12, 34, 56], [14, 30, 60], 5.091691597779785],
  [[90, 200, 230], [100, 190, 220], 2.9708993217677793],
  [[255, 255, 255], [0, 0, 0], 100.00000073400935],
  [[128, 64, 192], [130, 60, 190], 0.9678105807171853],
  [[50, 50, 50], [50, 50, 52], 1.4070233080278],
];

describe("sRGB -> Lab (D65)", () => {
  it.each(LAB_REFERENCE)("matches colour-science for %j", (rgb, lab) => {
    const got = srgb8ToLab(...rgb);
    for (let i = 0; i < 3; i++) expect(got[i]).toBeCloseTo(lab[i], 5);
  });
  it("accepts encoded floats", () => {
    const got = srgbToLab(200 / 255, 150 / 255, 100 / 255);
    expect(got[0]).toBeCloseTo(65.75812596, 6);
  });
});

describe("CIEDE2000", () => {
  it.each(DE_REFERENCE)("matches studio.color.delta_e for %j vs %j", (a, b, de) => {
    expect(deltaE2000Rgb8(a, b)).toBeCloseTo(de, 5);
  });
  it("is symmetric and zero for identical colours", () => {
    const a: Lab = [50, 2.5, 0];
    const b: Lab = [50, 0, -2.5];
    expect(deltaE2000(a, b)).toBeCloseTo(deltaE2000(b, a), 12);
    expect(deltaE2000(a, a)).toBe(0);
  });
  // Sharma, Wu & Dalal (2005), table 1: a few published pairs (Lab given directly).
  it("matches published CIEDE2000 test data", () => {
    expect(deltaE2000([50, 2.6772, -79.7751], [50, 0, -82.7485])).toBeCloseTo(2.0425, 4);
    expect(deltaE2000([50, 2.5, 0], [73, 25, -18])).toBeCloseTo(27.1492, 4);
    expect(deltaE2000([2.0776, 0.0795, -1.135], [0.9033, -0.0636, -0.5514])).toBeCloseTo(0.9082, 4);
  });
});

describe("image comparison", () => {
  const w = 4;
  const h = 3;
  const solid = (r: number, g: number, b: number) => {
    const a = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) a.set([r, g, b, 255], i * 4);
    return a;
  };

  it("gives zero for identical images", () => {
    const s = compareImages(solid(10, 200, 30), solid(10, 200, 30), w, h);
    expect(s).toEqual({ mean: 0, max: 0, p95: 0, count: 12, bias: [0, 0, 0] });
  });

  it("reports mean, max, p95 and the per-channel bias", () => {
    const a = solid(128, 128, 128);
    const b = solid(128, 128, 128);
    b[0] = 129; // one pixel differs by one code in red
    const s = compareImages(a, b, w, h);
    expect(s.max).toBeCloseTo(0.5749833437691577, 5);
    expect(s.mean).toBeCloseTo(0.5749833437691577 / 12, 6);
    expect(s.p95).toBeLessThanOrEqual(s.max);
    expect(s.bias[0]).toBeCloseTo(1 / 12, 9);
    expect(s.bias[1]).toBe(0);
  });

  it("subsamples with step and visits the compared pixels", () => {
    const seen: [number, number][] = [];
    const s = compareImages(solid(0, 0, 0), solid(0, 0, 0), w, h, { step: 2, onPixel: (x, y) => seen.push([x, y]) });
    expect(s.count).toBe(4);
    expect(seen).toEqual([
      [0, 0],
      [2, 0],
      [0, 2],
      [2, 2],
    ]);
  });

  it("computes the p95 to the histogram resolution", () => {
    const a = solid(128, 128, 128);
    const b = solid(128, 128, 128);
    // 12 pixels: 11 equal, 1 very different -> p95 lands on the last pixel (index 11.4 of 12)
    b.set([0, 0, 0], 0);
    const s = compareImages(a, b, w, h);
    expect(s.p95).toBeCloseTo(s.max, 1);
  });
});
