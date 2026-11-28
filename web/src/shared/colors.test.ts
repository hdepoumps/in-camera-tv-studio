import { describe, expect, it } from "vitest";
import {
  analyzeLuminance,
  gradientColor,
  hexToLstar,
  hexToRgb8,
  linearToSrgb,
  lstarFromRgb8,
  rgb8ToHex,
  srgbToLinear,
} from "./colors";

describe("colors", () => {
  it("hexToRgb8 / rgb8ToHex", () => {
    expect(hexToRgb8("#1a2b3c")).toEqual([0x1a, 0x2b, 0x3c]);
    expect(hexToRgb8("FFF")).toEqual([255, 255, 255]);
    expect(rgb8ToHex(26, 43, 60)).toBe("#1a2b3c");
    expect(() => hexToRgb8("#12345")).toThrow();
  });

  it("L*: black 0, white 100, #777777 close to 50", () => {
    expect(hexToLstar("#000000")).toBe(0);
    expect(hexToLstar("#ffffff")).toBeCloseTo(100, 9);
    expect(Math.abs(hexToLstar("#777777") - 50)).toBeLessThan(0.1);
    expect(hexToLstar("#777777")).toBeCloseTo(50.0, 0);
    expect(lstarFromRgb8(128, 128, 128)).toBeCloseTo(53.585, 2);
  });

  it("sRGB round trip is exact on the 256 levels", () => {
    for (let i = 0; i < 256; i++) expect(Math.round(linearToSrgb(srgbToLinear(i / 255)) * 255)).toBe(i);
  });

  it("analyzeLuminance", () => {
    // 4 pixels: black, white, #777777, #777777
    const rgba = new Uint8ClampedArray([0, 0, 0, 255, 255, 255, 255, 255, 119, 119, 119, 255, 119, 119, 119, 255]);
    const a = analyzeLuminance(rgba, { thresholdLstar: 30 });
    expect(a.minLstar).toBe(0);
    expect(a.fractionBelow).toBeCloseTo(0.25, 12);
    expect(a.meanLstar).toBeCloseTo((0 + 100 + 2 * hexToLstar("#777777")) / 4, 9);
    expect(a.histogram.length).toBe(100);
    expect(a.histogram.reduce((s, x) => s + x, 0)).toBe(4);
    expect(a.histogram[0]).toBe(1);
    expect(a.histogram[99]).toBe(1);
    expect(a.histogram[50]).toBe(2);
    const b = analyzeLuminance(rgba, { thresholdLstar: 30, step: 2 }); // pixels 0 and 2
    expect(b.histogram.reduce((s, x) => s + x, 0)).toBe(2);
    expect(b.fractionBelow).toBeCloseTo(0.5, 12);
    // no threshold given: nothing is hard-coded, the fraction is undefined
    expect(Number.isNaN(analyzeLuminance(rgba).fractionBelow)).toBe(true);
    expect(Number.isNaN(analyzeLuminance(new Uint8ClampedArray(0)).meanLstar)).toBe(true);
  });

  it("gradientColor follows ARCHITECTURE.md §1", () => {
    const bottom = "#204060";
    const top = "#a0c0e0";
    // horizon: elevation 0 -> s = 0.5
    const h = gradientColor([0, 0, -1], bottom, top);
    expect(h[0]).toBeCloseTo((0x20 + 0xa0) / 2 / 255, 12);
    expect(h[2]).toBeCloseTo((0x60 + 0xe0) / 2 / 255, 12);
    // elevation >= 30 deg -> top, <= -30 deg -> bottom
    const up = gradientColor([0, Math.sin(Math.PI / 4), -Math.cos(Math.PI / 4)], bottom, top);
    expect(up.map((x) => Math.round(x * 255))).toEqual(hexToRgb8(top));
    const down = gradientColor([0, -1, 0], bottom, top);
    expect(down.map((x) => Math.round(x * 255))).toEqual(hexToRgb8(bottom));
    // elevation 15 deg -> s = 0.75, direction not normalised
    const e = (15 * Math.PI) / 180;
    const q = gradientColor([0, 3 * Math.sin(e), -3 * Math.cos(e)], bottom, top);
    expect(q[1]).toBeCloseTo((0x40 + (0xc0 - 0x40) * 0.75) / 255, 12);
  });
});
