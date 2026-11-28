// Setup Calculator regression tests (worked example of the project brief) and cross-check with the Python cases.
import { describe, expect, it } from "vitest";
import {
  compareResults,
  compute,
  gapForBlur,
  projectToImage,
  tvBlurPx,
  type Assumptions,
  type CalcHardware,
  type Tolerances,
} from "./calc";
import { fromServerConfig } from "./config";
import { assumptionsBody, unwrapServerResult } from "./Comparison";

// Test data built here (copy of config/studio.yaml), not read from the server.
const hardware: CalcHardware = {
  tv: { resolution_px: [3840, 2160], active_area_m: [1.66, 0.934], active_bottom_height_m: 0.53, bezel_m: 0.008 },
  camera: { resolution_px: [1080, 1920], focal_mm_equiv: 60, aperture_equiv: 6.3, focal_px_estimate: 3200 },
  thresholds: { tv_blur_min_px: 2.0, tv_blur_target_px: 3.0, head_margin_px: 40 },
};

const example: Assumptions = {
  camera_height_m: 1.15,
  camera_to_presenter_m: 2.0,
  presenter_to_screen_m: 0.6,
  head_top_height_m: 1.37,
  head_margin_m: 0.05,
  table_height_m: 0.75,
  camera_to_table_m: 1.7,
};

/** Hardware whose active-area top is at `top` m (the bottom moves, the panel height is kept). */
function withScreenTop(top: number): CalcHardware {
  return { ...hardware, tv: { ...hardware.tv, active_bottom_height_m: top - hardware.tv.active_area_m[1] } };
}

describe("worked example of the brief (60 cm gap)", () => {
  const r = compute(example, hardware);

  it("projects the head to ~1.436 m and needs a screen top of ~1.486 m", () => {
    expect(r.head_on_tv_m).toBeCloseTo(1.436, 3);
    expect(r.screen_top_min_m).toBeCloseTo(1.486, 3);
  });

  it("gives a field of ~0.8775 x 1.56 m at the TV plane, without side extension", () => {
    expect(r.field_at_tv_m[0]).toBeCloseTo(0.8775, 4);
    expect(r.field_at_tv_m[1]).toBeCloseTo(1.56, 4);
    expect(r.side_extension_needed).toBe(false);
  });

  it("gives a panel blur of ~6.8 TV px and an ok moire verdict", () => {
    expect(r.tv_blur_px).toBeGreaterThan(6.7);
    expect(r.tv_blur_px).toBeLessThan(6.9);
    expect(r.moire_verdict).toBe("ok");
  });

  it("puts the seam at ~546 px (~28 %) with an actual screen top of 1.486 m", () => {
    const r2 = compute(example, withScreenTop(1.486));
    expect(r2.screen_top_actual_m).toBeCloseTo(1.486, 9);
    expect(Math.abs(r2.seam_px - 546)).toBeLessThanOrEqual(3);
    expect(r2.seam_pct).toBeGreaterThan(27.5);
    expect(r2.seam_pct).toBeLessThan(29);
    expect(r2.head_margin_on_tv_m).toBeCloseTo(0.05, 6);
    // Percentage measured from the top edge of the image (y = -0.5, OpenCV convention), like the Python calculator.
    expect(r2.seam_pct).toBeCloseTo((100 * (r2.seam_px + 0.5)) / 1920, 9);
  });

  it("reports a screen top too low with the configured height (1.464 m < 1.486 m)", () => {
    expect(r.screen_top_actual_m).toBeCloseTo(1.464, 6);
    expect(r.instructions.some((i) => i.text.startsWith("The head projects to"))).toBe(true);
    const raiseTv = r.instructions.find((x) => x.text === "Raise the TV by {cm} cm");
    expect(raiseTv?.params?.cm).toBe(3);
  });
});

describe("panel blur and minimum gaps", () => {
  it("g = 0.18 m gives ~2.05 px and g = 0.26 m ~2.95 px", () => {
    expect(Math.abs(tvBlurPx(0.18, 2.0, hardware) - 2.05)).toBeLessThan(0.03);
    expect(Math.abs(tvBlurPx(0.26, 2.0, hardware) - 2.95)).toBeLessThan(0.03);
  });

  it("verdicts: 0.18 m borderline, 0.26 m borderline, 0.30 m ok, 0.10 m risk", () => {
    const v = (g: number) => compute({ ...example, presenter_to_screen_m: g }, hardware).moire_verdict;
    expect(v(0.18)).toBe("borderline");
    expect(v(0.26)).toBe("borderline");
    expect(v(0.3)).toBe("ok");
    expect(v(0.1)).toBe("risk");
  });

  it("minimum gaps (~18 and ~26 cm) invert the blur formula exactly", () => {
    const r = compute(example, hardware);
    expect(r.min_gap_2px_m).toBeCloseTo(0.176, 3);
    expect(r.min_gap_3px_m).toBeCloseTo(0.264, 3);
    expect(tvBlurPx(r.min_gap_2px_m, 2.0, hardware)).toBeCloseTo(2.0, 9);
    expect(tvBlurPx(gapForBlur(3.0, 2.0, hardware), 2.0, hardware)).toBeCloseTo(3.0, 9);
  });

  it("a moire risk gives a 'move the chair back' instruction that reaches the target", () => {
    const g = 0.1;
    const r = compute({ ...example, presenter_to_screen_m: g }, hardware);
    const ins = r.instructions.find((i) => i.text.startsWith("Move the chair back"));
    expect(ins).toBeDefined();
    const cm = ins!.params!.cm;
    // Camera and TV fixed: D constant, the presenter moves towards the camera by cm.
    const D = example.camera_to_presenter_m + g;
    const g2 = g + cm / 100;
    expect(tvBlurPx(g2, D - g2, hardware)).toBeGreaterThanOrEqual(3.0);
    expect(tvBlurPx(g2 - 0.01, D - g2 + 0.01, hardware)).toBeLessThan(3.0);
  });
});

describe("table, seam and projection consistency", () => {
  it("the configured table hides the bottom of the screen", () => {
    const r = compute({ ...example, presenter_to_screen_m: 0.35 }, hardware);
    expect(r.table_on_tv_m).toBeCloseTo(1.15 + (0.75 - 1.15) * (2.35 / 1.7), 9);
    expect(r.table_hides_bottom).toBe(true);
  });

  it("a table too low no longer hides the bottom and gives an instruction", () => {
    const r = compute({ ...example, table_height_m: 0.4 }, hardware);
    expect(r.table_hides_bottom).toBe(false);
    expect(r.instructions.some((i) => i.text === "The table does not hide the bottom of the screen: raise it by {cm} cm")).toBe(true);
  });

  it("the seam matches the pinhole projection of the active-area top", () => {
    const r = compute(example, hardware);
    const [, v] = projectToImage(hardware, example.camera_height_m, 0, r.screen_top_actual_m, 2.6);
    expect(v).toBeCloseTo(r.seam_px, 9);
  });

  it("a far camera widens the field beyond the TV (side extension)", () => {
    const r = compute({ ...example, camera_to_presenter_m: 5.0 }, hardware);
    expect(r.field_at_tv_m[0]).toBeGreaterThan(1.66);
    expect(r.side_extension_needed).toBe(true);
  });

  it("a correct setup gives the single 'setup is fine' instruction", () => {
    const r = compute({ ...example, presenter_to_screen_m: 0.35, head_top_height_m: 1.3 }, hardware);
    expect(r.instructions.map((i) => i.text)).toEqual(["Setup OK: seam, head margin, table and moire are all fine."]);
  });

  it("no NaN with sliders at zero", () => {
    const r = compute({ ...example, camera_to_presenter_m: 0, presenter_to_screen_m: 0, camera_to_table_m: 0 }, hardware);
    for (const [key, val] of Object.entries(r)) {
      if (typeof val === "number") expect(Number.isNaN(val), key).toBe(false);
    }
  });
});

describe("server configuration and comparison", () => {
  it("reads defaults from a serialized Config and reports missing fields", () => {
    const cfg = fromServerConfig({
      hardware: { tv: { ...hardware.tv, active_bottom_height_m: 0.6 }, camera: hardware.camera },
      thresholds: hardware.thresholds,
      setup_assumptions: example,
      ui: { locale: "fr" },
    });
    expect(cfg.hardware.tv.active_bottom_height_m).toBe(0.6);
    expect(cfg.assumptions.presenter_to_screen_m).toBe(0.6);
    expect(cfg.missing).toEqual([]);
    expect(cfg.locale).toBe("fr");
    const partial = fromServerConfig({ config: { hardware: {}, thresholds: {}, setup_assumptions: {} } });
    expect(partial.missing).toContain("hardware.tv.active_area_m");
  });

  it("sends exactly the SetupAssumptions fields", () => {
    expect(Object.keys(assumptionsBody({ ...example, extra: 1 } as Assumptions)).sort()).toEqual(Object.keys(example).sort());
  });

  it("accepts an identical result and flags a differing field", () => {
    const r = compute(example, hardware);
    const server: Record<string, unknown> = unwrapServerResult({ result: JSON.parse(JSON.stringify(r)) });
    expect(compareResults(r, server).every((l) => l.ok)).toBe(true);
    server.seam_px = (server.seam_px as number) + 1;
    server.moire_verdict = "risk";
    const ko = compareResults(r, server)
      .filter((l) => !l.ok)
      .map((l) => l.field);
    expect(ko).toEqual(["seam_px", "moire_verdict"]);
  });
});

// Cases written by the Python calculator tests (tests/calculator_cases.json), when present.
const caseFiles = import.meta.glob("../../../tests/calculator_cases.json", { eager: true, import: "default" }) as Record<
  string,
  unknown
>;
const caseData = Object.values(caseFiles)[0];

function caseList(data: unknown): Record<string, unknown>[] {
  if (Array.isArray(data)) return data as Record<string, unknown>[];
  if (data && typeof data === "object" && Array.isArray((data as Record<string, unknown>).cases)) {
    return (data as Record<string, unknown>).cases as Record<string, unknown>[];
  }
  return [];
}

function caseHardware(c: Record<string, unknown>): CalcHardware {
  const h = c.hardware as Record<string, unknown> | undefined;
  if (h && typeof h === "object" && "tv" in h && "camera" in h && ("thresholds" in h || c.thresholds)) {
    return fromServerConfig({ hardware: h, thresholds: (h.thresholds ?? c.thresholds) as unknown }).hardware;
  }
  if (c.config && typeof c.config === "object") return fromServerConfig(c.config).hardware;
  return hardware;
}

describe.skipIf(caseData === undefined)("cases from the Python calculator (tests/calculator_cases.json)", () => {
  const cases = caseList(caseData);
  const tolerances = ((caseData as Record<string, unknown> | undefined)?.tolerances ?? { default_abs: 1e-6 }) as Tolerances;
  it("contains at least one case", () => {
    expect(cases.length).toBeGreaterThan(0);
  });
  cases.forEach((c, i) => {
    it(`case ${String(c.name ?? i)} matches`, () => {
      const assumptions = (c.assumptions ?? c.inputs) as Assumptions;
      const expected = unwrapServerResult(c.expected ?? c.result ?? c.output);
      const result = compute(assumptions, caseHardware(c));
      const rows = compareResults(result, expected, tolerances).filter((r) => r.server !== undefined);
      expect(rows.length).toBeGreaterThan(0);
      expect(rows.filter((r) => !r.ok)).toEqual([]);
      // Same English templates as the Python calculator, in the same order.
      if (Array.isArray(c.instruction_texts)) expect(result.instructions.map((x) => x.text)).toEqual(c.instruction_texts);
    });
  });
});
