import { describe, expect, it } from "vitest";
import studioYaml from "../../../config/studio.yaml?raw";
import { estimatedCamera, poseFromAssumptions } from "../shared/camera";
import type { LuminanceAnalysis } from "../shared/colors";
import { configFromFiles, deepMerge, parseSimpleYaml, parseYamlScalar } from "./config";
import { computeOverlays } from "./overlays";
import { luminanceVerdict } from "./verdict";

const cfg = configFromFiles(studioYaml);

describe("gallery config", () => {
  it("reads the YAML subset of config/studio.yaml", () => {
    expect(cfg.tv.active_area_m).toEqual([1.66, 0.934]);
    expect(cfg.tv.active_bottom_height_m).toBeCloseTo(0.53);
    expect(cfg.camera.resolution_px[1]).toBeGreaterThan(cfg.camera.resolution_px[0]); // portrait
    expect(cfg.assumptions.camera_to_presenter_m).toBeGreaterThan(0);
    expect(cfg.scenes.min_lstar).toBeGreaterThan(0);
    expect(cfg.source).toBe("file");
  });

  it("parses scalars, inline lists and mappings, and merges overrides", () => {
    expect(parseYamlScalar("[1, 2.5, -3]")).toEqual([1, 2.5, -3]);
    expect(parseYamlScalar('{a: 1, b: "x # y"}')).toEqual({ a: 1, b: "x # y" });
    const raw = parseSimpleYaml("a:\n  b: 1   # comment\n  c: [1, 2]\nd: null\n");
    expect(raw).toEqual({ a: { b: 1, c: [1, 2] }, d: null });
    expect(deepMerge(raw, { a: { b: 2 } })).toEqual({ a: { b: 2, c: [1, 2] }, d: null });
  });
});

describe("overlays", () => {
  const a = cfg.assumptions;
  const cam = estimatedCamera(cfg.camera.resolution_px[0], cfg.camera.resolution_px[1], cfg.camera.focal_px_estimate);
  const pose = poseFromAssumptions(a, {
    resolution_px: cfg.tv.resolution_px,
    active_area_m: cfg.tv.active_area_m,
    active_bottom_height_m: cfg.tv.active_bottom_height_m,
  });
  const o = computeOverlays(cam, pose, cfg);

  it("places the seam in the upper part and the head just below it", () => {
    expect(o.seamY).toBeGreaterThan(0);
    expect(o.seamY).toBeLessThan(cam.height / 2);
    expect(o.headTopY).toBeGreaterThan(o.seamY);
    expect(o.seam[0][1]).toBeCloseTo(o.seam[1][1], 6); // level camera: horizontal seam
  });

  it("hides a band at the bottom with the table", () => {
    const edgeY = (o.tableEdge[0][1] + o.tableEdge[1][1]) / 2;
    expect(edgeY).toBeGreaterThan(o.headTopY);
    expect(edgeY).toBeLessThan(cam.height);
    expect(o.tableBand[2][1]).toBeCloseTo(cam.height - 0.5);
  });

  it("draws a symmetric silhouette", () => {
    const xs = o.silhouette.map((p) => p[0]);
    expect(Math.min(...xs) + Math.max(...xs)).toBeCloseTo(cam.width - 1, 3);
  });
});

describe("luminance verdict", () => {
  const base: LuminanceAnalysis = { meanLstar: 75, minLstar: 50, fractionBelow: 0, histogram: [] };
  it("is green, orange or red from the configured thresholds", () => {
    expect(luminanceVerdict(base, cfg.scenes).verdict).toBe("green");
    expect(luminanceVerdict({ ...base, fractionBelow: cfg.scenes.max_dark_fraction / 2 }, cfg.scenes).verdict).toBe(
      "orange",
    );
    expect(luminanceVerdict({ ...base, fractionBelow: cfg.scenes.max_dark_fraction * 2 }, cfg.scenes).verdict).toBe(
      "red",
    );
    const dark = luminanceVerdict({ ...base, meanLstar: cfg.scenes.min_mean_lstar - 1 }, cfg.scenes);
    expect(dark.verdict).toBe("red");
    expect(dark.reasons).toHaveLength(1);
  });
});
