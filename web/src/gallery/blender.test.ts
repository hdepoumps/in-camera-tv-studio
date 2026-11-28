// Blender status / preview of the gallery, the production config rule and the French catalog of the gallery.
import { describe, expect, it } from "vitest";
import studioYaml from "../../../config/studio.yaml?raw";
import fr from "../../../locales/fr/gallery.json";
import configSource from "./config.ts?raw";
import { collectUiStrings, placeholders } from "../calculator/uiStrings";
import { cameraForSize, estimatedCamera, poseFromAssumptions } from "../shared/camera";
import type { Scene } from "../shared/scene-types";
import { blenderInfo, previewOverlays } from "./blender";
import { configFromFiles } from "./config";
import { computeOverlays } from "./overlays";

const cfg = configFromFiles(studioYaml);

const sources = import.meta.glob(["./*.ts", "!./*.test.ts"], { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;

function scene(blender?: Scene["blender"]): Scene {
  return {
    version: 1,
    id: "test",
    name: "Test",
    brand: "neutral",
    description: "",
    palette: {},
    background: { type: "color", top: "#aaaaaa" },
    lights: [],
    key_light: { direction: [0, 0, 1], color_temperature_k: 5600 },
    objects: [],
    blender,
  };
}

const BLENDER: NonNullable<Scene["blender"]> = {
  blend: "scene.blend",
  build: "build.py",
  loop_frames: 250,
  fps: 25,
  relight: { key_light: "KEY_LIGHT", world: true },
  preview: "preview.png",
  status: "draft",
};

describe("Blender section", () => {
  it("is absent for a three.js-only scene", () => {
    expect(blenderInfo(scene(), "/scene-files/test/")).toBeNull();
  });

  it("gives the status and the preview URL under the scene folder", () => {
    expect(blenderInfo(scene(BLENDER), "/scene-files/test/")).toEqual({
      status: "draft",
      previewUrl: "/scene-files/test/preview.png",
      previewPath: "preview.png",
      loopFrames: 250,
      fps: 25,
    });
    const b = blenderInfo(scene({ ...BLENDER, status: undefined, preview: "./renders/pré view.png" }), "/s/");
    expect(b?.status).toBeNull();
    expect(b?.previewUrl).toBe("/s/renders/pr%C3%A9%20view.png");
    expect(blenderInfo(scene({ ...BLENDER, preview: undefined }), "/s/")?.previewUrl).toBeNull();
  });

  it("computes the preview overlays at the assumed pose, scaled to the image", () => {
    const [cw, ch] = cfg.camera.resolution_px;
    const full = previewOverlays(cfg, cw, ch);
    const cam = estimatedCamera(cw, ch, cfg.camera.focal_px_estimate);
    const pose = poseFromAssumptions(cfg.assumptions, { ...cfg.tv });
    expect(full).toEqual(computeOverlays(cam, pose, cfg, cfg.assumptions));
    // half-size preview: the same overlays at half scale (pixel centres: (x + 0.5) / 2 − 0.5)
    const half = previewOverlays(cfg, cw / 2, ch / 2);
    expect(half.seamY).toBeCloseTo((full.seamY + 0.5) / 2 - 0.5, 6);
    expect(half).toEqual(computeOverlays(cameraForSize(cam, cw / 2, ch / 2), pose, cfg, cfg.assumptions));
  });
});

describe("gallery configuration in production", () => {
  it("bundles studio.yaml only; local.yaml is read in development only", () => {
    expect(configSource).not.toMatch(/config\/\*\.yaml/);
    expect(configSource).toMatch(/if \(!import\.meta\.env\.DEV\) return undefined;\s*const loaders = import\.meta\.glob\("\.\.\/\.\.\/\.\.\/config\/local\.yaml"/);
    expect(configSource).not.toMatch(/local\.yaml", \{[^}]*eager/);
  });
});

describe("French catalog of the gallery", () => {
  const catalog = fr as Record<string, string>;
  const keys = collectUiStrings(Object.values(sources), ["Cartes sur Table", "Fanfa"]);
  it.each(keys)("translates %s", (key) => {
    expect(catalog[key], key).toBeTypeOf("string");
    expect(placeholders(catalog[key])).toEqual(placeholders(key));
  });
});
