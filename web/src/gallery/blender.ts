// Blender side of a scene in the gallery (pure, testable): status badge and preview image with its overlays.
// The preview (scene.blender.preview) is the CAMERA view rendered by Blender at the assumed pose of
// setup_assumptions (ARCHITECTURE.md §1 "Assumed pose"), full camera frame at any resolution: its overlays are
// computed from the configured assumptions (not from the gallery sliders) and scaled to the image size.
import { cameraForSize, estimatedCamera, poseFromAssumptions } from "../shared/camera";
import type { Scene } from "../shared/scene-types";
import type { GalleryConfig } from "./config";
import { computeOverlays, type Overlays } from "./overlays";

export type BlenderStatus = "blockout" | "draft" | "final";

export interface BlenderInfo {
  status: BlenderStatus | null;
  /** URL of the preview image, null when the scene has none */
  previewUrl: string | null;
  previewPath: string | null;
  loopFrames: number | null;
  fps: number | null;
}

const STATUSES: BlenderStatus[] = ["blockout", "draft", "final"];

/** Blender section of a scene, null when the scene has none. `baseUrl` = URL of the scene folder (ends with /). */
export function blenderInfo(scene: Scene, baseUrl: string): BlenderInfo | null {
  const b = scene.blender;
  if (!b || typeof b !== "object") return null;
  const status = STATUSES.includes(b.status as BlenderStatus) ? (b.status as BlenderStatus) : null;
  const path = typeof b.preview === "string" && b.preview.trim() ? b.preview.trim().replace(/^\.?\//, "") : null;
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) && v > 0 ? v : null);
  return {
    status,
    previewPath: path,
    previewUrl: path ? baseUrl + path.split("/").map(encodeURIComponent).join("/") : null,
    loopFrames: num(b.loop_frames),
    fps: num(b.fps),
  };
}

/** Overlays (seam, TV outline, presenter, table) of a camera-view image of `width` × `height` at the assumed pose. */
export function previewOverlays(cfg: GalleryConfig, width: number, height: number): Overlays {
  const full = estimatedCamera(cfg.camera.resolution_px[0], cfg.camera.resolution_px[1], cfg.camera.focal_px_estimate);
  const cam = cameraForSize(full, width, height);
  const pose = poseFromAssumptions(cfg.assumptions, {
    resolution_px: cfg.tv.resolution_px,
    active_area_m: cfg.tv.active_area_m,
    active_bottom_height_m: cfg.tv.active_bottom_height_m,
  });
  return computeOverlays(cam, pose, cfg, cfg.assumptions);
}
