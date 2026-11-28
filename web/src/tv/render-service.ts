// TV page render service: render.request -> offscreen render (colour + depth) -> POST /api/render/{job_id}.
import * as THREE from "three";
import type { CameraModel, MessageToTV, TVInfo, TVPose, View } from "../shared/protocol";
import { cameraForSize, createCameraViewCamera, createTVViewCamera, depthPlanes, rtMatrices } from "../shared/camera";
import { buildScene, disposeScene, loadScene, sceneBox } from "../shared/scene";
import { createOffscreenRenderer, depthToLittleEndian, encodePng, renderView } from "../shared/render";
import { getConfig, tvInfoOrConfig } from "./config";

type RenderRequest = Extract<MessageToTV, { type: "render.request" }>;

export function sceneUrl(sceneId: string): string {
  return `/api/scenes/${encodeURIComponent(sceneId)}`;
}

export function sceneFilesBase(sceneId: string): string {
  return `/scene-files/${encodeURIComponent(sceneId)}/`;
}

/** three camera of the requested view. */
export function cameraForView(
  view: View,
  cam: CameraModel,
  pose: TVPose,
  tv: TVInfo,
  width: number,
  height: number,
  near: number,
  far: number,
  marginPx = 0,
): THREE.PerspectiveCamera {
  return view === "tv"
    ? createTVViewCamera(pose, tv, near, far, marginPx)
    : createCameraViewCamera(cameraForSize(cam, width, height), pose, near, far);
}

export class RenderService {
  private renderer: THREE.WebGLRenderer | null = null;
  private queue: Promise<void> = Promise.resolve();

  /** Queue the request (one render at a time on the same WebGL context). */
  handle(r: RenderRequest, onDone: (jobId: string) => void, onError: (message: string) => void): void {
    this.queue = this.queue.then(async () => {
      try {
        await this.run(r);
        onDone(r.job_id);
      } catch (e) {
        onError(`render ${r.job_id}: ${e instanceof Error ? e.message : String(e)}`);
      }
    });
  }

  private async run(r: RenderRequest): Promise<void> {
    if (r.view !== "tv" && r.view !== "camera") throw new Error(`unknown view "${String(r.view)}"`);
    if (!(r.width > 0 && r.height > 0)) throw new Error(`invalid size ${r.width}x${r.height}`);
    const cfg = await getConfig();
    if (cfg.infinite_depth_m === null) throw new Error("render.infinite_depth_m missing from /api/config");
    const tv = await tvInfoOrConfig(r.tv);
    const scene = await loadScene(sceneUrl(r.scene_id));
    const { object3d, warnings } = await buildScene(scene, sceneFilesBase(r.scene_id));
    try {
      const { near, far } = depthPlanes(sceneBox(object3d), r.pose);
      const camera3d = cameraForView(r.view, r.camera, r.pose, tv, r.width, r.height, near, far, r.margin_px ?? 0);
      if (!this.renderer) this.renderer = createOffscreenRenderer(r.width, r.height);
      const { R, t } = rtMatrices(r.pose);
      const res = renderView(this.renderer, object3d, camera3d, r.width, r.height, {
        depth: true,
        R,
        t,
        infiniteDepth: cfg.infinite_depth_m,
      });
      const png = await encodePng(res.color, r.width, r.height);
      const form = new FormData();
      form.append("color", png, "color.png");
      form.append(
        "depth",
        new Blob([depthToLittleEndian(res.depth!)], { type: "application/octet-stream" }),
        "depth.f32",
      );
      if (warnings.length) form.append("warnings", JSON.stringify(warnings));
      const resp = await fetch(`/api/render/${encodeURIComponent(r.job_id)}`, { method: "POST", body: form });
      if (!resp.ok) throw new Error(`result upload refused (HTTP ${resp.status})`);
    } finally {
      disposeScene(object3d);
    }
  }
}
