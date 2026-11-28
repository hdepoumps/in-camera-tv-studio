// WebSocket and HTTP protocol between the pages and the Python orchestrator (ARCHITECTURE.md §7).
// Any change here must be mirrored in studio/orchestrator.

/** Single camera model: pinhole + OpenCV distortion (renders ignore distortion). */
export interface CameraModel {
  width: number;
  height: number;
  K: number[][]; // 3x3
  dist: number[]; // k1 k2 p1 p2 k3
}

/** X_cam = R · X_tv + t (OpenCV / solvePnP convention). rvec = Rodrigues. */
export interface TVPose {
  rvec: [number, number, number];
  tvec: [number, number, number];
}

export interface TVInfo {
  resolution_px: [number, number];
  active_area_m: [number, number];
}

export type View = "tv" | "camera";

// ---- /ws/tv : server -> TV
export type MessageToTV =
  | { type: "tv.show_image"; id: number; url: string }
  | { type: "tv.show_scene"; scene_id: string; camera: CameraModel; pose: TVPose; tv: TVInfo }
  | { type: "tv.idle" }
  /** Animated (or static, frames = 1) backdrop: pixel-exact looping video of the TV view (ARCHITECTURE.md §12). */
  | { type: "tv.play_loop"; id: number; url: string; frames: number; fps: number }
  | { type: "tv.pong"; page_time_ms: number; server_time: number }
  | {
      type: "render.request";
      job_id: string;
      scene_id: string;
      view: View;
      camera: CameraModel;
      pose: TVPose;
      tv: TVInfo;
      width: number; // TV view: resolution + 2 × margin_px
      height: number;
      margin_px?: number; // TV view: guard band on every side (TV pixels), the scene beyond the panel edges
    };

// ---- /ws/tv : TV -> server
export type MessageFromTV =
  | { type: "tv.ready"; width: number; height: number; dpr: number; fullscreen: boolean }
  | { type: "tv.shown"; id: number; page_time_ms?: number } // page_time_ms: presentation time (performance.now())
  /** About every 0.5 s while a loop plays (from requestVideoFrameCallback). */
  | { type: "tv.loop_frame"; id: number; index: number; media_time: number; page_time_ms: number }
  /** Clock ping; the server answers tv.pong with its own time (seconds, monotonic). */
  | { type: "tv.ping"; page_time_ms: number }
  | { type: "render.done"; job_id: string }
  | { type: "error"; message: string };

// Render result: POST /api/render/{job_id}, multipart/form-data:
//   "color" : 8-bit sRGB PNG (width x height)
//   "depth" : little-endian Float32, width*height values, row by row from the TOP,
//             camera z in metres (background = infinite_depth_m)

// ---- /ws/pilot
export type LightColor = "red" | "orange" | "green";
export type InstructionLevel = "info" | "action" | "alert";

export interface SessionStep {
  key: string;
  title: string; // already translated to the session locale by the server
  status: "todo" | "running" | "ok" | "failed";
  detail?: string;
}

export interface SessionState {
  state: string; // idle, warmup, checks, lighting, empty_calibration, remove_probe, seating, recalibration, ready, shooting, alert
  steps: SessionStep[];
  light: LightColor;
  scene_id: string | null;
  seam_y_px: number | null; // mean seam position in the camera image
  seam_points_px: number[][] | null;
  warmup_remaining_s: number | null;
  recording: { active: boolean; duration_s: number; file: string | null };
  checks: Record<string, boolean>; // manual checkboxes: battery, sd_card…
  criteria: { name: string; ok: boolean; value?: number | string; threshold?: number | string; message: string }[];
  mode: "real" | "simulation";
  locale: string; // locale used for server-generated texts (changed with the set_locale command)
}

export type MessageToPilot =
  | { type: "state"; state: SessionState }
  | { type: "instruction"; text: string; level: InstructionLevel; step?: string }
  | { type: "light"; color: LightColor }
  | { type: "alert"; code: string; text: string }
  | { type: "measurements"; measurements: Record<string, unknown> }
  | { type: "ready_to_shoot" };

export type CommandName =
  | "calibrate_lens"
  | "capture_lighting" // args: {paths, times} (brackets), or {transport: true, folder?, restart?} (TV light transport;
  //                       resumes an unfinished measurement unless restart)
  | "lighting_test" // args: {scenes?: string[]} (default: built-in test images + the selected scene)
  | "calibrate"
  | "recalibrate"
  | "shoot"
  | "stop"
  | "select_scene"
  | "confirm_step"
  | "check"
  | "set_locale" // args: {locale: "fr" | "en"}
  | "cancel"; // stops the running long action (a Blender render included); never a take (use "stop")

export type MessageFromPilot = { type: "command"; name: CommandName; args?: Record<string, unknown> };

/** WebSocket URL relative to the current page. */
export function wsUrl(path: string): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
}
