// Camera-view overlays (pure geometry, testable): TV outline, seam, presenter silhouette, table band, extension area.
// Everything is projected with the same camera as the render (camera.ts: projectPoint).
import { cameraCenter, projectPoint } from "../shared/camera";
import { t } from "../shared/i18n";
import type { CameraModel, TVPose } from "../shared/protocol";
import type { Vec3 } from "../shared/scene-types";
import type { GalleryConfig } from "./config";

export type Point2 = [number, number];

/** Canvas width at which overlay line widths and fonts have their nominal size (drawing style only). */
const NOMINAL_DRAWING_WIDTH_PX = 1000;

/** Silhouette template (average anthropometry, metres): only used for the indicative drawing. */
export const PRESENTER_TEMPLATE = {
  head_width_m: 0.16,
  head_height_m: 0.23,
  neck_width_m: 0.11,
  shoulder_width_m: 0.46,
  head_top_to_shoulders_m: 0.3,
  head_top_to_bottom_m: 0.75, // bottom of the drawing
};

export interface Overlays {
  tvOutline: Point2[]; // TL, TR, BR, BL
  seam: [Point2, Point2]; // top edge of the active area (left, right)
  /** polygon of the extension area (above the seam), clipped to the image frame */
  extension: Point2[];
  silhouette: Point2[];
  /** front edge of the table (left, right) and polygon of the band hidden at the bottom of the image */
  tableEdge: [Point2, Point2];
  tableBand: Point2[];
  /** mean row of the seam (px) */
  seamY: number;
  headTopY: number;
}

export interface OverlayAssumptions {
  camera_to_presenter_m: number;
  head_top_height_m: number;
  table_height_m: number;
  camera_to_table_m: number;
}

function floorY(cfg: GalleryConfig): number {
  return -(cfg.tv.active_bottom_height_m + cfg.tv.active_area_m[1] / 2);
}

/** Row of the line (a, b) at column x (extrapolated). */
function yAt(a: Point2, b: Point2, x: number): number {
  if (Math.abs(b[0] - a[0]) < 1e-9) return (a[1] + b[1]) / 2;
  return a[1] + ((b[1] - a[1]) * (x - a[0])) / (b[0] - a[0]);
}

export function computeOverlays(
  cam: CameraModel,
  pose: TVPose,
  cfg: GalleryConfig,
  a: OverlayAssumptions = cfg.assumptions,
): Overlays {
  const [w, h] = cfg.tv.active_area_m;
  const P = (p: Vec3) => projectPoint(p, cam, pose);
  const tvOutline: Point2[] = [P([-w / 2, h / 2, 0]), P([w / 2, h / 2, 0]), P([w / 2, -h / 2, 0]), P([-w / 2, -h / 2, 0])];
  const seam: [Point2, Point2] = [tvOutline[0], tvOutline[1]];
  const W = cam.width - 1;
  const yL = yAt(seam[0], seam[1], -0.5);
  const yR = yAt(seam[0], seam[1], W + 0.5);
  const extension: Point2[] = [
    [-0.5, -0.5],
    [W + 0.5, -0.5],
    [W + 0.5, Math.max(-0.5, yR)],
    [-0.5, Math.max(-0.5, yL)],
  ];

  // Silhouette in the presenter's vertical plane (Z = Z_camera - camera -> presenter distance), facing the camera.
  const C = cameraCenter(pose);
  const z = C[2] - a.camera_to_presenter_m;
  const g = PRESENTER_TEMPLATE;
  const yTop = a.head_top_height_m + floorY(cfg);
  const headCy = yTop - g.head_height_m / 2;
  const yShoulders = yTop - g.head_top_to_shoulders_m;
  const yBottom = yTop - g.head_top_to_bottom_m;
  const silhouette: Point2[] = [];
  silhouette.push(P([-g.shoulder_width_m / 2 - 0.04, yBottom, z]));
  silhouette.push(P([-g.shoulder_width_m / 2, yShoulders - 0.06, z]));
  silhouette.push(P([-g.shoulder_width_m / 2 + 0.06, yShoulders, z]));
  silhouette.push(P([-g.neck_width_m / 2, yShoulders + 0.03, z]));
  silhouette.push(P([-g.neck_width_m / 2, headCy - g.head_height_m * 0.42, z]));
  // head: upper half-ellipse plus chin, from left to right
  const n = 24;
  for (let i = 0; i <= n; i++) {
    const ang = Math.PI * 1.25 - (i / n) * Math.PI * 1.5; // from 225 deg to -45 deg
    silhouette.push(P([(Math.cos(ang) * g.head_width_m) / 2, headCy + (Math.sin(ang) * g.head_height_m) / 2, z]));
  }
  silhouette.push(P([g.neck_width_m / 2, headCy - g.head_height_m * 0.42, z]));
  silhouette.push(P([g.neck_width_m / 2, yShoulders + 0.03, z]));
  silhouette.push(P([g.shoulder_width_m / 2 - 0.06, yShoulders, z]));
  silhouette.push(P([g.shoulder_width_m / 2, yShoulders - 0.06, z]));
  silhouette.push(P([g.shoulder_width_m / 2 + 0.04, yBottom, z]));

  // Table: front edge at camera_to_table_m, at table_height_m. Its top also hides the bottom of the TV up to its
  // (unknown) back edge: the band is drawn from the front edge (area certainly hidden).
  const yTable = a.table_height_m + floorY(cfg);
  const zTable = C[2] - a.camera_to_table_m;
  const tableEdge: [Point2, Point2] = [P([-1, yTable, zTable]), P([1, yTable, zTable])];
  const H = cam.height - 1;
  const tableBand: Point2[] = [
    [-0.5, Math.min(H + 0.5, yAt(tableEdge[0], tableEdge[1], -0.5))],
    [W + 0.5, Math.min(H + 0.5, yAt(tableEdge[0], tableEdge[1], W + 0.5))],
    [W + 0.5, H + 0.5],
    [-0.5, H + 0.5],
  ];
  return {
    tvOutline,
    seam,
    extension,
    silhouette,
    tableEdge,
    tableBand,
    seamY: (seam[0][1] + seam[1][1]) / 2,
    headTopY: P([0, yTop, z])[1],
  };
}

/** Draws the overlays on a 2D context the size of the camera image (labels translated with t()). */
export function drawOverlays(g: CanvasRenderingContext2D, s: Overlays): void {
  const path = (pts: Point2[], close = true) => {
    g.beginPath();
    pts.forEach(([x, y], i) => (i === 0 ? g.moveTo(x + 0.5, y + 0.5) : g.lineTo(x + 0.5, y + 0.5)));
    if (close) g.closePath();
  };
  const W = g.canvas.width;
  const H = g.canvas.height;
  const k = W / NOMINAL_DRAWING_WIDTH_PX; // line widths and fonts scale with the canvas
  g.save();
  // extension area: light hatching
  path(s.extension);
  g.save();
  g.clip();
  g.strokeStyle = "rgba(255, 255, 255, 0.32)";
  g.lineWidth = 2 * k;
  for (let x = -H; x < W + H; x += 28 * k) {
    g.beginPath();
    g.moveTo(x, 0);
    g.lineTo(x + H, H);
    g.stroke();
  }
  g.restore();
  // band hidden by the table
  path(s.tableBand);
  g.fillStyle = "rgba(205, 190, 165, 0.72)";
  g.fill();
  g.setLineDash([14 * k, 10 * k]);
  g.strokeStyle = "rgba(120, 100, 70, 0.9)";
  g.lineWidth = 3 * k;
  path(s.tableEdge, false);
  g.stroke();
  g.setLineDash([]);
  // presenter silhouette
  path(s.silhouette);
  g.fillStyle = "rgba(150, 140, 160, 0.55)";
  g.fill();
  g.strokeStyle = "rgba(255, 255, 255, 0.85)";
  g.lineWidth = 3 * k;
  g.stroke();
  // TV outline and seam
  path(s.tvOutline);
  g.strokeStyle = "rgba(109, 75, 163, 0.9)";
  g.lineWidth = 4 * k;
  g.stroke();
  path(s.seam, false);
  g.strokeStyle = "rgba(232, 67, 63, 0.95)";
  g.lineWidth = 4 * k;
  g.stroke();
  g.font = `600 ${Math.round(30 * k)}px system-ui, sans-serif`;
  g.fillStyle = "rgba(232, 67, 63, 0.95)";
  g.fillText(t("Seam"), 16 * k, Math.max(36 * k, s.seamY - 12 * k));
  g.fillStyle = "rgba(255, 255, 255, 0.95)";
  g.fillText(t("Extension (rendered)"), 16 * k, 44 * k);
  g.fillStyle = "rgba(90, 75, 50, 0.95)";
  const tableY = Math.min(H - 12 * k, (s.tableEdge[0][1] + s.tableEdge[1][1]) / 2 + 40 * k);
  g.fillText(t("Hidden by the table"), 16 * k, tableY);
  g.restore();
}
