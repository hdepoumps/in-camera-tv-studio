// To-scale side view: camera, seated presenter, table, TV, rays camera -> top of the head -> TV and camera -> table -> TV.
import { t } from "../shared/i18n";
import { estimatedCamera, type Assumptions, type CalcHardware, type Result } from "./calc";
import { fmtNum } from "./useLocale";

// Body and table proportions: drawing only, none of them enters a computation.
const FIGURE = { head_radius: 0.11, head_to_seat: 0.87, shoulders_below_head: 0.3, thigh: 0.45, table_depth: 0.6 };
const SVG_WIDTH = 760;
const SVG_MARGIN = 34;

export function SideView(props: { a: Assumptions; hw: CalcHardware; r: Result }) {
  const { a, hw, r } = props;
  const c = a.camera_height_m;
  const ds = a.camera_to_presenter_m;
  const D = ds + a.presenter_to_screen_m;
  const dt = a.camera_to_table_m;
  const cam = estimatedCamera(hw);
  const halfTan = (cam.cy + 0.5) / cam.fx; // tangent of the vertical half field (image edges at v = -0.5 and H - 0.5)
  const tvBottom = hw.tv.active_bottom_height_m;
  const tvTop = r.screen_top_actual_m;
  const bezel = hw.tv.bezel_m;

  const xMin = -0.3;
  const xMax = Math.max(D, dt) + 0.35;
  const yMax = Math.max(tvTop, c + halfTan * D, a.head_top_height_m, r.screen_top_min_m) + 0.2;
  const scale = (SVG_WIDTH - 2 * SVG_MARGIN) / (xMax - xMin);
  const svgHeight = yMax * scale + 2 * SVG_MARGIN + 24;
  const X = (x: number) => SVG_MARGIN + (x - xMin) * scale;
  const Y = (y: number) => svgHeight - SVG_MARGIN - 24 - y * scale;

  const headTop = a.head_top_height_m;
  const headCentre = headTop - FIGURE.head_radius;
  const seat = headTop - FIGURE.head_to_seat;
  const shoulders = headTop - FIGURE.shoulders_below_head;
  const tableEnd = Math.max(dt + 0.05, Math.min(dt + FIGURE.table_depth, ds - 0.15));
  const frameTop = c + halfTan * D;
  const frameBottom = c - halfTan * D;
  const topOk = r.screen_top_actual_m >= r.screen_top_min_m;
  const m3 = (x: number) => fmtNum(x, 3);
  const m2 = (x: number) => fmtNum(x, 2);

  return (
    <svg className="view side-view" viewBox={`0 0 ${SVG_WIDTH} ${svgHeight}`} role="img" aria-label={t("Side view of the setup")}>
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--stroke)" />
        </marker>
      </defs>
      {/* Floor */}
      <line x1={X(xMin)} y1={Y(0)} x2={X(xMax)} y2={Y(0)} className="floor" />
      {/* Vertical field of the camera up to the TV plane */}
      <polygon points={`${X(0)},${Y(c)} ${X(D)},${Y(frameTop)} ${X(D)},${Y(frameBottom)}`} className="camera-field" />
      {/* Table */}
      <rect x={X(dt)} y={Y(a.table_height_m)} width={(tableEnd - dt) * scale} height={0.04 * scale} className="table" />
      <line x1={X(dt + 0.04)} y1={Y(a.table_height_m)} x2={X(dt + 0.04)} y2={Y(0)} className="table-leg" />
      <line x1={X(tableEnd - 0.04)} y1={Y(a.table_height_m)} x2={X(tableEnd - 0.04)} y2={Y(0)} className="table-leg" />
      {/* Seated presenter, facing the camera */}
      <g className="presenter">
        <line x1={X(ds + 0.05)} y1={Y(seat)} x2={X(ds + 0.05)} y2={Y(0)} className="chair" />
        <line x1={X(ds - 0.05)} y1={Y(seat)} x2={X(ds + 0.12)} y2={Y(seat)} className="chair" />
        <line x1={X(ds + 0.12)} y1={Y(seat)} x2={X(ds + 0.12)} y2={Y(shoulders)} className="chair" />
        <path
          d={`M${X(ds)},${Y(headCentre - FIGURE.head_radius)} L${X(ds)},${Y(seat)} L${X(ds - FIGURE.thigh)},${Y(seat)} L${X(ds - FIGURE.thigh)},${Y(0)}`}
          className="body"
        />
        <circle cx={X(ds)} cy={Y(headCentre)} r={FIGURE.head_radius * scale} className="head" />
      </g>
      {/* TV: bezel, active area, stand */}
      <rect
        x={X(D)}
        y={Y(tvTop + bezel)}
        width={0.05 * scale}
        height={(tvTop - tvBottom + 2 * bezel) * scale}
        className="tv-frame"
      />
      <line x1={X(D)} y1={Y(tvTop)} x2={X(D)} y2={Y(tvBottom)} className="tv-panel" />
      <line x1={X(D + 0.025)} y1={Y(tvBottom)} x2={X(D + 0.025)} y2={Y(0)} className="tv-stand" />
      {/* Rays */}
      <line x1={X(0)} y1={Y(c)} x2={X(D)} y2={Y(r.head_on_tv_m)} className="ray ray-head" />
      <line x1={X(0)} y1={Y(c)} x2={X(D)} y2={Y(r.table_on_tv_m)} className="ray ray-table" />
      <circle cx={X(D)} cy={Y(r.head_on_tv_m)} r={4} className="point-head" />
      <circle cx={X(D)} cy={Y(r.table_on_tv_m)} r={4} className="point-table" />
      {/* Minimum screen top (head projection + margin) */}
      <line
        x1={X(D) - 40}
        y1={Y(r.screen_top_min_m)}
        x2={X(D) + 40}
        y2={Y(r.screen_top_min_m)}
        className={topOk ? "top-min ok" : "top-min risk"}
      />
      <line x1={X(D) - 30} y1={Y(tvTop)} x2={X(D) + 30} y2={Y(tvTop)} className="top-actual" />
      <text x={X(D) + 44} y={Y(r.screen_top_min_m) - 4} className="label">
        {t("min top {m} m", { m: m3(r.screen_top_min_m) })}
      </text>
      <text x={X(D) + 44} y={Y(tvTop) + 14} className="label">
        {t("actual top {m} m", { m: m3(tvTop) })}
      </text>
      <text x={X(D) - 8} y={Y(r.head_on_tv_m) + 16} className="label" textAnchor="end">
        {t("projected head {m} m", { m: m3(r.head_on_tv_m) })}
      </text>
      <text x={X(D) - 8} y={Y(r.table_on_tv_m) + 16} className="label" textAnchor="end">
        {t("projected table {m} m", { m: m3(r.table_on_tv_m) })}
      </text>
      {/* Camera */}
      <line x1={X(0)} y1={Y(c)} x2={X(0)} y2={Y(0)} className="tripod" />
      <rect x={X(0) - 14} y={Y(c) - 9} width={18} height={18} rx={3} className="camera" />
      <text x={X(0) - 18} y={Y(c) - 14} className="label">
        c = {m2(c)} m
      </text>
      {/* Floor dimensions */}
      <Dimension x1={X(0)} x2={X(ds)} y={Y(0) + 14} text={`d_s = ${m2(ds)} m`} />
      <Dimension x1={X(ds)} x2={X(D)} y={Y(0) + 14} text={`g = ${m2(a.presenter_to_screen_m)} m`} />
      <Dimension x1={X(0)} x2={X(D)} y={Y(0) + 32} text={`D = ${m2(D)} m`} />
    </svg>
  );
}

function Dimension(props: { x1: number; x2: number; y: number; text: string }) {
  const { x1, x2, y, text } = props;
  return (
    <g className="dimension">
      <line x1={x1} y1={y} x2={x2} y2={y} markerStart="url(#arrow)" markerEnd="url(#arrow)" />
      <text x={(x1 + x2) / 2} y={y - 3} textAnchor="middle" className="label">
        {text}
      </text>
    </g>
  );
}
