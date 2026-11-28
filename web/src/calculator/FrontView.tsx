// 9:16 front view: what the camera sees (assumed pose, horizontal view, pinhole without distortion).
import { t } from "../shared/i18n";
import { estimatedCamera, headTopPx, projectToImage, type Assumptions, type CalcHardware, type Result } from "./calc";
import { fmtNum } from "./useLocale";

// Body template and table width: drawing only.
const TEMPLATE = {
  head_half_width: 0.08,
  head_height: 0.23,
  shoulders_below_head: 0.3,
  shoulders_half_width: 0.23,
  table_half_width: 0.7,
};

export function FrontView(props: { a: Assumptions; hw: CalcHardware; r: Result }) {
  const { a, hw, r } = props;
  const cam = estimatedCamera(hw);
  const W = cam.width;
  const H = cam.height;
  const c = a.camera_height_m;
  const ds = a.camera_to_presenter_m;
  const D = ds + a.presenter_to_screen_m;
  const dt = a.camera_to_table_m;
  const P = (X: number, Y: number, Z: number) => projectToImage(hw, c, X, Y, Z);
  const [tvW] = hw.tv.active_area_m;
  const tvBottom = hw.tv.active_bottom_height_m;
  const bezel = hw.tv.bezel_m;
  const marginPx = hw.thresholds.head_margin_px;

  // TV (active area and bezel)
  const [tvL, tvT] = P(-tvW / 2, r.screen_top_actual_m, D);
  const [tvR, tvB] = P(tvW / 2, tvBottom, D);
  const [bezL, bezT] = P(-tvW / 2 - bezel, r.screen_top_actual_m + bezel, D);
  const [bezR, bezB] = P(tvW / 2 + bezel, tvBottom - bezel, D);
  const ySeam = r.seam_px;
  const yHeadLimit = ySeam + marginPx;

  // Presenter
  const yHead = headTopPx(a, hw);
  const [xHeadR, yHeadBottom] = P(TEMPLATE.head_half_width, a.head_top_height_m - TEMPLATE.head_height, ds);
  const [xShL, yShoulders] = P(-TEMPLATE.shoulders_half_width, a.head_top_height_m - TEMPLATE.shoulders_below_head, ds);
  const [xShR] = P(TEMPLATE.shoulders_half_width, 0, ds);
  const rxHead = xHeadR - cam.cx;
  const ryHead = (yHeadBottom - yHead) / 2;

  // Table (front edge)
  const [xTabL, yTable] = P(-TEMPLATE.table_half_width, a.table_height_m, dt);
  const [xTabR] = P(TEMPLATE.table_half_width, 0, dt);
  const bottomVisible = !r.table_hides_bottom;
  const headOk = yHead >= yHeadLimit;
  const fs = Math.round(W / 27);

  return (
    <svg className="view front-view" viewBox={`-0.5 -0.5 ${W} ${H}`} role="img" aria-label={t("Front view, 9:16 camera frame")}>
      <defs>
        <pattern id="hatch" width="36" height="36" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="36" height="36" className="hatch-bg" />
          <line x1="0" y1="0" x2="0" y2="36" className="hatch-line" />
        </pattern>
        <clipPath id="camera-frame">
          <rect x={-0.5} y={-0.5} width={W} height={H} />
        </clipPath>
      </defs>
      <g clipPath="url(#camera-frame)">
        <rect x={-0.5} y={-0.5} width={W} height={H} className="room" />
        {/* TV */}
        <rect x={bezL} y={bezT} width={bezR - bezL} height={bezB - bezT} className="tv-bezel" />
        <rect x={tvL} y={tvT} width={tvR - tvL} height={tvB - tvT} className="tv-backdrop" />
        {/* Extension: above the seam, and on the sides when the field is wider than the TV */}
        <rect x={-0.5} y={-0.5} width={W} height={Math.max(0, ySeam + 0.5)} fill="url(#hatch)" className="extension" />
        {r.side_extension_needed && (
          <>
            <rect x={-0.5} y={ySeam} width={Math.max(0, tvL + 0.5)} height={H} fill="url(#hatch)" className="extension" />
            <rect x={tvR} y={ySeam} width={Math.max(0, W - 0.5 - tvR)} height={H} fill="url(#hatch)" className="extension" />
          </>
        )}
        {/* Visible bottom of the TV (table too low) */}
        {bottomVisible && (
          <rect x={bezL} y={tvB - 12} width={bezR - bezL} height={Math.max(0, yTable - tvB) + 12} className="bottom-visible" />
        )}
        {/* Presenter */}
        <path
          d={`M${xShL},${H} L${xShL},${yShoulders + 40} Q${xShL},${yShoulders} ${xShL + 60},${yShoulders} L${xShR - 60},${yShoulders} Q${xShR},${yShoulders} ${xShR},${yShoulders + 40} L${xShR},${H} Z`}
          className="body-front"
        />
        <ellipse cx={cam.cx} cy={yHead + ryHead} rx={rxHead} ry={ryHead} className="head-front" />
        {/* Table, hiding the bottom of the screen */}
        <rect x={xTabL} y={yTable} width={xTabR - xTabL} height={Math.max(0, H - yTable)} className="table-front" />
        {/* Seam and head margin */}
        <line x1={-0.5} y1={ySeam} x2={W} y2={ySeam} className="seam" />
        <line x1={-0.5} y1={yHeadLimit} x2={W} y2={yHeadLimit} className="head-limit" />
        <line
          x1={cam.cx - rxHead * 1.6}
          y1={yHead}
          x2={cam.cx + rxHead * 1.6}
          y2={yHead}
          className={headOk ? "head-mark ok" : "head-mark risk"}
        />
        <text x={24} y={Math.max(fs + 8, ySeam - 16)} fontSize={fs} className="label-front">
          {t("seam {px} px ({pct} %)", { px: Math.round(ySeam), pct: fmtNum(r.seam_pct, 1) })}
        </text>
        <text x={24} y={yHeadLimit + fs + 8} fontSize={fs * 0.8} className="label-front">
          {t("head limit (margin {px} px)", { px: Math.round(marginPx) })}
        </text>
        <text x={W - 24} y={yHead - 14} fontSize={fs * 0.8} textAnchor="end" className="label-front">
          {t("head {px} px", { px: Math.round(yHead) })}
        </text>
        {ySeam > 2 * fs && (
          <text x={W / 2} y={ySeam / 2} fontSize={fs} textAnchor="middle" className="label-front">
            {t("rendered extension")}
          </text>
        )}
        <text x={W / 2} y={Math.min(H - 24, yTable + fs + 20)} fontSize={fs * 0.85} textAnchor="middle" className="label-front">
          {r.table_hides_bottom ? t("screen bottom hidden by the table") : t("screen bottom VISIBLE")}
        </text>
      </g>
      <rect x={-0.5} y={-0.5} width={W} height={H} className="camera-outline" />
    </svg>
  );
}
