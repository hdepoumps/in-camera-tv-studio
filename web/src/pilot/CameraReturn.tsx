// Camera return (/stream/preview.mjpg) with the seam and the head limit overlaid.
// The SVG viewBox is the camera pixel frame (OpenCV convention: pixel 0 centred on 0, edges at -0.5) and it covers
// exactly the displayed image (same box, no letterboxing): the seam points stay aligned whatever the displayed
// size, and even when the preview is a downscaled copy of the camera stream.
import { useEffect, useRef, useState } from "react";
import { t } from "../shared/i18n";
import { seamPolyline } from "./utils";

const RETRY_DELAY_MS = 2000;

export function CameraReturn(props: {
  cameraWidth: number;
  cameraHeight: number;
  seamPoints: number[][] | null;
  seamY: number | null;
  headMarginPx: number;
  /** Top of the head in camera pixels when the server measures it (measurements.head_top_px). */
  headTopPx: number | null;
  /** Changes on each link reconnection: restarts the stream. */
  generation: number;
}) {
  const { cameraWidth: W, cameraHeight: H, seamPoints, seamY, headMarginPx, headTopPx, generation } = props;
  const [attempt, setAttempt] = useState(0);
  const [failed, setFailed] = useState(false);
  const [natural, setNatural] = useState<[number, number] | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>();

  useEffect(() => () => clearTimeout(timer.current), []);
  useEffect(() => {
    setFailed(false);
    setAttempt((a) => a + 1);
  }, [generation]);

  const onError = () => {
    setFailed(true);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setAttempt((a) => a + 1), RETRY_DELAY_MS);
  };

  const points = seamPolyline(seamPoints, seamY, W);
  const chain = (pts: number[][], dy: number) => pts.map(([x, y]) => `${x},${y + dy}`).join(" ");
  const stroke = Math.max(2, H / 320);
  const [aw, ah] = natural ?? [W, H];
  const meanSeam = points ? points.reduce((s, p) => s + p[1], 0) / points.length : null;
  const headAbove = headTopPx !== null && meanSeam !== null && headTopPx < meanSeam + headMarginPx;

  return (
    <div className="camera-return" style={{ aspectRatio: `${aw} / ${ah}` }}>
      <img
        key={attempt}
        src={`/stream/preview.mjpg?attempt=${attempt}`}
        alt={t("Camera return")}
        onError={onError}
        onLoad={(e) => {
          setFailed(false);
          const img = e.currentTarget;
          if (img.naturalWidth > 0 && img.naturalHeight > 0) setNatural([img.naturalWidth, img.naturalHeight]);
        }}
      />
      <svg viewBox={`-0.5 -0.5 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
        {points && (
          <>
            <polyline
              points={chain(points, headMarginPx)}
              className="overlay-margin"
              strokeWidth={stroke}
              strokeDasharray={`${stroke * 6} ${stroke * 4}`}
            />
            <polyline points={chain(points, 0)} className="overlay-seam" strokeWidth={stroke * 1.5} />
          </>
        )}
        {headTopPx !== null && (
          <line
            x1={W * 0.35}
            y1={headTopPx}
            x2={W * 0.65}
            y2={headTopPx}
            className={headAbove ? "overlay-head overlay-head-ko" : "overlay-head"}
            strokeWidth={stroke * 1.5}
          />
        )}
      </svg>
      {points && <div className="camera-legend">{t("seam")} · {t("head limit")}</div>}
      {failed && <div className="camera-missing">{t("No camera return, retrying…")}</div>}
    </div>
  );
}
