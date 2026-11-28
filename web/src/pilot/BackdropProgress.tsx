// Backdrop preparation progress (render %, post-processing %, time left), from the backdrop_progress measurement.
import { useEffect, useRef, useState } from "react";
import { t } from "../shared/i18n";
import { EtaEstimator, stageFraction, stageOf, type BackdropProgress } from "./backdrop";
import { formatDuration } from "./utils";

const PHASE_LABELS: Record<string, string> = {
  render: "Rendering the frames",
  post: "Post-processing the frames",
  post_processing: "Post-processing the frames",
  encode: "Encoding the TV video",
  reuse: "Reusing the previous renders",
  done: "Backdrop ready",
};

function Bar(props: { label: string; pct: number | null }) {
  const pct = props.pct;
  return (
    <div className="progress-row">
      <span className="progress-label">{props.label}</span>
      <span className="progress-track" aria-hidden="true">
        <span className="progress-fill" style={{ width: `${pct ?? 0}%` }} />
      </span>
      <span className="progress-value">{pct === null ? "—" : `${Math.floor(pct)} %`}</span>
    </div>
  );
}

export function BackdropProgressPanel(props: { progress: BackdropProgress | null; detail?: string }) {
  const { progress } = props;
  const estimator = useRef(new EtaEstimator());
  const [estimate, setEstimate] = useState<number | null>(null);
  const fraction = progress ? stageFraction(progress) : null;
  const stage = progress ? stageOf(progress) : null;

  useEffect(() => {
    setEstimate(estimator.current.update(fraction, Date.now(), stage));
  }, [fraction, stage]);

  const eta = progress?.etaS ?? estimate;
  const phase = progress?.phase ? (PHASE_LABELS[progress.phase] ?? progress.phase) : null;
  return (
    <section className="panel backdrop-progress" aria-live="polite">
      <h2>{t("Backdrop preparation")}</h2>
      {phase && <p className="progress-phase">{t(phase)}</p>}
      {!progress && <p className="note">{props.detail ? t(props.detail) : t("Preparing the backdrop…")}</p>}
      {progress && (
        <>
          <Bar label={t("Render")} pct={progress.renderPct} />
          <Bar label={t("Post-processing")} pct={progress.postPct} />
          <p className="progress-eta">
            {eta === null
              ? t("Estimating the time left…")
              : progress.etaS !== null
                ? t("About {time} left", { time: formatDuration(eta) })
                : t("About {time} left (estimated)", { time: formatDuration(eta) })}
          </p>
        </>
      )}
    </section>
  );
}
