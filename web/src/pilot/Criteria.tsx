// Green-light criteria table (name, value, threshold, ok).
import { t } from "../shared/i18n";
import type { SessionState } from "../shared/protocol";
import { formatValue } from "./utils";

// Presenter-facing labels of the criterion names sent by the server (studio/orchestrator/sequence.py).
export const CRITERION_LABELS: Record<string, string> = {
  geometry: "Geometry",
  flicker: "Flicker",
  moire: "Moire",
  delta_e_mean: "Mean colour difference",
  delta_e_max: "Largest colour difference",
  delta_e_top_band: "Colour at the seam",
  reflections: "Reflections on the black screen",
  placement: "Distance from the screen",
  head_margin: "Head below the seam",
  tv_bottom_hidden: "Bottom of the TV hidden",
  moire_presenter: "Moire around the presenter",
  stray_light: "Light reflected onto the screen",
  delta_e_top_band_presenter: "Colour at the seam (presenter seated)",
  blacks: "Blacks (ring light)",
  backdrop_on_tv: "Backdrop on the TV",
};

export function Criteria(props: { criteria: SessionState["criteria"] }) {
  return (
    <section className="panel">
      <h2>{t("Criteria")}</h2>
      {props.criteria.length === 0 ? (
        <p className="empty">{t("Not measured yet.")}</p>
      ) : (
        <table className="criteria">
          <thead>
            <tr>
              <th>{t("Criterion")}</th>
              <th>{t("Value")}</th>
              <th>{t("Threshold")}</th>
              <th aria-label={t("Status")} />
            </tr>
          </thead>
          <tbody>
            {props.criteria.map((c) => (
              <tr key={c.name} className={c.ok ? "criterion-ok" : "criterion-ko"} title={c.message ? t(c.message) : undefined}>
                <td>
                  {t(CRITERION_LABELS[c.name] ?? c.name)}
                  {c.message && !c.ok && <div className="criterion-message">{t(c.message)}</div>}
                </td>
                <td>{formatValue(c.value)}</td>
                <td>{formatValue(c.threshold)}</td>
                <td className="criterion-status">{c.ok ? "✓" : "✗"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
