// Session steps and their status (titles are translated by the server).
import { t } from "../shared/i18n";
import type { SessionStep } from "../shared/protocol";

const SYMBOLS: Record<SessionStep["status"], string> = { todo: "○", running: "◐", ok: "✓", failed: "✗" };
const LABELS: Record<SessionStep["status"], string> = { todo: "to do", running: "running", ok: "done", failed: "failed" };

export function Steps(props: { steps: SessionStep[] }) {
  return (
    <section className="panel">
      <h2>{t("Steps")}</h2>
      {props.steps.length === 0 ? (
        <p className="empty">{t("No steps received.")}</p>
      ) : (
        <ol className="steps">
          {props.steps.map((s) => (
            <li key={s.key} className={"step step-" + s.status}>
              <span className="step-symbol" role="img" aria-label={t(LABELS[s.status])}>
                {SYMBOLS[s.status]}
              </span>
              <span className="step-title">{t(s.title)}</span>
              {s.detail && <span className="step-detail">{t(s.detail)}</span>}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
