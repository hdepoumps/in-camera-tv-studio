// Alert banners (camera moved, light changed, head above the seam…).
// The text comes from the server; the code is only used to deduplicate and dismiss.
import { getLocale, t } from "../shared/i18n";
import type { ShownAlert } from "./link";

export function Alerts(props: { alerts: ShownAlert[]; onDismiss: (code: string) => void }) {
  if (props.alerts.length === 0) return null;
  const timeLocale = getLocale() === "fr" ? "fr-FR" : "en-GB";
  return (
    <div className="alerts" role="alert">
      {props.alerts.map((a) => (
        <div key={a.code} className={"alert alert-" + a.code}>
          <span className="alert-text">{t(a.text)}</span>
          <span className="alert-time">{new Date(a.receivedAt).toLocaleTimeString(timeLocale)}</span>
          <button type="button" className="alert-dismiss" onClick={() => props.onDismiss(a.code)} aria-label={t("Dismiss alert")}>
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
