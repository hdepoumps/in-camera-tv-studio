// "Compare with server": POST /api/calculator (Python implementation) and field-by-field difference.
import { useState } from "react";
import { t } from "../shared/i18n";
import { ASSUMPTION_KEYS, compareResults, type Assumptions, type FieldDiff, type Result } from "./calc";

type ComparisonState =
  | { status: "idle" }
  | { status: "running" }
  | { status: "error"; message: string }
  | { status: "done"; rows: FieldDiff[]; serverInstructions: string[] };

/** Exact body expected by SetupAssumptions (pydantic extra="forbid"): only the 7 fields. */
export function assumptionsBody(a: Assumptions): Record<string, number> {
  const body: Record<string, number> = {};
  for (const key of ASSUMPTION_KEYS) body[key] = a[key];
  return body;
}

/** Accepts a bare SetupResult or one wrapped in {result: {...}}. */
export function unwrapServerResult(json: unknown): Record<string, unknown> {
  if (!json || typeof json !== "object") return {};
  const o = json as Record<string, unknown>;
  if (o.result && typeof o.result === "object" && !Array.isArray(o.result)) return o.result as Record<string, unknown>;
  return o;
}

const show = (v: unknown): string =>
  typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toPrecision(6)) : v === undefined ? "—" : String(v);

export function Comparison(props: { a: Assumptions; local: Result; online: boolean; hardwareChanged: boolean }) {
  const { a, local, online, hardwareChanged } = props;
  const [state, setState] = useState<ComparisonState>({ status: "idle" });

  async function run() {
    setState({ status: "running" });
    try {
      const res = await fetch("/api/calculator", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(assumptionsBody(a)),
      });
      if (!res.ok) {
        const text = await res.text().catch(() => "");
        throw new Error(`HTTP ${res.status}${text ? `: ${text.slice(0, 300)}` : ""}`);
      }
      const json = unwrapServerResult(await res.json());
      const serverInstructions = Array.isArray(json.instructions)
        ? json.instructions.map((x) => (typeof x === "string" ? x : JSON.stringify(x)))
        : [];
      setState({ status: "done", rows: compareResults(local, json), serverInstructions });
    } catch (e) {
      setState({ status: "error", message: (e as Error).message || t("server unreachable") });
    }
  }

  const differing = state.status === "done" ? state.rows.filter((r) => !r.ok) : [];
  return (
    <section className="card comparison">
      <h2>{t("Compare with server")}</h2>
      <p className="note">{t("Recomputes the same assumptions with the Python calculator and shows any difference.")}</p>
      {hardwareChanged && (
        <p className="warning">
          {t("Hardware values were changed locally: the server computes with its own configuration, differences are expected.")}
        </p>
      )}
      <button type="button" onClick={run} disabled={!online || state.status === "running"}>
        {state.status === "running" ? t("Comparing…") : t("Compare with server")}
      </button>
      {!online && <span className="note"> {t("(unavailable offline)")}</span>}
      {state.status === "error" && <p className="verdict risk">{t("Failed: {message}", { message: state.message })}</p>}
      {state.status === "done" && (
        <>
          <p className={differing.length ? "verdict risk" : "verdict ok"}>
            {differing.length
              ? t("{n} field(s) differ", { n: differing.length })
              : t("Both implementations agree.")}
          </p>
          <table className="table-diff">
            <thead>
              <tr>
                <th>{t("Field")}</th>
                <th>{t("Local (TS)")}</th>
                <th>{t("Server (Python)")}</th>
                <th>{t("Difference")}</th>
              </tr>
            </thead>
            <tbody>
              {state.rows.map((r) => (
                <tr key={r.field} className={r.ok ? "" : "row-ko"}>
                  <td>{r.field}</td>
                  <td>{show(r.local)}</td>
                  <td>{show(r.server)}</td>
                  <td>{r.diff === null ? (r.ok ? "=" : "≠") : r.diff.toExponential(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {state.serverInstructions.length > 0 && (
            <details>
              <summary>{t("Server instructions")}</summary>
              <ul>
                {state.serverInstructions.map((s, i) => (
                  <li key={i}>{t(s)}</li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </section>
  );
}
