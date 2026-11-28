// Setup Calculator: assumptions -> numeric results, side and front views, comparison with the server.
import { useEffect, useMemo, useState } from "react";
import { localeChosenByUser, setLocale, t } from "../shared/i18n";
import { compute, type Assumptions, type CalcHardware, type CalcInstruction, type MoireVerdict, type Result } from "./calc";
import { loadConfig, OFFLINE_FALLBACK, type CalculatorConfig } from "./config";
import { AssumptionsForm, HardwareForm } from "./Form";
import { SideView } from "./SideView";
import { FrontView } from "./FrontView";
import { Comparison } from "./Comparison";
import { LanguageToggle } from "./LanguageToggle";
import { fmtNum, useLocale } from "./useLocale";

const VERDICT_LABELS: Record<MoireVerdict, string> = { ok: "ok", borderline: "borderline", risk: "risk" };

/** Translates an instruction and interpolates its numeric parameters with locale formatting. */
export function instructionText(ins: CalcInstruction): string {
  const params: Record<string, string> = {};
  for (const [k, v] of Object.entries(ins.params ?? {})) params[k] = fmtNum(v, ins.decimals?.[k] ?? 0);
  return t(ins.text, params);
}

function Badge(props: { verdict: MoireVerdict }) {
  return <span className={"badge " + props.verdict}>{t(VERDICT_LABELS[props.verdict])}</span>;
}

function BoolBadge(props: { ok: boolean; yes: string; no: string }) {
  return <span className={"badge " + (props.ok ? "ok" : "risk")}>{t(props.ok ? props.yes : props.no)}</span>;
}

function Results(props: { a: Assumptions; hw: CalcHardware; r: Result }) {
  const { a, hw, r } = props;
  const topOk = r.screen_top_actual_m >= r.screen_top_min_m;
  const m3 = (x: number) => `${fmtNum(x, 3)} m`;
  const cm = (x: number) => `${fmtNum(x * 100, 0)} cm`;
  return (
    <section className="card results">
      <h2>{t("Results")}</h2>
      <dl>
        <dt>{t("Head projected on the TV")}</dt>
        <dd>{m3(r.head_on_tv_m)}</dd>
        <dt>{t("Minimum screen top")}</dt>
        <dd>{m3(r.screen_top_min_m)}</dd>
        <dt>{t("Actual screen top")}</dt>
        <dd>
          {m3(r.screen_top_actual_m)} <BoolBadge ok={topOk} yes="high enough" no="too low" />
        </dd>
        <dt>{t("Head margin (TV plane)")}</dt>
        <dd>{cm(r.head_margin_on_tv_m)}</dd>
        <dt>{t("Seam")}</dt>
        <dd>{t("{px} px from the top ({pct} %)", { px: Math.round(r.seam_px), pct: fmtNum(r.seam_pct, 1) })}</dd>
        <dt>{t("Field at the TV plane")}</dt>
        <dd>
          {fmtNum(r.field_at_tv_m[0], 3)} × {fmtNum(r.field_at_tv_m[1], 3)} m{" "}
          <BoolBadge ok={!r.side_extension_needed} yes="within the TV" no="side extension" />
        </dd>
        <dt>{t("Panel blur")}</dt>
        <dd>
          {t("{px} TV px", { px: fmtNum(r.tv_blur_px, 2) })} <Badge verdict={r.moire_verdict} />
        </dd>
        <dt>{t("Minimum gap")}</dt>
        <dd>
          {t("{min} ({minpx} px) · target {target} ({targetpx} px) · current {current}", {
            min: cm(r.min_gap_2px_m),
            minpx: fmtNum(hw.thresholds.tv_blur_min_px, 1),
            target: cm(r.min_gap_3px_m),
            targetpx: fmtNum(hw.thresholds.tv_blur_target_px, 1),
            current: cm(a.presenter_to_screen_m),
          })}
        </dd>
        <dt>{t("Table projected on the TV")}</dt>
        <dd>
          {m3(r.table_on_tv_m)} <BoolBadge ok={r.table_hides_bottom} yes="hides the bottom" no="bottom visible" />
        </dd>
      </dl>
      <h3>{t("Instructions")}</h3>
      <ul className="instructions">
        {r.instructions.map((ins, i) => (
          <li key={i} className={"instruction-" + ins.level + (ins.text.startsWith("Or ") ? " instruction-alternative" : "")}>
            {instructionText(ins)}
          </li>
        ))}
      </ul>
    </section>
  );
}

export function App() {
  useLocale(); // re-render on language change
  const [reference, setReference] = useState<CalculatorConfig>(OFFLINE_FALLBACK);
  const [online, setOnline] = useState<boolean | null>(null);
  const [a, setA] = useState<Assumptions>(OFFLINE_FALLBACK.assumptions);
  const [hw, setHw] = useState<CalcHardware>(OFFLINE_FALLBACK.hardware);

  useEffect(() => {
    const ctrl = new AbortController();
    loadConfig(ctrl.signal)
      .then(({ config, online }) => {
        setReference(config);
        setA(config.assumptions);
        setHw(config.hardware);
        setOnline(online);
        if (config.locale && !localeChosenByUser()) setLocale(config.locale, false);
      })
      .catch(() => undefined);
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    document.title = t("Setup Calculator");
  });

  const r = useMemo(() => compute(a, hw), [a, hw]);
  const hardwareChanged = JSON.stringify(hw) !== JSON.stringify(reference.hardware);

  return (
    <div className="page">
      <header className="header">
        <h1>{t("Setup Calculator")}</h1>
        <span className={"link " + (online ? "online" : online === false ? "offline" : "")}>
          {online === null ? t("connecting…") : online ? t("server configuration") : t("offline (fallback values)")}
        </span>
        {online && reference.missing.length > 0 && (
          <span className="link offline" title={reference.missing.join(", ")}>
            {t("incomplete configuration: {n} fallback value(s)", { n: reference.missing.length })}
          </span>
        )}
        <button
          type="button"
          onClick={() => {
            setA(reference.assumptions);
            setHw(reference.hardware);
          }}
        >
          {t("Configuration values")}
        </button>
        <LanguageToggle />
      </header>
      <main className="grid">
        <div className="column">
          <AssumptionsForm assumptions={a} reference={reference.assumptions} onChange={setA} />
          <HardwareForm hardware={hw} reference={reference.hardware} onChange={setHw} />
          <Results a={a} hw={hw} r={r} />
        </div>
        <div className="column">
          <section className="card">
            <h2>{t("Side view (to scale)")}</h2>
            <SideView a={a} hw={hw} r={r} />
          </section>
          <section className="card front-views">
            <h2>{t("9:16 camera view")}</h2>
            <FrontView a={a} hw={hw} r={r} />
            <ul className="legend">
              <li>
                <span className="swatch seam" /> {t("seam (top of the active area)")}
              </li>
              <li>
                <span className="swatch margin" /> {t("limit for the top of the head")}
              </li>
              <li>
                <span className="swatch hatch" /> {t("rendered extension")}
              </li>
              <li>
                <span className="swatch table" /> {t("table (hides the bottom)")}
              </li>
            </ul>
          </section>
          <Comparison a={a} local={r} online={online === true} hardwareChanged={hardwareChanged} />
        </div>
      </main>
    </div>
  );
}
