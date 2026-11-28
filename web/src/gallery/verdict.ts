// Luminance verdict of a rendered view (thresholds from config/studio.yaml, section scenes).
import { t } from "../shared/i18n";
import type { LuminanceAnalysis } from "../shared/colors";
import type { GalleryConfig } from "./config";

export type Verdict = "green" | "orange" | "red";

export interface VerdictDetail {
  verdict: Verdict;
  /** reasons, already translated with t() */
  reasons: string[];
}

const pct = (x: number, digits: number) => (100 * x).toFixed(digits);

/**
 * red: a configured criterion fails (mean L* < scenes.min_mean_lstar or dark fraction > scenes.max_dark_fraction);
 * orange: the criteria hold but a few pixels are below scenes.min_lstar;
 * green: no pixel below the threshold.
 */
export function luminanceVerdict(a: LuminanceAnalysis, thresholds: GalleryConfig["scenes"]): VerdictDetail {
  const reasons: string[] = [];
  if (!Number.isFinite(a.meanLstar)) return { verdict: "red", reasons: [t("Empty image")] };
  if (a.meanLstar < thresholds.min_mean_lstar)
    reasons.push(
      t("Mean L* {value} below {min}", { value: a.meanLstar.toFixed(1), min: thresholds.min_mean_lstar }),
    );
  if (a.fractionBelow > thresholds.max_dark_fraction)
    reasons.push(
      t("{pct} % of the image below L* {threshold} (max {max} %)", {
        pct: pct(a.fractionBelow, 2),
        threshold: thresholds.min_lstar,
        max: pct(thresholds.max_dark_fraction, 0),
      }),
    );
  if (reasons.length) return { verdict: "red", reasons };
  if (a.fractionBelow > 0)
    return {
      verdict: "orange",
      reasons: [
        t("{pct} % of dark details below L* {threshold}", { pct: pct(a.fractionBelow, 2), threshold: thresholds.min_lstar }),
      ],
    };
  return { verdict: "green", reasons: [] };
}

/** Translated label of a verdict. */
export function verdictLabel(v: Verdict): string {
  if (v === "green") return t("Fine for the panel");
  if (v === "orange") return t("Acceptable: a few dark details");
  return t("Too dark for the panel");
}
