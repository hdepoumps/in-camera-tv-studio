// Re-renders the component whenever the UI locale changes (web/src/shared/i18n.ts).
import { useEffect, useState } from "react";
import { getLocale, onLocaleChange, type Locale } from "../shared/i18n";

export function useLocale(): Locale {
  const [locale, setLocaleState] = useState<Locale>(getLocale());
  useEffect(() => {
    setLocaleState(getLocale());
    return onLocaleChange(setLocaleState);
  }, []);
  return locale;
}

/** Locale-aware number formatting with a fixed number of fraction digits. */
export function fmtNum(x: number, digits = 0): string {
  if (!Number.isFinite(x)) return "—";
  return new Intl.NumberFormat(getLocale() === "fr" ? "fr-FR" : "en-GB", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(x);
}
