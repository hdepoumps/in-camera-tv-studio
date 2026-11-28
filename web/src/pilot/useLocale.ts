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
