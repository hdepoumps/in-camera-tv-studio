// UI translation (English / French). The English text is the key; catalogs live in locales/fr.json and locales/fr/*.json at the repo root
// (bundled here, so pages also work without the server). Every page shows a language switch (EN / FR).
// Initial locale: ?lang= in the URL, then localStorage "locale", then the server's ui.locale (call setLocale), then "en".
import frCommon from "../../../locales/fr.json";

// One French fragment per module (locales/fr/*.json), merged with the common catalog.
const frFragments = import.meta.glob("../../../locales/fr/*.json", { eager: true, import: "default" }) as Record<
  string,
  Record<string, string>
>;

export type Locale = "en" | "fr";
const CATALOGS: Record<Locale, Record<string, string>> = {
  en: {},
  fr: Object.assign({}, frCommon as Record<string, string>, ...Object.values(frFragments)),
};
const listeners = new Set<(l: Locale) => void>();
let current: Locale = initialLocale();

function initialLocale(): Locale {
  try {
    const q = new URLSearchParams(location.search).get("lang");
    if (q === "fr" || q === "en") return q;
    const s = localStorage.getItem("locale");
    if (s === "fr" || s === "en") return s;
  } catch {
    /* no browser globals (tests) or blocked storage */
  }
  return "en";
}

/** True when the user (URL or saved choice) already picked a locale: the server default must not override it. */
export function localeChosenByUser(): boolean {
  try {
    if (new URLSearchParams(location.search).get("lang")) return true;
    return localStorage.getItem("locale") !== null;
  } catch {
    return false;
  }
}

export function getLocale(): Locale {
  return current;
}

/** Set the locale and notify listeners. */
export function setLocale(locale: string, persist = true): void {
  if (locale !== "fr" && locale !== "en") return;
  current = locale;
  if (persist) {
    try {
      localStorage.setItem("locale", locale);
    } catch {
      /* ignore */
    }
  }
  listeners.forEach((f) => f(current));
}

export function onLocaleChange(f: (l: Locale) => void): () => void {
  listeners.add(f);
  return () => listeners.delete(f);
}

/** Translate an English UI string; {name} placeholders are replaced by params. */
export function t(text: string, params?: Record<string, string | number>): string {
  let out = CATALOGS[current][text] ?? text;
  if (params) for (const [k, v] of Object.entries(params)) out = out.split(`{${k}}`).join(String(v));
  return out;
}
