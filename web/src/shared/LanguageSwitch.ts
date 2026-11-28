// Tiny framework-free EN / FR language switch (any page). Uses setLocale from i18n.ts and follows onLocaleChange,
// so every switch on the page stays in sync.
import { getLocale, onLocaleChange, setLocale, t, type Locale } from "./i18n";

const LOCALES: { code: Locale; label: string }[] = [
  { code: "en", label: "EN" },
  { code: "fr", label: "FR" },
];

const STYLE_ID = "language-switch-style";
const STYLE = `
.language-switch { display: inline-flex; gap: 0; border: 1px solid currentColor; border-radius: 4px; overflow: hidden;
  font: 600 12px/1 system-ui, sans-serif; vertical-align: middle; }
.language-switch button { all: unset; cursor: pointer; padding: 4px 8px; opacity: 0.6; }
.language-switch button[aria-pressed="true"] { opacity: 1; background: rgba(127, 127, 127, 0.3); }
.language-switch button:focus-visible { outline: 2px solid currentColor; outline-offset: -2px; }
`;

export interface LanguageSwitch {
  element: HTMLElement;
  /** Remove the widget and stop listening to locale changes. */
  destroy(): void;
}

/** Append an EN / FR switch to `container`. */
export function createLanguageSwitch(container: HTMLElement): LanguageSwitch {
  if (!document.getElementById(STYLE_ID)) {
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = STYLE;
    document.head.appendChild(style);
  }
  const root = document.createElement("div");
  root.className = "language-switch";
  root.setAttribute("role", "group");
  const buttons = LOCALES.map(({ code, label }) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.lang = code;
    b.addEventListener("click", () => setLocale(code));
    root.appendChild(b);
    return { code, b };
  });
  const refresh = (l: Locale) => {
    root.setAttribute("aria-label", t("Language"));
    root.title = t("Language");
    for (const { code, b } of buttons) b.setAttribute("aria-pressed", String(code === l));
  };
  refresh(getLocale());
  const unsubscribe = onLocaleChange(refresh);
  container.appendChild(root);
  return {
    element: root,
    destroy() {
      unsubscribe();
      root.remove();
    },
  };
}
