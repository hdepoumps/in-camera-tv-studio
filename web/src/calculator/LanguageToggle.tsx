// EN / FR switch of the calculator page.
import { setLocale, t } from "../shared/i18n";
import { useLocale } from "./useLocale";

export function LanguageToggle() {
  const locale = useLocale();
  return (
    <div className="lang-toggle" role="group" aria-label={t("Language")}>
      {(["en", "fr"] as const).map((l) => (
        <button
          key={l}
          type="button"
          className={"lang-button" + (locale === l ? " lang-active" : "")}
          aria-pressed={locale === l}
          onClick={() => setLocale(l)}
        >
          {l.toUpperCase()}
        </button>
      ))}
    </div>
  );
}
