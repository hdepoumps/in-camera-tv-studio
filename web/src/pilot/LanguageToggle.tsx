// EN / FR switch. On the pilot page, `onSelect` also sends set_locale so server-generated texts switch language.
import { t, type Locale } from "../shared/i18n";

export function LanguageToggle(props: { locale: Locale; onSelect: (l: Locale) => void }) {
  return (
    <div className="lang-toggle" role="group" aria-label={t("Language")}>
      {(["en", "fr"] as const).map((l) => (
        <button
          key={l}
          type="button"
          className={"lang-button" + (props.locale === l ? " lang-active" : "")}
          aria-pressed={props.locale === l}
          onClick={() => props.onSelect(l)}
        >
          {l.toUpperCase()}
        </button>
      ))}
    </div>
  );
}
