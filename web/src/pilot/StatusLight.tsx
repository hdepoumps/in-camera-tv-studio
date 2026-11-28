// Big red / orange / green status light and the current instruction in very large text (readable at 2 m).
import type { CSSProperties } from "react";
import { t } from "../shared/i18n";
import type { InstructionLevel, LightColor } from "../shared/protocol";
import { headlineStyle } from "./headline";

const LABELS: Record<LightColor, string> = { red: "Not ready", orange: "In progress", green: "Ready" };

export function StatusLight(props: { color: LightColor | null; connected: boolean }) {
  const color = props.color ?? "red";
  return (
    <div className={"light light-" + color + (props.connected ? "" : " light-off")} role="status" aria-live="polite">
      <div className="light-disc" />
      <div className="light-label">{props.connected ? t(LABELS[color]) : t("Link lost")}</div>
    </div>
  );
}

/** Props of a text whose font shrinks with its length and never splits a word (headlineStyle). */
export function fittedTextProps(text: string, base: string): { className: string; style: CSSProperties } {
  const s = headlineStyle(text);
  return {
    className: `${base} fit-${s.size}${s.breakable ? " fit-breakable" : ""}`,
    style: { "--longest-word": s.longestWord } as CSSProperties,
  };
}

export function InstructionPanel(props: { text: string; level: InstructionLevel; step?: string }) {
  return (
    <div className={"instruction instruction-" + props.level} aria-live="polite">
      {props.step && <div className="instruction-step">{props.step}</div>}
      <div {...fittedTextProps(props.text, "instruction-text")}>{props.text}</div>
    </div>
  );
}

/** "You can start recording": shown once (the server's ready instruction is not repeated above it). */
export function ReadyBanner(props: { text: string }) {
  return (
    <div className="ready-box" role="status">
      <div {...fittedTextProps(props.text, "ready-message")}>{props.text}</div>
    </div>
  );
}
