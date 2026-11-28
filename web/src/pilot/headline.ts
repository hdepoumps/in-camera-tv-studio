// What the big headline of the pilot says, and how large it is drawn (pure, no React).
import type { InstructionLevel } from "../shared/protocol";
import { isReadyToRecord, type LinkState } from "./link";

/** English texts of the headline built on the pilot side (translated with t() by the caller). */
export const HEADLINE_LABELS = {
  connecting: "Connecting to the main PC…",
  chooseBackdrop: "Choose a backdrop, then press Calibrate",
  pressCalibrate: "Backdrop chosen: press Calibrate",
  ready: "You can start recording",
  recording: "Recording in progress",
};

/** Step key of the server's "you can start recording" instruction (studio/orchestrator/sequence.py). */
const READY_STEP = "ready";

export interface Headline {
  /** English key (translate with t()) or a server text already translated */
  text: string;
  /** true when `text` is one of HEADLINE_LABELS (needs t()) */
  local: boolean;
  level: InstructionLevel;
  /** step key or title shown above the text */
  step?: string;
  /** show the "You can start recording" banner (once: never together with the same server instruction) */
  readyBanner: boolean;
  /** the banner replaces the headline text */
  bannerOnly: boolean;
}

/**
 * The current instruction (last `instruction` message), else the running step, else a hint of what to do next.
 * When the session is ready to record, the server's own ready instruction is not repeated above the banner.
 */
export function headline(l: LinkState): Headline {
  const ready = isReadyToRecord(l);
  const ins = l.instruction;
  if (ready && (!ins || ins.step === READY_STEP)) {
    return { text: HEADLINE_LABELS.ready, local: true, level: "action", readyBanner: true, bannerOnly: true };
  }
  // a ready instruction left over from before the take is not shown once the session is no longer ready
  if (ins && !(ins.step === READY_STEP && !ready)) return { text: ins.text, local: false, level: ins.level, step: ins.step, readyBanner: ready, bannerOnly: false };
  const running = l.state?.steps.find((s) => s.status === "running");
  if (running) {
    return {
      text: running.detail ?? running.title,
      local: false,
      level: "info",
      step: running.title,
      readyBanner: ready,
      bannerOnly: false,
    };
  }
  if (l.state?.recording?.active) {
    return { text: HEADLINE_LABELS.recording, local: true, level: "info", readyBanner: false, bannerOnly: false };
  }
  if (!l.connected) return { text: HEADLINE_LABELS.connecting, local: true, level: "info", readyBanner: false, bannerOnly: false };
  const text = l.state?.scene_id ? HEADLINE_LABELS.pressCalibrate : HEADLINE_LABELS.chooseBackdrop;
  return { text, local: true, level: "info", readyBanner: ready, bannerOnly: false };
}

export type HeadlineSize = "short" | "medium" | "long";

/** Text lengths (characters) above which the headline font steps down. */
const MEDIUM_FROM_CHARS = 40;
const LONG_FROM_CHARS = 90;
/** Words longer than this are paths or URLs: they may break anywhere instead of shrinking the font further. */
export const LONGEST_WORD_CAP = 24;

export interface HeadlineStyle {
  size: HeadlineSize;
  /** characters of the longest word (capped): the font is limited so that it fits on one line */
  longestWord: number;
  /** the text holds a token longer than LONGEST_WORD_CAP (path, URL): allow breaking it */
  breakable: boolean;
}

/** Font size class and longest word of a headline: words are never split, long texts get a smaller font. */
export function headlineStyle(text: string): HeadlineStyle {
  const n = [...text].length;
  const words = text.split(/\s+/).filter(Boolean);
  const longest = words.reduce((m, w) => Math.max(m, [...w].length), 0);
  return {
    size: n >= LONG_FROM_CHARS ? "long" : n >= MEDIUM_FROM_CHARS ? "medium" : "short",
    longestWord: Math.max(1, Math.min(LONGEST_WORD_CAP, longest)),
    breakable: longest > LONGEST_WORD_CAP,
  };
}
