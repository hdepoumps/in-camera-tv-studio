// Backdrop preparation progress and the "Backdrop on the TV" criterion (pure, no React).
//
// Progress sources, in order:
// 1. a structured `backdrop_progress` measurement (or a `backdrop` measurement object), when the server publishes one;
// 2. the detail of the running "backdrop" step, which the orchestrator currently fills with
//    TEXT_RENDER_PROGRESS / TEXT_POST_PROGRESS of studio/orchestrator/sequence.py, already translated (English or
//    French: both templates are matched, the French one read from locales/fr/orchestrator.json).
// The measurement is read tolerantly:
//   {phase: "render" | "post" | "encode" | "reuse" | "done", render: {done, total}, post: {done, total}, eta_s}
// where render / post may also be a fraction 0..1, or given as render_fraction / render_pct / render_done +
// render_total (same for post, alias post_processing), and eta_s as remaining_s / time_left_s. Without eta_s the
// time left is estimated from the progress rate (EtaEstimator).
import orchestratorFr from "../../../locales/fr/orchestrator.json";
import type { SessionState, SessionStep } from "../shared/protocol";
import type { LinkState } from "./link";

export type Criterion = SessionState["criteria"][number];

export const BACKDROP_STEP = "backdrop";
export const BACKDROP_CRITERION = "backdrop_on_tv";

/** English messages of the client-side criterion (translated by the Criteria table). */
export const BACKDROP_MESSAGE_LABELS = {
  tv: "The TV page is not connected",
  notShown: "Not shown yet: press Calibrate",
  noScene: "Choose a backdrop",
  preparing: "Preparing the backdrop…",
  failed: "The backdrop could not be prepared",
};

export interface BackdropProgress {
  phase: string | null;
  /** 0..100, null when unknown */
  renderPct: number | null;
  postPct: number | null;
  /** seconds left announced by the server */
  etaS: number | null;
}

type Raw = Record<string, unknown>;
const obj = (v: unknown): Raw | null => (v && typeof v === "object" && !Array.isArray(v) ? (v as Raw) : null);
const finite = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const clampPct = (x: number) => Math.max(0, Math.min(100, x));

/** A {done, total} pair, {fraction}, {pct} object or a bare fraction 0..1 -> percent. */
function pctOf(v: unknown): number | null {
  const n = finite(v);
  if (n !== null) return clampPct(n * 100);
  const o = obj(v);
  if (!o) return null;
  const done = finite(o.done);
  const total = finite(o.total);
  if (done !== null && total !== null && total > 0) return clampPct((100 * done) / total);
  const f = finite(o.fraction);
  if (f !== null) return clampPct(f * 100);
  const p = finite(o.pct) ?? finite(o.percent);
  return p !== null ? clampPct(p) : null;
}

function component(o: Raw, names: string[]): number | null {
  for (const name of names) {
    const direct = pctOf(o[name]);
    if (direct !== null) return direct;
    const f = finite(o[`${name}_fraction`]);
    if (f !== null) return clampPct(f * 100);
    const p = finite(o[`${name}_pct`]) ?? finite(o[`${name}_percent`]);
    if (p !== null) return clampPct(p);
    const done = finite(o[`${name}_done`]);
    const total = finite(o[`${name}_total`]);
    if (done !== null && total !== null && total > 0) return clampPct((100 * done) / total);
  }
  return null;
}

/** Progress of the backdrop preparation from the measurements, null when none is published. */
export function parseBackdropProgress(measurements: Record<string, unknown>): BackdropProgress | null {
  const o = obj(measurements.backdrop_progress) ?? obj(measurements.backdrop);
  if (!o) return null;
  const renderPct = component(o, ["render", "rendering"]);
  const postPct = component(o, ["post", "post_processing", "postprocess"]);
  const etaRaw = finite(o.eta_s) ?? finite(o.remaining_s) ?? finite(o.time_left_s);
  const phase = typeof o.phase === "string" ? o.phase : null;
  if (renderPct === null && postPct === null && etaRaw === null && phase === null) return null;
  return { phase, renderPct, postPct, etaS: etaRaw !== null && etaRaw >= 0 ? etaRaw : null };
}

// Server progress texts of the backdrop step (English keys of studio/orchestrator/sequence.py).
const STEP_PROGRESS_TEMPLATES: { phase: "render" | "post"; template: string }[] = [
  { phase: "render", template: "render {pct} % ({done}/{total} frames)" },
  { phase: "post", template: "preparation {pct} % ({done}/{total} frames)" },
];

/** Regular expression of a "{pct} % ({done}/{total} …)" template: placeholders become named number groups. */
function templateRegex(template: string): RegExp {
  const escaped = template.replace(/[.*+?^$()|[\]\\]/g, (c) => "\\" + c);
  return new RegExp(escaped.replace(/\{(pct|done|total)\}/g, (_, name: string) => `(?<${name}>\\d+)`));
}

const STEP_PROGRESS_PATTERNS: { phase: "render" | "post"; re: RegExp }[] = STEP_PROGRESS_TEMPLATES.flatMap((p) => {
  const fr = (orchestratorFr as Record<string, string>)[p.template];
  return [p.template, ...(fr ? [fr] : [])].map((tpl) => ({ phase: p.phase, re: templateRegex(tpl) }));
});

/** Progress from the translated detail of the backdrop step ("render 40 % (100/250 frames)"), null otherwise. */
export function progressFromStepDetail(detail: string | undefined): BackdropProgress | null {
  if (!detail) return null;
  for (const { phase, re } of STEP_PROGRESS_PATTERNS) {
    const g = re.exec(detail)?.groups;
    if (!g) continue;
    const done = Number(g.done);
    const total = Number(g.total);
    const pct = total > 0 ? clampPct((100 * done) / total) : clampPct(Number(g.pct));
    // the post-processing starts once the frames are rendered (or reused)
    return phase === "render"
      ? { phase, renderPct: pct, postPct: null, etaS: null }
      : { phase, renderPct: 100, postPct: pct, etaS: null };
  }
  return null;
}

/** Progress of the preparation: the measurement when published, else the running backdrop step. */
export function backdropProgress(l: LinkState): BackdropProgress | null {
  const m = parseBackdropProgress(l.measurements);
  if (m) return m;
  const step = backdropStep(l.state?.steps);
  return step?.status === "running" ? progressFromStepDetail(step.detail) : null;
}

/** Fraction 0..1 of the current stage (render, then post-processing): the time left is estimated per stage. */
export function stageFraction(p: BackdropProgress): number | null {
  if (p.phase === "done") return 1;
  if (p.phase === "render") return p.renderPct !== null ? p.renderPct / 100 : null;
  if (p.phase === "post" || p.phase === "post_processing") return p.postPct !== null ? p.postPct / 100 : null;
  if (p.postPct !== null) return p.postPct / 100;
  return p.renderPct !== null ? p.renderPct / 100 : null;
}

/** Stage of the progress (the estimate restarts when it changes). */
export function stageOf(p: BackdropProgress): string {
  return p.phase ?? (p.postPct !== null ? "post" : "render");
}

/** Fraction drop that means a new preparation started (the estimate restarts). */
const RESTART_DROP = 0.05;

/** Time left from the progress rate since the first sample of the current preparation. */
export class EtaEstimator {
  private t0: number | null = null;
  private f0 = 0;
  private last = 0;
  private stage: string | null = null;

  /** Returns the estimated seconds left in the stage, null while the rate is unknown. */
  update(fraction: number | null, nowMs: number, stage: string | null = null): number | null {
    if (fraction === null) return null;
    if (this.t0 === null || fraction < this.last - RESTART_DROP || stage !== this.stage) {
      this.stage = stage;
      this.t0 = nowMs;
      this.f0 = fraction;
    }
    this.last = fraction;
    if (fraction >= 1) return 0;
    const df = fraction - this.f0;
    const dt = (nowMs - this.t0) / 1000;
    if (!(df > 0) || !(dt > 0)) return null;
    return (dt * (1 - fraction)) / df;
  }

  reset(): void {
    this.t0 = null;
    this.last = 0;
  }
}

export function backdropStep(steps: SessionStep[] | undefined): SessionStep | undefined {
  return steps?.find((s) => s.key === BACKDROP_STEP);
}

/** The progress panel is shown while the backdrop step runs (or, without that step, while progress is reported). */
export function showBackdropProgress(l: LinkState, p: BackdropProgress | null): boolean {
  const step = backdropStep(l.state?.steps);
  if (step) return step.status === "running";
  return p !== null && p.phase !== "done";
}

/**
 * Client-side "Backdrop on the TV" criterion, unless the server already sends one with that name: ok when the
 * backdrop step succeeded and the TV page is connected (the `tv` measurement, absent in simulation); the loop
 * frame reported by the TV (`tv_loop` measurement, when published) is shown as the value.
 */
export function backdropOnTvCriterion(l: LinkState): Criterion | null {
  const s = l.state;
  if (!s) return null;
  if (s.criteria.some((c) => c.name === BACKDROP_CRITERION)) return null;
  const step = backdropStep(s.steps);
  if (!step && !s.scene_id) return null;
  const tv = obj(l.measurements.tv);
  const tvState = typeof tv?.state === "string" ? tv.state : null;
  const tvOk = tvState === null || tvState === "connected";
  const loop = obj(l.measurements.tv_loop);
  const loopIndex = loop ? finite(loop.index) : null;
  const shown = step?.status === "ok";
  const ok = shown && tvOk;
  let message = "";
  const M = BACKDROP_MESSAGE_LABELS;
  if (!tvOk) message = M.tv;
  else if (!step || step.status === "todo") message = s.scene_id ? M.notShown : M.noScene;
  else if (step.status === "running") message = M.preparing;
  else if (step.status === "failed") message = step.detail ?? M.failed;
  return {
    name: BACKDROP_CRITERION,
    ok,
    value: ok ? (loopIndex !== null ? `#${loopIndex}` : "✓") : "—",
    message,
  };
}

/** Server criteria plus the client-side backdrop criterion. */
export function withBackdropCriterion(l: LinkState): Criterion[] {
  const list = l.state?.criteria ?? [];
  const c = backdropOnTvCriterion(l);
  return c ? [...list, c] : list;
}
