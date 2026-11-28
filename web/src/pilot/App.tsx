// Pilot console: the laptop screen in front of the presenter (dark theme, constant brightness, readable at 2 m).
import { useEffect, useRef, useState } from "react";
import { getLocale, localeChosenByUser, setLocale, t, type Locale } from "../shared/i18n";
import { usePilotLink } from "./usePilotLink";
import { useLocale } from "./useLocale";
import { deviceStatus, timers } from "./link";
import { InstructionPanel, ReadyBanner, StatusLight } from "./StatusLight";
import { BackdropProgressPanel } from "./BackdropProgress";
import { backdropProgress, backdropStep, showBackdropProgress, withBackdropCriterion } from "./backdrop";
import { headline, HEADLINE_LABELS } from "./headline";
import { CameraReturn } from "./CameraReturn";
import { Steps } from "./Steps";
import { Criteria } from "./Criteria";
import { Commands } from "./Commands";
import { Alerts } from "./Alerts";
import { LanguageToggle } from "./LanguageToggle";
import {
  audioUnlocked,
  beep,
  formatDuration,
  loadPilotConfig,
  PILOT_CONFIG_FALLBACK,
  unlockAudio,
  useClock,
  type PilotConfig,
} from "./utils";

/** Session states (SessionState.state) and their English labels. */
const STATE_LABELS: Record<string, string> = {
  idle: "Idle",
  warmup: "Warm-up",
  checks: "Settings check",
  lighting: "Lighting capture",
  empty_calibration: "Empty-set calibration",
  remove_probe: "Remove the probe",
  seating: "Seating",
  recalibration: "Recalibration",
  ready: "Ready",
  shooting: "Shooting",
  alert: "Alert",
};

export function App() {
  const locale = useLocale();
  const [config, setConfig] = useState<PilotConfig>(PILOT_CONFIG_FALLBACK);
  const [soundOn, setSoundOn] = useState(false);
  const link = usePilotLink({ onReady: beep });
  const { state } = link;
  const syncedGeneration = useRef(-1);

  useEffect(() => {
    loadPilotConfig().then(setConfig);
  }, [link.connected]);

  useEffect(() => {
    document.title = t("Studio pilot");
  });

  // Locale: adopt the server's locale until the user picks one; once picked, keep the server in sync.
  useEffect(() => {
    if (!state?.locale || !link.connected) return;
    if (!localeChosenByUser()) {
      if (state.locale !== getLocale()) setLocale(state.locale, false);
    } else if (state.locale !== getLocale() && syncedGeneration.current !== link.generation) {
      syncedGeneration.current = link.generation;
      void link.send("set_locale", { locale: getLocale() });
    }
  }, [state?.locale, link.connected, link.generation, link.send]);

  const chooseLocale = (l: Locale) => {
    setLocale(l);
    void link.send("set_locale", { locale: l });
  };

  // Unlock audio on the first gesture (browser autoplay policy).
  useEffect(() => {
    const unlock = () => {
      unlockAudio();
      setTimeout(() => setSoundOn(audioUnlocked()), 50);
    };
    window.addEventListener("pointerdown", unlock);
    window.addEventListener("keydown", unlock);
    return () => {
      window.removeEventListener("pointerdown", unlock);
      window.removeEventListener("keydown", unlock);
    };
  }, []);

  // Timers interpolated locally between two `state` messages.
  const recording = state?.recording ?? { active: false, duration_s: 0, file: null };
  const warmup = state?.warmup_remaining_s ?? null;
  const now = useClock(recording.active || (warmup !== null && warmup > 0));
  const { warmupRemaining, recordingDuration, recordingStalled } = timers(link, now);
  const devices = deviceStatus(link);

  const light = link.light ?? state?.light ?? null;

  // Headline: last `instruction` message, else the running step, else what to do next; "You can start recording"
  // appears once.
  const instruction = headline(link);
  const instructionText = t(instruction.text);
  const stepTitle =
    instruction.step !== undefined
      ? t(state?.steps.find((s) => s.key === instruction.step)?.title ?? instruction.step)
      : undefined;
  const progress = backdropProgress(link);
  const backdrop = backdropStep(state?.steps);
  const criteria = withBackdropCriterion(link);

  const headTop = link.measurements.head_top_px;

  return (
    <div className="pilot">
      <header className="bar">
        <span className={"link " + (link.connected ? "link-ok" : "link-ko")}>
          <span className="link-dot" />
          {link.connected
            ? t("Connected")
            : link.attempts > 0
              ? t("Reconnecting… ({n})", { n: link.attempts })
              : t("Connecting…")}
        </span>
        {state?.mode === "simulation" && <span className="badge-simulation">{t("SIMULATION")}</span>}
        <span className="session-state">{state ? t(STATE_LABELS[state.state] ?? state.state) : "—"}</span>
        {state?.scene_id && <span className="current-scene">{t("Scene: {id}", { id: state.scene_id })}</span>}
        {state?.mode === "real" && (
          <span className={"device " + (devices.relay === "connected" ? "device-ok" : "device-ko")}>
            {devices.relay === "connected" ? t("Relay: connected") : t("Relay: not connected")}
          </span>
        )}
        {state?.mode === "real" && (
          <span className={"device " + (devices.tv === "connected" ? "device-ok" : "device-ko")}>
            {devices.tv === "connected" ? t("TV: connected") : t("TV: not connected")}
          </span>
        )}
        <span className="spacer" />
        {!config.online && <span className="note-bar">{t("configuration offline (fallback values)")}</span>}
        {config.online && config.missing.length > 0 && (
          <span className="note-bar" title={config.missing.join(", ")}>
            {t("incomplete configuration")}
          </span>
        )}
        {!soundOn && <span className="note-bar">{t("Touch the screen to enable sound")}</span>}
        {recording.active && (
          <span className="rec-timer">
            <span className="rec-dot" /> {t("REC")} {formatDuration(recordingDuration)}
            {recordingStalled && <strong className="rec-stalled"> {t("no image received")}</strong>}
          </span>
        )}
        <LanguageToggle locale={locale} onSelect={chooseLocale} />
      </header>

      <Alerts alerts={link.alerts} onDismiss={link.dismissAlert} />

      <main className="layout">
        <section className="area-main">
          <div className="light-and-instruction">
            <StatusLight color={light} connected={link.connected} />
            {instruction.bannerOnly ? (
              <ReadyBanner text={t(HEADLINE_LABELS.ready)} />
            ) : (
              <InstructionPanel text={instructionText} level={instruction.level} step={stepTitle} />
            )}
          </div>
          {instruction.readyBanner && !instruction.bannerOnly && <ReadyBanner text={t(HEADLINE_LABELS.ready)} />}
          {showBackdropProgress(link, progress) && <BackdropProgressPanel progress={progress} detail={backdrop?.detail} />}
          {warmupRemaining !== null && (
            <div className={"warmup" + (warmupRemaining <= 0 ? " warmup-done" : "")}>
              {warmupRemaining > 0 ? (
                <>
                  {t("TV warm-up:")} <strong>{formatDuration(warmupRemaining)}</strong>
                </>
              ) : (
                t("Warm-up finished: confirm the step")
              )}
            </div>
          )}
          {recording.active && recording.file && <div className="file">{t("File: {file}", { file: recording.file })}</div>}
        </section>

        <section className="area-camera">
          <CameraReturn
            cameraWidth={config.camera_px[0]}
            cameraHeight={config.camera_px[1]}
            seamPoints={state?.seam_points_px ?? null}
            seamY={state?.seam_y_px ?? null}
            headMarginPx={config.head_margin_px}
            headTopPx={typeof headTop === "number" && Number.isFinite(headTop) ? headTop : null}
            generation={link.generation}
          />
        </section>

        <aside className="area-panels">
          <Commands state={state} connected={link.connected} send={link.send} locale={locale} />
          <Steps steps={state?.steps ?? []} />
          <Criteria criteria={criteria} />
        </aside>
      </main>
    </div>
  );
}
