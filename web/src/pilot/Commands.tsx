// Command buttons, scene selection, step confirmation and manual checkboxes.
import { useEffect, useState } from "react";
import { t } from "../shared/i18n";
import type { CommandName, SessionState } from "../shared/protocol";
import { loadScenes, sceneLabel, type ListedScene } from "./utils";

/** Manual checkboxes (keys of SessionState.checks): the webcam stream does not report these. */
export const MANUAL_CHECKS: { key: string; label: string }[] = [
  { key: "battery", label: "Camera battery" },
  { key: "sd_card", label: "Card space" },
];

/** Display names of the scene brands (app names are proper nouns, "Neutral" is translated). */
const BRAND_LABELS: Record<string, string> = { cartes: "Cartes sur Table", fanfa: "Fanfa", neutral: "Neutral" };

type Send = (name: CommandName, args?: Record<string, unknown>) => Promise<boolean>;

export function Commands(props: { state: SessionState | null; connected: boolean; send: Send; locale: string }) {
  const { state, connected, send, locale } = props;
  const [scenes, setScenes] = useState<ListedScene[]>([]);
  const [lastFailure, setLastFailure] = useState<string | null>(null);
  const shooting = state?.recording.active ?? false;
  const running = state?.steps.find((s) => s.status === "running") ?? null;

  useEffect(() => {
    let cancelled = false;
    loadScenes().then((s) => !cancelled && setScenes(s));
    return () => {
      cancelled = true;
    };
  }, [connected]);

  const command = (name: CommandName, args?: Record<string, unknown>) => async () => {
    const ok = await send(name, args);
    setLastFailure(ok ? null : name);
  };

  // Brackets of the 360 camera (lighting step): exposure times read from the photos' EXIF by the server.
  const [upload, setUpload] = useState<string | null>(null);
  const sendBrackets = async (files: FileList | null) => {
    if (!files || files.length < 2) {
      setUpload(t("Choose at least two photos of the same bracket"));
      return;
    }
    const form = new FormData();
    for (const f of Array.from(files)) form.append("files", f, f.name);
    setUpload(t("Sending {n} photos…", { n: files.length }));
    try {
      const res = await fetch("/api/lighting/brackets", { method: "POST", body: form });
      const body = (await res.json().catch(() => ({}))) as { detail?: string; assigned_to?: string | null };
      setUpload(
        !res.ok
          ? t("Brackets refused: {reason}", { reason: body.detail ?? res.status })
          : body.assigned_to
            ? t("Brackets sent for the TV light capture \"{name}\"", { name: body.assigned_to })
            : t("Brackets sent"),
      );
    } catch (e) {
      setUpload(t("Brackets refused: {reason}", { reason: e instanceof Error ? e.message : String(e) }));
    }
  };

  const groups = new Map<string, ListedScene[]>();
  for (const s of scenes) {
    const g = s.brand ?? "";
    groups.set(g, [...(groups.get(g) ?? []), s]);
  }
  const option = (s: ListedScene) => (
    <option key={s.id} value={s.id}>
      {sceneLabel(s, locale)}
    </option>
  );

  return (
    <section className="panel commands">
      <h2>{t("Commands")}</h2>
      <div className="main-buttons">
        {shooting ? (
          <button type="button" className="button button-stop" onClick={command("stop")}>
            {t("Stop")}
          </button>
        ) : (
          <button type="button" className="button button-shoot" onClick={command("shoot")}>
            {t("Shoot")}
          </button>
        )}
        <button
          type="button"
          className="button button-confirm"
          onClick={command("confirm_step", running ? { key: running.key } : undefined)}
          title={running ? t("Confirm: {step}", { step: running.title }) : t("Confirm the current step")}
        >
          {t("Confirm step")}
        </button>
        {running && !shooting && (
          <button
            type="button"
            className="button"
            onClick={command("cancel")}
            title={t("Stops the running action (a backdrop render included)")}
          >
            {t("Cancel")}
          </button>
        )}
      </div>
      <div className="secondary-buttons">
        <button type="button" className="button" onClick={command("calibrate")} disabled={shooting}>
          {t("Calibrate")}
        </button>
        <button type="button" className="button" onClick={command("recalibrate")} disabled={shooting}>
          {t("Recalibrate")}
        </button>
        <button type="button" className="button" onClick={command("capture_lighting")} disabled={shooting}>
          {t("Capture lighting")}
        </button>
        <button
          type="button"
          className="button"
          onClick={command("capture_lighting", { transport: true })}
          disabled={shooting}
          title={t("Black, white zones and full white on the TV, one 360 capture each")}
        >
          {t("Measure the TV light")}
        </button>
        <button type="button" className="button" onClick={command("lighting_test")} disabled={shooting}>
          {t("Lighting test")}
        </button>
        <button type="button" className="button" onClick={command("calibrate_lens")} disabled={shooting}>
          {t("Calibrate lens")}
        </button>
        <label className={"button button-upload" + (shooting ? " disabled" : "")}>
          {t("Send the brackets")}
          <input
            type="file"
            multiple
            accept="image/*,.dng,.insp"
            disabled={shooting}
            hidden
            onChange={(e) => {
              void sendBrackets(e.target.files);
              e.target.value = "";
            }}
          />
        </label>
      </div>
      {upload && <p className="note">{upload}</p>}
      <label className="scene-choice">
        <span>{t("Scene")}</span>
        <select
          value={state?.scene_id ?? ""}
          disabled={shooting || scenes.length === 0}
          onChange={(e) => e.target.value && void command("select_scene", { scene_id: e.target.value })()}
        >
          <option value="">{scenes.length ? t("— choose —") : t("no scene")}</option>
          {[...groups.entries()].map(([group, list]) =>
            group ? (
              <optgroup key={group} label={t(BRAND_LABELS[group] ?? group)}>
                {list.map(option)}
              </optgroup>
            ) : (
              list.map(option)
            ),
          )}
        </select>
      </label>
      <div className="checks">
        {MANUAL_CHECKS.map((c) => (
          <label key={c.key} className="check">
            <input
              type="checkbox"
              checked={state?.checks[c.key] ?? false}
              onChange={(e) => void command("check", { key: c.key, value: e.target.checked })()}
            />
            {t(c.label)}
          </label>
        ))}
      </div>
      {!connected && <p className="note">{t("Link lost: commands go over HTTP if the server answers.")}</p>}
      {lastFailure && <p className="failure">{t("Command \"{name}\" not delivered", { name: lastFailure })}</p>}
    </section>
  );
}
