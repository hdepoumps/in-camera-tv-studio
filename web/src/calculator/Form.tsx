// Assumption form: slider + numeric field for each value.
import { t } from "../shared/i18n";
import type { Assumptions, CalcHardware } from "./calc";

interface FieldDef {
  label: string; // English, translated at render time
  min: number;
  max: number;
  step: number;
  unit: string;
}

/** Slider bounds (UI only; the default values come from the configuration). */
const ASSUMPTION_FIELDS: Record<keyof Assumptions, FieldDef> = {
  camera_height_m: { label: "Camera height (c)", min: 0.5, max: 2.0, step: 0.005, unit: "m" },
  camera_to_presenter_m: { label: "Camera to presenter (d_s)", min: 0.8, max: 5.0, step: 0.01, unit: "m" },
  presenter_to_screen_m: { label: "Presenter to screen (g)", min: 0.02, max: 1.2, step: 0.005, unit: "m" },
  head_top_height_m: { label: "Top of the head (seated)", min: 0.9, max: 1.8, step: 0.005, unit: "m" },
  head_margin_m: { label: "Margin below the screen top", min: 0, max: 0.3, step: 0.005, unit: "m" },
  table_height_m: { label: "Table height", min: 0.3, max: 1.2, step: 0.005, unit: "m" },
  camera_to_table_m: { label: "Camera to table front edge", min: 0.3, max: 4.5, step: 0.01, unit: "m" },
};

function Field(props: { def: FieldDef; value: number; onChange: (v: number) => void; changed?: boolean }) {
  const { def, value, onChange, changed } = props;
  const update = (text: string) => {
    const v = parseFloat(text.replace(",", "."));
    if (Number.isFinite(v)) onChange(v);
  };
  return (
    <label className={"field" + (changed ? " field-changed" : "")}>
      <span className="field-label">{t(def.label)}</span>
      <span className="field-input">
        <input type="range" min={def.min} max={def.max} step={def.step} value={value} onChange={(e) => update(e.target.value)} />
        <input
          type="number"
          min={def.min}
          max={def.max}
          step={def.step}
          value={Number(value.toFixed(4))}
          onChange={(e) => update(e.target.value)}
        />
        <span className="unit">{def.unit}</span>
      </span>
    </label>
  );
}

export function AssumptionsForm(props: { assumptions: Assumptions; reference: Assumptions; onChange: (a: Assumptions) => void }) {
  const { assumptions, reference, onChange } = props;
  return (
    <fieldset className="form">
      <legend>{t("Setup assumptions")}</legend>
      {(Object.keys(ASSUMPTION_FIELDS) as (keyof Assumptions)[]).map((key) => (
        <Field
          key={key}
          def={ASSUMPTION_FIELDS[key]}
          value={assumptions[key]}
          changed={assumptions[key] !== reference[key]}
          onChange={(v) => onChange({ ...assumptions, [key]: v })}
        />
      ))}
    </fieldset>
  );
}

/** A few hardware values that can be tried locally (e.g. TV mounting height, focal length after ChArUco). */
export function HardwareForm(props: { hardware: CalcHardware; reference: CalcHardware; onChange: (h: CalcHardware) => void }) {
  const { hardware, reference, onChange } = props;
  return (
    <fieldset className="form">
      <legend>{t("Hardware (local trials)")}</legend>
      <Field
        def={{ label: "Bottom of the active area above the floor", min: 0.1, max: 1.5, step: 0.005, unit: "m" }}
        value={hardware.tv.active_bottom_height_m}
        changed={hardware.tv.active_bottom_height_m !== reference.tv.active_bottom_height_m}
        onChange={(v) => onChange({ ...hardware, tv: { ...hardware.tv, active_bottom_height_m: v } })}
      />
      <Field
        def={{ label: "Estimated focal length (for a 1920 px high image)", min: 1000, max: 8000, step: 10, unit: "px" }}
        value={hardware.camera.focal_px_estimate}
        changed={hardware.camera.focal_px_estimate !== reference.camera.focal_px_estimate}
        onChange={(v) => onChange({ ...hardware, camera: { ...hardware.camera, focal_px_estimate: v } })}
      />
      <Field
        def={{ label: "Equivalent aperture (N)", min: 1.0, max: 22, step: 0.1, unit: "" }}
        value={hardware.camera.aperture_equiv}
        changed={hardware.camera.aperture_equiv !== reference.camera.aperture_equiv}
        onChange={(v) => onChange({ ...hardware, camera: { ...hardware.camera, aperture_equiv: v } })}
      />
    </fieldset>
  );
}
