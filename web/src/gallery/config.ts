// Gallery configuration: every hardware value or threshold comes from config/studio.yaml.
// 1) GET /api/config when the orchestrator runs; 2) otherwise config/studio.yaml (+ local.yaml in development only)
//    (?raw import) and parsed by a small YAML reader limited to the subset used by that file.
// The gallery therefore also works with a plain `npm run dev`, without the Python server.

export interface GalleryConfig {
  tv: { resolution_px: [number, number]; active_area_m: [number, number]; active_bottom_height_m: number };
  camera: { resolution_px: [number, number]; focal_px_estimate: number };
  assumptions: {
    camera_height_m: number;
    camera_to_presenter_m: number;
    presenter_to_screen_m: number;
    head_top_height_m: number;
    table_height_m: number;
    camera_to_table_m: number;
  };
  scenes: { min_lstar: number; max_dark_fraction: number; min_mean_lstar: number };
  infinite_depth_m: number;
  /** ui.locale ("en" | "fr"), null when absent */
  locale: string | null;
  /** "server" (/api/config) or "file" (config/studio.yaml read by Vite) */
  source: "server" | "file";
}

type Raw = Record<string, unknown>;

// ---------------------------------------------------------------------------
// Minimal YAML reader: indented mappings, scalars, inline lists and mappings ([...], {...}), comments.
// ---------------------------------------------------------------------------

function stripComment(line: string): string {
  let quote: string | null = null;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quote) {
      if (c === quote) quote = null;
    } else if (c === '"' || c === "'") {
      quote = c;
    } else if (c === "#" && (i === 0 || /\s/.test(line[i - 1]))) {
      return line.slice(0, i);
    }
  }
  return line;
}

function splitTopLevel(s: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let start = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (quote) {
      if (c === quote) quote = null;
      continue;
    }
    if (c === '"' || c === "'") quote = c;
    else if (c === "[" || c === "{") depth++;
    else if (c === "]" || c === "}") depth--;
    else if (c === "," && depth === 0) {
      parts.push(s.slice(start, i));
      start = i + 1;
    }
  }
  const last = s.slice(start);
  if (last.trim() !== "" || parts.length > 0) parts.push(last);
  return parts.map((p) => p.trim()).filter((p) => p !== "");
}

function colonIndex(s: string): number {
  let depth = 0;
  let quote: string | null = null;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (quote) {
      if (c === quote) quote = null;
      continue;
    }
    if (c === '"' || c === "'") quote = c;
    else if (c === "[" || c === "{") depth++;
    else if (c === "]" || c === "}") depth--;
    else if (c === ":" && depth === 0 && (i + 1 === s.length || /\s/.test(s[i + 1]))) return i;
  }
  return -1;
}

export function parseYamlScalar(raw: string): unknown {
  const s = raw.trim();
  if (s === "" || s === "~" || s === "null") return null;
  if (s === "true") return true;
  if (s === "false") return false;
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) return s.slice(1, -1);
  if (s.startsWith("[") && s.endsWith("]")) return splitTopLevel(s.slice(1, -1)).map(parseYamlScalar);
  if (s.startsWith("{") && s.endsWith("}")) {
    const o: Raw = {};
    for (const p of splitTopLevel(s.slice(1, -1))) {
      const k = colonIndex(p);
      if (k < 0) continue;
      o[p.slice(0, k).trim()] = parseYamlScalar(p.slice(k + 1));
    }
    return o;
  }
  if (/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(s)) return Number(s);
  return s;
}

/** Parses the YAML subset of config/studio.yaml (no "- " lists, no anchors, no multi-line blocks). */
export function parseSimpleYaml(text: string): Raw {
  const root: Raw = {};
  const stack: { indent: number; obj: Raw }[] = [{ indent: -1, obj: root }];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = stripComment(rawLine).replace(/\s+$/, "");
    if (line.trim() === "") continue;
    const indent = line.length - line.trimStart().length;
    const content = line.trim();
    const k = colonIndex(content);
    if (k < 0) continue;
    const key = content.slice(0, k).trim().replace(/^["']|["']$/g, "");
    const rest = content.slice(k + 1).trim();
    while (stack.length > 1 && stack[stack.length - 1].indent >= indent) stack.pop();
    const parent = stack[stack.length - 1].obj;
    if (rest === "") {
      const child: Raw = {};
      parent[key] = child;
      stack.push({ indent, obj: child });
    } else {
      parent[key] = parseYamlScalar(rest);
    }
  }
  return root;
}

export function deepMerge(base: Raw, over: Raw): Raw {
  const out: Raw = { ...base };
  for (const [k, v] of Object.entries(over)) {
    const b = out[k];
    out[k] =
      v && typeof v === "object" && !Array.isArray(v) && b && typeof b === "object" && !Array.isArray(b)
        ? deepMerge(b as Raw, v as Raw)
        : v;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Extraction
// ---------------------------------------------------------------------------

const obj = (v: unknown): Raw => (v && typeof v === "object" && !Array.isArray(v) ? (v as Raw) : {});

function num(v: unknown, name: string): number {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  throw new Error(`config: "${name}" missing or invalid`);
}

function pair(v: unknown, name: string): [number, number] {
  if (Array.isArray(v) && v.length >= 2 && typeof v[0] === "number" && typeof v[1] === "number") return [v[0], v[1]];
  throw new Error(`config: "${name}" missing or invalid`);
}

/** Extracts the gallery values from a serialised Config (server or YAML). Throws when a field is missing. */
export function extractConfig(raw: unknown, source: GalleryConfig["source"]): GalleryConfig {
  let cfg = obj(raw);
  if (!cfg.hardware && cfg.config) cfg = obj(cfg.config);
  const tv = obj(obj(cfg.hardware).tv);
  const cam = obj(obj(cfg.hardware).camera);
  const a = obj(cfg.setup_assumptions);
  const sc = obj(cfg.scenes);
  return {
    tv: {
      resolution_px: pair(tv.resolution_px, "hardware.tv.resolution_px"),
      active_area_m: pair(tv.active_area_m, "hardware.tv.active_area_m"),
      active_bottom_height_m: num(tv.active_bottom_height_m, "hardware.tv.active_bottom_height_m"),
    },
    camera: {
      resolution_px: pair(cam.resolution_px, "hardware.camera.resolution_px"),
      focal_px_estimate: num(cam.focal_px_estimate, "hardware.camera.focal_px_estimate"),
    },
    assumptions: {
      camera_height_m: num(a.camera_height_m, "setup_assumptions.camera_height_m"),
      camera_to_presenter_m: num(a.camera_to_presenter_m, "setup_assumptions.camera_to_presenter_m"),
      presenter_to_screen_m: num(a.presenter_to_screen_m, "setup_assumptions.presenter_to_screen_m"),
      head_top_height_m: num(a.head_top_height_m, "setup_assumptions.head_top_height_m"),
      table_height_m: num(a.table_height_m, "setup_assumptions.table_height_m"),
      camera_to_table_m: num(a.camera_to_table_m, "setup_assumptions.camera_to_table_m"),
    },
    scenes: {
      min_lstar: num(sc.min_lstar, "scenes.min_lstar"),
      max_dark_fraction: num(sc.max_dark_fraction, "scenes.max_dark_fraction"),
      min_mean_lstar: num(sc.min_mean_lstar, "scenes.min_mean_lstar"),
    },
    infinite_depth_m: num(obj(cfg.render).infinite_depth_m, "render.infinite_depth_m"),
    locale: typeof obj(cfg.ui).locale === "string" ? (obj(cfg.ui).locale as string) : null,
    source,
  };
}

/** Config from the YAML files (studio.yaml, then local.yaml when present). */
export function configFromFiles(studioYaml: string, localYaml?: string): GalleryConfig {
  let raw = parseSimpleYaml(studioYaml);
  if (localYaml) raw = deepMerge(raw, parseSimpleYaml(localYaml));
  return extractConfig(raw, "file");
}

// config/studio.yaml is bundled; config/local.yaml holds machine-specific overrides (paths, locale) and is not
// committed: it is read only by the development server (lazy import inside an import.meta.env.DEV branch, removed
// from production builds), never embedded in the production bundle.
const STUDIO_YAML = Object.values(
  import.meta.glob("../../../config/studio.yaml", { query: "?raw", import: "default", eager: true }) as Record<
    string,
    string
  >,
)[0];

async function localYaml(): Promise<string | undefined> {
  if (!import.meta.env.DEV) return undefined;
  const loaders = import.meta.glob("../../../config/local.yaml", { query: "?raw", import: "default" }) as Record<
    string,
    () => Promise<string>
  >;
  const load = Object.values(loaders)[0];
  return load ? load() : undefined;
}

/** /api/config when available, else config/studio.yaml read by Vite. */
export async function loadGalleryConfig(): Promise<GalleryConfig> {
  try {
    const r = await fetch("/api/config", { cache: "no-store" });
    if (r.ok && (r.headers.get("content-type") ?? "").includes("json")) return extractConfig(await r.json(), "server");
  } catch {
    // no server: read the files directly
  }
  if (!STUDIO_YAML) throw new Error("config/studio.yaml not found (and no /api/config)");
  return configFromFiles(STUDIO_YAML, await localYaml());
}
