// Scene gallery (web/gallery.html): browse the backdrop proposals of scenes/*/scene.json as the camera and the TV will
// see them, with the seam, the presenter, the table and a luminance check. No React; three.js through the shared
// engine (camera.ts, scene.ts, render.ts), so what is shown here is exactly what the TV page renders.
// Scenes are bundled by Vite (import.meta.glob): the page works without the Python server.
import "./gallery.css";
import type * as THREE from "three";
import {
  cameraForSize,
  createCameraViewCamera,
  createTVViewCamera,
  depthPlanes,
  estimatedCamera,
  poseFromAssumptions,
} from "../shared/camera";
import { analyzeLuminance, hexToLstar, type LuminanceAnalysis } from "../shared/colors";
import { getLocale, localeChosenByUser, onLocaleChange, setLocale, t } from "../shared/i18n";
import { createLanguageSwitch } from "../shared/LanguageSwitch";
import type { CameraModel, TVInfo, TVPose } from "../shared/protocol";
import { createOffscreenRenderer, renderView } from "../shared/render";
import { buildScene, disposeScene, sceneBox } from "../shared/scene";
import type { Scene } from "../shared/scene-types";
import { loadGalleryConfig, type GalleryConfig } from "./config";
import { computeOverlays, drawOverlays } from "./overlays";
import { blenderInfo, previewOverlays, type BlenderStatus } from "./blender";
import { luminanceVerdict, verdictLabel } from "./verdict";

/** Preview renders are a fraction of the real image sizes (camera stream, TV output): display only. */
const CAMERA_PREVIEW_DIVISOR = 2;
const TV_PREVIEW_DIVISOR = 4;
/** Slider ranges around the configured assumptions (metres). */
const GAP_RANGE_M: [number, number] = [-0.2, 0.3];
const CAMERA_HEIGHT_RANGE_M: [number, number] = [-0.25, 0.25];
const SLIDER_STEP_M = 0.01;
const BRAND_ORDER: Scene["brand"][] = ["cartes", "fanfa", "neutral"];

// ---------------------------------------------------------------------------
// Scenes (bundled)
// ---------------------------------------------------------------------------

interface Entry {
  id: string;
  scene: Scene;
  baseUrl: string;
}

const SCENE_DATA = import.meta.glob("../../../scenes/*/scene.json", { eager: true, import: "default" }) as Record<
  string,
  Scene
>;
const SCENE_URLS = import.meta.glob("../../../scenes/*/scene.json", {
  eager: true,
  query: "?url",
  import: "default",
}) as Record<string, string>;

function sceneEntries(): Entry[] {
  const out: Entry[] = [];
  for (const [key, scene] of Object.entries(SCENE_DATA)) {
    if (!scene || typeof scene !== "object" || !Array.isArray(scene.objects)) continue;
    const folder = key.split("/").slice(-2, -1)[0];
    const url = SCENE_URLS[key];
    // In development Vite serves the scene folder itself (models next to scene.json); a production build is served
    // by the orchestrator, which exposes the scenes folder under /scene-files/.
    const baseUrl = import.meta.env.DEV && url ? url.slice(0, url.lastIndexOf("/") + 1) : `/scene-files/${folder}/`;
    out.push({ id: scene.id ?? folder, scene, baseUrl });
  }
  const rank = (b: Scene["brand"]) => {
    const i = BRAND_ORDER.indexOf(b);
    return i < 0 ? BRAND_ORDER.length : i;
  };
  return out.sort((a, b) => rank(a.scene.brand) - rank(b.scene.brand) || a.id.localeCompare(b.id));
}

function sceneName(s: Scene): string {
  return s.translations?.[getLocale()]?.name ?? s.name;
}

function sceneDescription(s: Scene): string {
  return s.translations?.[getLocale()]?.description ?? s.description;
}

function brandLabel(b: Scene["brand"]): string {
  if (b === "cartes") return "Cartes sur Table"; // brand names are not translated
  if (b === "fanfa") return "Fanfa";
  return t("Neutral");
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, parent?: HTMLElement): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (parent) parent.appendChild(e);
  return e;
}

const app = document.getElementById("app") ?? document.body;
const header = el("header", "g-header", app);
const titleEl = el("h1", "g-title", header);
const sourceEl = el("span", "g-source", header);
const langBox = el("span", "g-lang", header);
createLanguageSwitch(langBox);

const layout = el("div", "g-layout", app);
const listEl = el("nav", "g-list", layout);
const mainEl = el("main", "g-main", layout);

const info = el("section", "g-info", mainEl);
const nameRow = el("div", "g-name-row", info);
const nameEl = el("h2", "g-name", nameRow);
const badgeEl = el("span", "g-badge", nameRow);
const descEl = el("p", "g-desc", info);
const metaEl = el("p", "g-meta", info);

const views = el("div", "g-views", mainEl);
const cams = el("div", "g-cams", views);
const camFig = el("figure", "g-cam", cams);
const camStack = el("div", "g-stack", camFig);
const camCanvas = el("canvas", "g-render", camStack);
const overlayCanvas = el("canvas", "g-overlay", camStack);
const camCaption = el("figcaption", "", camFig);

// Blender preview (scene.blender.preview): camera view rendered by Blender at the assumed pose, same overlays.
const blenderFig = el("figure", "g-cam g-blender", cams);
const blenderStack = el("div", "g-stack", blenderFig);
const blenderImg = el("img", "g-preview", blenderStack);
blenderImg.alt = "";
blenderImg.decoding = "async";
const blenderOverlay = el("canvas", "g-overlay", blenderStack);
const blenderCaption = el("figcaption", "", blenderFig);
blenderFig.hidden = true;

const side = el("div", "g-side", views);
const tvFig = el("figure", "g-tv", side);
const tvCanvas = el("canvas", "g-render", tvFig);
const tvCaption = el("figcaption", "", tvFig);

const lumBox = el("section", "g-box", side);
const lumTitle = el("h3", "", lumBox);
const lumVerdict = el("p", "g-verdict", lumBox);
const lumStats = el("p", "g-stats", lumBox);
const lumReasons = el("ul", "g-reasons", lumBox);

const palBox = el("section", "g-box", side);
const palTitle = el("h3", "", palBox);
const palList = el("div", "g-palette", palBox);

const ctrlBox = el("section", "g-box g-controls", side);
const ctrlTitle = el("h3", "", ctrlBox);
const overlayLabel = el("label", "g-check", ctrlBox);
const overlayToggle = el("input", "", overlayLabel);
overlayToggle.type = "checkbox";
overlayToggle.checked = true;
const overlayText = el("span", "", overlayLabel);
const gapLabel = el("label", "g-slider", ctrlBox);
const gapText = el("span", "", gapLabel);
const gapInput = el("input", "", gapLabel);
gapInput.type = "range";
const heightLabel = el("label", "g-slider", ctrlBox);
const heightText = el("span", "", heightLabel);
const heightInput = el("input", "", heightLabel);
heightInput.type = "range";
const buttons = el("div", "g-buttons", ctrlBox);
const resetButton = el("button", "", buttons);
const exportButton = el("button", "g-primary", buttons);
const hintEl = el("p", "g-hint", ctrlBox);

const warnBox = el("section", "g-box g-warnings", side);
const warnTitle = el("h3", "", warnBox);
const warnList = el("ul", "", warnBox);

const statusEl = el("p", "g-status", mainEl);

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const entries = sceneEntries();
let cfg: GalleryConfig | null = null;
let index = 0;
let gap = 0;
let cameraHeight = 0;
let built: { object3d: THREE.Scene; warnings: string[] } | null = null;
let builtFor = -1;
let buildToken = 0;
let lastAnalysis: LuminanceAnalysis | null = null;
let camRenderer: THREE.WebGLRenderer | null = null;
let tvRenderer: THREE.WebGLRenderer | null = null;

function previewSizes(c: GalleryConfig): { cam: [number, number]; tv: [number, number] } {
  const [cw, ch] = c.camera.resolution_px;
  const [tw, th] = c.tv.resolution_px;
  return {
    cam: [Math.round(cw / CAMERA_PREVIEW_DIVISOR), Math.round(ch / CAMERA_PREVIEW_DIVISOR)],
    tv: [Math.round(tw / TV_PREVIEW_DIVISOR), Math.round(th / TV_PREVIEW_DIVISOR)],
  };
}

function currentPose(c: GalleryConfig): { cam: CameraModel; pose: TVPose; tv: TVInfo } {
  const cam = estimatedCamera(c.camera.resolution_px[0], c.camera.resolution_px[1], c.camera.focal_px_estimate);
  const tv: TVInfo = { resolution_px: c.tv.resolution_px, active_area_m: c.tv.active_area_m };
  const pose = poseFromAssumptions(
    {
      camera_height_m: cameraHeight,
      camera_to_presenter_m: c.assumptions.camera_to_presenter_m,
      presenter_to_screen_m: gap,
    },
    { ...tv, active_bottom_height_m: c.tv.active_bottom_height_m },
  );
  return { cam, pose, tv };
}

// ---------------------------------------------------------------------------
// Texts (re-applied on every locale change)
// ---------------------------------------------------------------------------

function renderStaticTexts(): void {
  document.title = t("Scene gallery");
  document.documentElement.lang = getLocale();
  titleEl.textContent = t("Scene gallery");
  sourceEl.textContent = cfg
    ? cfg.source === "server"
      ? t("Configuration: server")
      : t("Configuration: config/studio.yaml")
    : "";
  camCaption.textContent = t("Camera view (9:16)");
  tvCaption.textContent = t("TV view (16:9)");
  lumTitle.textContent = t("Luminance (camera view)");
  palTitle.textContent = t("Palette");
  ctrlTitle.textContent = t("Setup");
  overlayText.textContent = t("Show overlays");
  resetButton.textContent = t("Reset");
  exportButton.textContent = t("Export PNG");
  hintEl.textContent = t("Arrow keys: previous / next scene");
  warnTitle.textContent = t("Engine messages");
  updateSliderTexts();
}

function updateSliderTexts(): void {
  gapText.textContent = t("Presenter to screen: {cm} cm", { cm: Math.round(gap * 100) });
  heightText.textContent = t("Camera height: {cm} cm", { cm: Math.round(cameraHeight * 100) });
}

function renderList(): void {
  listEl.textContent = "";
  for (const brand of BRAND_ORDER) {
    const items = entries.map((e, i) => [e, i] as const).filter(([e]) => e.scene.brand === brand);
    if (!items.length) continue;
    el("h3", "g-brand", listEl).textContent = brandLabel(brand);
    const ul = el("ul", "", listEl);
    for (const [e, i] of items) {
      const li = el("li", "", ul);
      const b = el("button", i === index ? "g-item g-active" : "g-item", li);
      b.type = "button";
      b.textContent = sceneName(e.scene);
      b.title = e.id;
      b.setAttribute("aria-current", String(i === index));
      b.addEventListener("click", () => select(i));
    }
  }
}

function countGltf(objects: Scene["objects"]): number {
  let n = 0;
  for (const o of objects) {
    if (o.type === "gltf") n++;
    else if (o.type === "group") n += countGltf(o.children);
  }
  return n;
}

function renderInfo(): void {
  const e = entries[index];
  if (!e) return;
  const s = e.scene;
  nameEl.textContent = sceneName(s);
  descEl.textContent = sceneDescription(s);
  const d = s.key_light.direction;
  const ringLight = d[0] < -0.1 ? t("Ring light: left") : d[0] > 0.1 ? t("Ring light: right") : t("Ring light: centre");
  const parts = [
    brandLabel(s.brand),
    ringLight,
    t("Key light {k} K", { k: s.key_light.color_temperature_k }),
    t("{n} Pixal3D props to make", { n: countGltf(s.objects) }),
  ];
  metaEl.textContent = parts.join("  ·  ");
  renderBlender();
}

// ---------------------------------------------------------------------------
// Blender status and preview
// ---------------------------------------------------------------------------

let previewState: "none" | "loading" | "ok" | "missing" = "none";

function statusLabel(s: BlenderStatus): string {
  return s === "blockout" ? t("Blockout") : s === "draft" ? t("Draft") : t("Final");
}

function renderBlender(): void {
  const e = entries[index];
  const b = e ? blenderInfo(e.scene, e.baseUrl) : null;
  badgeEl.hidden = !b;
  if (b) {
    badgeEl.className = `g-badge g-badge-${b.status ?? "unknown"}`;
    badgeEl.textContent = b.status
      ? t("Blender: {status}", { status: statusLabel(b.status) })
      : t("Blender scene");
    badgeEl.title =
      b.loopFrames !== null && b.fps !== null
        ? b.loopFrames > 1
          ? t("Seamless loop: {frames} frames at {fps} fps", { frames: b.loopFrames, fps: b.fps })
          : t("Static backdrop")
        : "";
  }
  const url = b?.previewUrl ?? null;
  blenderFig.hidden = url === null;
  views.classList.toggle("g-has-preview", url !== null);
  if (url === null) {
    previewState = "none";
    blenderImg.removeAttribute("src");
    delete blenderImg.dataset.src;
    return;
  }
  if (blenderImg.dataset.src !== url) {
    blenderImg.dataset.src = url;
    previewState = "loading";
    blenderImg.src = url;
  }
  renderBlenderCaption();
}

function renderBlenderCaption(): void {
  const path = entries[index]?.scene.blender?.preview ?? "";
  blenderCaption.textContent =
    previewState === "missing"
      ? t("Blender preview not found: {path}", { path })
      : previewState === "loading"
        ? t("Loading the Blender preview...")
        : t("Blender preview (camera view, assumed setup)");
}

function drawPreviewOverlays(): void {
  const g = blenderOverlay.getContext("2d");
  if (!g) return;
  if (!cfg || previewState !== "ok") {
    g.clearRect(0, 0, blenderOverlay.width, blenderOverlay.height);
    return;
  }
  const w = blenderImg.naturalWidth;
  const h = blenderImg.naturalHeight;
  blenderOverlay.width = w;
  blenderOverlay.height = h;
  g.clearRect(0, 0, w, h);
  if (overlayToggle.checked) drawOverlays(g, previewOverlays(cfg, w, h));
}

blenderImg.addEventListener("load", () => {
  previewState = "ok";
  drawPreviewOverlays();
  renderBlenderCaption();
});
blenderImg.addEventListener("error", () => {
  if (!blenderImg.dataset.src) return;
  previewState = "missing";
  drawPreviewOverlays();
  renderBlenderCaption();
});

function renderPalette(): void {
  palList.textContent = "";
  const e = entries[index];
  if (!e || !cfg) return;
  const threshold = Math.max(cfg.scenes.min_lstar, e.scene.constraints?.min_lstar ?? -Infinity);
  for (const [name, hex] of Object.entries(e.scene.palette)) {
    const L = hexToLstar(hex);
    const item = el("div", L < threshold ? "g-swatch g-dark" : "g-swatch", palList);
    const chip = el("span", "g-chip", item);
    chip.style.background = hex;
    const label = el("span", "", item);
    label.textContent = `${name} ${hex} · L* ${L.toFixed(0)}`;
    if (L < threshold) item.title = t("Below L* {threshold}: avoid large areas", { threshold });
  }
}

function renderLuminance(): void {
  lumReasons.textContent = "";
  if (!cfg || !lastAnalysis) {
    lumVerdict.textContent = "";
    lumStats.textContent = "";
    return;
  }
  const v = luminanceVerdict(lastAnalysis, cfg.scenes);
  lumVerdict.className = `g-verdict g-${v.verdict}`;
  lumVerdict.textContent = verdictLabel(v.verdict);
  lumStats.textContent = t("Mean L* {mean} · min {min} · {pct} % below L* {threshold}", {
    mean: lastAnalysis.meanLstar.toFixed(1),
    min: lastAnalysis.minLstar.toFixed(1),
    pct: (100 * lastAnalysis.fractionBelow).toFixed(2),
    threshold: cfg.scenes.min_lstar,
  });
  for (const r of v.reasons) el("li", "", lumReasons).textContent = r;
}

function renderWarnings(): void {
  warnList.textContent = "";
  const w = built?.warnings ?? [];
  warnBox.hidden = w.length === 0;
  for (const m of w) el("li", "", warnList).textContent = m;
}

function renderAllTexts(): void {
  renderStaticTexts();
  renderList();
  renderInfo();
  renderPalette();
  renderLuminance();
  renderWarnings();
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function putPixels(canvas: HTMLCanvasElement, rgba: Uint8ClampedArray, w: number, h: number): void {
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext("2d", { colorSpace: "srgb" });
  if (!g) return;
  g.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
}

function renderViews(): void {
  if (!cfg || !built) return;
  const { cam, pose, tv } = currentPose(cfg);
  const sizes = previewSizes(cfg);
  const [cw, ch] = sizes.cam;
  const [tw, th] = sizes.tv;
  camRenderer ??= createOffscreenRenderer(cw, ch);
  tvRenderer ??= createOffscreenRenderer(tw, th);
  const { near, far } = depthPlanes(sceneBox(built.object3d), pose);

  const camSmall = cameraForSize(cam, cw, ch);
  const camView = renderView(camRenderer, built.object3d, createCameraViewCamera(camSmall, pose, near, far), cw, ch);
  putPixels(camCanvas, camView.color, cw, ch);
  lastAnalysis = analyzeLuminance(camView.color, { thresholdLstar: cfg.scenes.min_lstar });

  const tvView = renderView(tvRenderer, built.object3d, createTVViewCamera(pose, tv, near, far), tw, th);
  putPixels(tvCanvas, tvView.color, tw, th);

  overlayCanvas.width = cw;
  overlayCanvas.height = ch;
  const g = overlayCanvas.getContext("2d");
  if (g) {
    g.clearRect(0, 0, cw, ch);
    if (overlayToggle.checked) {
      drawOverlays(g, computeOverlays(camSmall, pose, cfg, { ...cfg.assumptions }));
    }
  }
  renderLuminance();
}

async function showScene(i: number): Promise<void> {
  const e = entries[i];
  if (!e || !cfg) return;
  const token = ++buildToken;
  statusEl.textContent = t("Building the scene...");
  try {
    const result = await buildScene(structuredClone(e.scene), e.baseUrl);
    if (token !== buildToken) {
      disposeScene(result.object3d);
      return;
    }
    if (built) disposeScene(built.object3d);
    built = result;
    builtFor = i;
    renderViews();
    renderWarnings();
    statusEl.textContent = "";
  } catch (err) {
    if (token === buildToken) statusEl.textContent = t("Cannot render the scene: {message}", { message: String(err) });
  }
}

function select(i: number): void {
  if (!entries.length) return;
  index = ((i % entries.length) + entries.length) % entries.length;
  try {
    const u = new URL(location.href);
    u.searchParams.set("scene", entries[index].id);
    history.replaceState(null, "", u);
  } catch {
    /* ignore */
  }
  renderList();
  renderInfo();
  renderPalette();
  lastAnalysis = null;
  renderLuminance();
  void showScene(index);
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

function setupSliders(c: GalleryConfig): void {
  const a = c.assumptions;
  const conf = (input: HTMLInputElement, base: number, range: [number, number]) => {
    input.min = String(Math.max(SLIDER_STEP_M, base + range[0]));
    input.max = String(base + range[1]);
    input.step = String(SLIDER_STEP_M);
    input.value = String(base);
  };
  conf(gapInput, a.presenter_to_screen_m, GAP_RANGE_M);
  conf(heightInput, a.camera_height_m, CAMERA_HEIGHT_RANGE_M);
  gap = a.presenter_to_screen_m;
  cameraHeight = a.camera_height_m;
}

gapInput.addEventListener("input", () => {
  gap = Number(gapInput.value);
  updateSliderTexts();
  renderViews();
});
heightInput.addEventListener("input", () => {
  cameraHeight = Number(heightInput.value);
  updateSliderTexts();
  renderViews();
});
overlayToggle.addEventListener("change", () => {
  renderViews();
  drawPreviewOverlays();
});
resetButton.addEventListener("click", () => {
  if (!cfg) return;
  setupSliders(cfg);
  updateSliderTexts();
  renderViews();
});

exportButton.addEventListener("click", () => {
  const e = entries[index];
  if (!e || !camCanvas.width) return;
  const out = document.createElement("canvas");
  out.width = camCanvas.width;
  out.height = camCanvas.height;
  const g = out.getContext("2d");
  if (!g) return;
  g.drawImage(camCanvas, 0, 0);
  if (overlayToggle.checked) g.drawImage(overlayCanvas, 0, 0);
  out.toBlob((blob) => {
    if (!blob) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${e.id}-camera${overlayToggle.checked ? "-overlays" : ""}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, "image/png");
});

document.addEventListener("keydown", (ev) => {
  const target = ev.target as HTMLElement | null;
  if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
  if (ev.key === "ArrowDown" || ev.key === "ArrowRight") {
    select(index + 1);
    ev.preventDefault();
  } else if (ev.key === "ArrowUp" || ev.key === "ArrowLeft") {
    select(index - 1);
    ev.preventDefault();
  }
});

onLocaleChange(() => {
  renderAllTexts();
  // The engine's warnings are translated when the scene is built: rebuild to get them in the new language.
  if (builtFor >= 0) void showScene(builtFor);
});

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

async function start(): Promise<void> {
  renderStaticTexts();
  if (!entries.length) {
    statusEl.textContent = t("No scene found in scenes/.");
    return;
  }
  const wanted = new URLSearchParams(location.search).get("scene");
  const found = entries.findIndex((e) => e.id === wanted);
  index = found >= 0 ? found : 0;
  try {
    cfg = await loadGalleryConfig();
  } catch (err) {
    statusEl.textContent = t("Configuration unavailable: {message}", { message: String(err) });
    renderList();
    renderInfo();
    return;
  }
  // The server's ui.locale applies unless the user already picked a language (?lang= or the switch).
  if (cfg.locale && !localeChosenByUser()) setLocale(cfg.locale, false);
  setupSliders(cfg);
  renderAllTexts();
  select(index);
}

void start();
