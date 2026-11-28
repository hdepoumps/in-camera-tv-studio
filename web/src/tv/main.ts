// TV page (HDMI output of the main PC): mid-grey idle screen, pixel-exact patterns, looping backdrops (tv.play_loop,
// loop-player.ts), live scene preview, offscreen render service. No React. Protocol: ARCHITECTURE.md §7, §12 and
// web/src/shared/protocol.ts.
// Keys: F full screen, D diagnostics panel, L toggle EN / FR, T take over the TV link from another TV page.
// Self-test mode (no /ws/tv link): tv.html?selftest=video&url=...&png=... (selftest.ts).
import * as THREE from "three";
import type { MessageToTV } from "../shared/protocol";
import { createTVViewCamera, depthPlanes } from "../shared/camera";
import { buildScene, disposeScene, loadScene, sceneBox } from "../shared/scene";
import { configureOutput } from "../shared/render";
import { getLocale, localeChosenByUser, onLocaleChange, setLocale, t } from "../shared/i18n";
import { createLanguageSwitch } from "../shared/LanguageSwitch";
import { TVLink, type LinkState } from "./link";
import { cssColor, getConfig, tvInfoOrConfig, type TVPageConfig } from "./config";
import { RenderService, sceneFilesBase, sceneUrl } from "./render-service";
import { forcedBackend, LoopPlayer, type LoopBackend } from "./loop-player";
import {
  ClockEstimator,
  clockSample,
  PING_PERIOD_MS,
  presentationTimeMs,
  reportDue,
  VsyncEstimator,
} from "./loop-sync";
import { parseSelfTestParams, runSelfTest } from "./selftest";

type Mode = "idle" | "image" | "scene" | "loop";
type ShowScene = Extract<MessageToTV, { type: "tv.show_scene" }>;
type PlayLoop = Extract<MessageToTV, { type: "tv.play_loop" }>;

/** Mid grey until the config is read (same as tv.html): never black, the panel reflects the room in the blacks. */
const FALLBACK_BACKGROUND = "#808080";
/** Delay before re-announcing the size after a resize (ms). */
const RESIZE_DEBOUNCE_MS = 300;
const DIAGNOSTICS_REFRESH_MS = 1000;

// ---------------------------------------------------------------------------
// Page elements
// ---------------------------------------------------------------------------

const style = document.createElement("style");
style.textContent = `
  .tv-layer { position: fixed; left: 0; top: 0; display: none; image-rendering: pixelated; z-index: 1; }
  /* The loop layers sit BELOW the others: a loading loop stays hidden behind the current display until its first
     frame is presented (never a black or empty frame). object-fit: none = never scaled. */
  .tv-loop { z-index: 0; object-fit: none; object-position: 0 0; }
  #tv-idle { position: fixed; inset: 0; display: flex; align-items: flex-end; justify-content: center;
    font: 14px/1.4 system-ui, sans-serif; color: #5a5a5a; padding-bottom: 12vh; user-select: none; }
  #tv-warning { position: fixed; left: 50%; top: 8px; transform: translateX(-50%); display: none;
    background: #f3d36b; color: #3a2e00; font: 13px/1.3 system-ui, sans-serif; padding: 4px 10px; border-radius: 4px;
    z-index: 10; }
  #tv-diagnostics { position: fixed; right: 12px; bottom: 12px; display: none; z-index: 11;
    background: rgba(235, 235, 235, 0.95); color: #222; font: 12px/1.45 ui-monospace, Consolas, monospace;
    padding: 10px 12px; border-radius: 6px; min-width: 340px; cursor: default; }
  #tv-diagnostics pre { margin: 0 0 8px; font: inherit; white-space: pre; }
  #tv-diagnostics .row { display: flex; align-items: center; gap: 8px; }
`;
document.head.appendChild(style);

const idle = document.createElement("div");
idle.id = "tv-idle";

const imageCanvas = document.createElement("canvas");
imageCanvas.className = "tv-layer";
const imageCtx = imageCanvas.getContext("2d", { alpha: false, colorSpace: "srgb" })!;

const sceneCanvas = document.createElement("canvas");
sceneCanvas.className = "tv-layer";

const loopVideo = document.createElement("video");
loopVideo.className = "tv-layer tv-loop";
const loopCanvas = document.createElement("canvas");
loopCanvas.className = "tv-layer tv-loop";

const warning = document.createElement("div");
warning.id = "tv-warning";

// Diagnostics: separate nodes for the text (refreshed) and the language switch (kept).
const diagnostics = document.createElement("div");
diagnostics.id = "tv-diagnostics";
const diagnosticsText = document.createElement("pre");
const languageRow = document.createElement("div");
languageRow.className = "row";
const languageLabel = document.createElement("span");
languageRow.append(languageLabel);
diagnostics.append(diagnosticsText, languageRow);
createLanguageSwitch(languageRow);

document.body.append(idle, loopVideo, loopCanvas, imageCanvas, sceneCanvas, warning, diagnostics);

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

let mode: Mode = "idle";
let config: TVPageConfig | null = null;
let lastId: number | null = null;
let lastError: string | null = null;
let lastMessage = "-";
let sceneWarnings: string[] = [];
let token = 0; // invalidates displays in progress when a new message arrives
let liveRenderer: THREE.WebGLRenderer | null = null;
let liveScene: THREE.Scene | null = null;
let shownSize: [number, number] | null = null;
let reportedWarning: string | null = null; // last scale warning sent to the server while something is shown
let loopLoading = false; // a loop is loading behind the current display
let pendingLoop: string | null = null; // "url|frames|fps" of the loop loading
let wantedLoopId: number | null = null; // id of the last tv.play_loop (acknowledged when its first frame shows)
let lastLoopReportMs: number | null = null;
const clock = new ClockEstimator();
const vsync = new VsyncEstimator(); // display refresh interval (rAF ticker below): rAF time -> presentation time

const link = new TVLink("/ws/tv", (m) => void handle(m), sendReady, () => {
  checkScale();
  updateDiagnostics();
});
const renderService = new RenderService();
const loopPlayer = new LoopPlayer(
  loopVideo,
  loopCanvas,
  {
    onFirstFrame: (backend) => void onLoopFirstFrame(backend),
    onFrame: (index, mediaTime, pageTimeMs) => {
      const info = loopPlayer.info;
      if (!info || mode !== "loop" || !reportDue(lastLoopReportMs, pageTimeMs)) return;
      lastLoopReportMs = pageTimeMs;
      link.send({ type: "tv.loop_frame", id: info.id, index, media_time: mediaTime, page_time_ms: pageTimeMs });
    },
    onError: (message) => reportError(message),
    onBackendChange: () => {
      sizeLoopLayer();
      show("loop");
    },
  },
  forcedBackend(location.search),
);

function dpr(): number {
  return window.devicePixelRatio || 1;
}

function physicalSize(): [number, number] {
  return [Math.round(window.innerWidth * dpr()), Math.round(window.innerHeight * dpr())];
}

function sendReady(): void {
  const [w, h] = physicalSize();
  link.send({ type: "tv.ready", width: w, height: h, dpr: dpr(), fullscreen: document.fullscreenElement !== null });
}

function reportError(message: string): void {
  lastError = message;
  console.error(message);
  link.send({ type: "error", message });
  updateDiagnostics();
}

/** Waits two animation frames; resolves with the PRESENTATION time (performance.now() ms) of what was drawn before
 * the call: the first rAF starts the frame that carries it, which is presented one vsync later
 * (`presentationTimeMs`, the reference of requestVideoFrameCallback's expectedDisplayTime used by the loop reports).
 * Sent as `page_time_ms` of `tv.shown` (display latency measurement). */
function twoFrames(): Promise<number> {
  return new Promise((resolve) =>
    requestAnimationFrame((t1) =>
      requestAnimationFrame((t2) => {
        vsync.add(t2 - t1);
        resolve(presentationTimeMs(t1, vsync.intervalMs()));
      }),
    ),
  );
}

/** Keeps the vsync estimate current (one cheap callback per displayed frame). */
function tickVsync(t: number): void {
  vsync.tick(t);
  requestAnimationFrame(tickVsync);
}

function backgroundCss(): string {
  return config?.neutral_background ? cssColor(config.neutral_background) : FALLBACK_BACKGROUND;
}

// ---------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------

function applyBackground(): void {
  const bg = backgroundCss();
  document.documentElement.style.background = bg;
  document.body.style.background = bg;
}

function show(m: Mode): void {
  mode = m;
  updateLayers();
  if (m === "idle") shownSize = null;
  checkScale();
  updateDiagnostics();
}

function updateLayers(): void {
  const backend = loopPlayer.backend;
  idle.style.display = mode === "idle" ? "flex" : "none";
  imageCanvas.style.display = mode === "image" ? "block" : "none";
  sceneCanvas.style.display = mode === "scene" ? "block" : "none";
  // the video plays (and presents its first frame) under the current layer while it loads
  loopVideo.style.display = (mode === "loop" && backend === "video") || loopLoading ? "block" : "none";
  loopCanvas.style.display = mode === "loop" && backend === "webcodecs" ? "block" : "none";
}

/** CSS size = physical pixels / devicePixelRatio: one canvas pixel = one panel pixel. */
function sizeCanvas(c: HTMLCanvasElement, w: number, h: number): void {
  if (c.width !== w) c.width = w;
  if (c.height !== h) c.height = h;
  c.style.width = `${w / dpr()}px`;
  c.style.height = `${h / dpr()}px`;
  shownSize = [w, h];
}

function checkScale(): void {
  const messages: string[] = [];
  const [pw, ph] = physicalSize();
  const expected = shownSize ?? config?.resolution_px ?? null;
  if (expected && (pw !== expected[0] || ph !== expected[1])) {
    messages.push(
      t("Window is {w}x{h} physical pixels instead of {ew}x{eh} (full screen: F)", {
        w: pw,
        h: ph,
        ew: expected[0],
        eh: expected[1],
      }),
    );
  }
  if (Math.abs(dpr() - 1) > 1e-6) {
    messages.push(t("Display scaling is {pct} % (Windows or browser zoom): set it to 100 %", { pct: Math.round(dpr() * 100) }));
  }
  if (link.state === "replaced") {
    messages.push(t("Another TV page took over: this one no longer shows the patterns (T to take over again)"));
  } else if (link.state === "refused") {
    messages.push(t("Another TV page is already connected: close it, or press T here to take over"));
  }
  const text = messages.join(" | ");
  warning.textContent = text;
  // The camera films the panel (its top edge is the seam): never a banner over a pattern, a backdrop or a loop. The
  // server checks the size itself on every tv.ready; the warning goes to it (pilot page) instead.
  warning.style.display = messages.length && mode === "idle" ? "block" : "none";
  if (messages.length && mode !== "idle" && text !== reportedWarning) reportError(`TV page: ${text}`);
  reportedWarning = messages.length && mode !== "idle" ? text : null;
}

async function showImage(id: number, url: string): Promise<void> {
  const myToken = ++token;
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`image ${id} not found (HTTP ${res.status}): ${url}`);
  const blob = await res.blob();
  // No colour management nor premultiplication: pattern values arrive untouched.
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  if (myToken !== token) {
    bitmap.close();
    return;
  }
  const [w, h] = config?.resolution_px ?? [bitmap.width, bitmap.height];
  sizeCanvas(imageCanvas, w, h);
  imageCtx.imageSmoothingEnabled = false;
  imageCtx.fillStyle = backgroundCss();
  imageCtx.fillRect(0, 0, w, h);
  imageCtx.drawImage(bitmap, 0, 0); // pixel-exact, no scaling
  if (bitmap.width !== w || bitmap.height !== h) {
    lastError = `image ${id}: ${bitmap.width}x${bitmap.height} instead of ${w}x${h}`;
  }
  bitmap.close();
  releaseLiveScene();
  show("image");
  stopLoop();
  const presented = await twoFrames();
  if (myToken !== token) return;
  lastId = id;
  link.send({ type: "tv.shown", id, page_time_ms: presented });
  updateDiagnostics();
}

function releaseLiveScene(): void {
  if (liveScene) {
    disposeScene(liveScene);
    liveScene = null;
  }
}

async function showScene(msg: ShowScene): Promise<void> {
  const myToken = ++token;
  const tv = await tvInfoOrConfig(msg.tv);
  const scene = await loadScene(sceneUrl(msg.scene_id));
  const { object3d, warnings } = await buildScene(scene, sceneFilesBase(msg.scene_id));
  if (myToken !== token) {
    disposeScene(object3d);
    return;
  }
  sceneWarnings = warnings;
  if (!liveRenderer) {
    liveRenderer = new THREE.WebGLRenderer({ canvas: sceneCanvas, antialias: true, alpha: false });
    configureOutput(liveRenderer);
  }
  const [w, h] = tv.resolution_px;
  liveRenderer.setPixelRatio(1);
  liveRenderer.setSize(w, h, false);
  sizeCanvas(sceneCanvas, w, h);
  const { near, far } = depthPlanes(sceneBox(object3d), msg.pose);
  const camera = createTVViewCamera(msg.pose, tv, near, far);
  // Live preview: no Python post-processing (depth blur, display correction).
  liveRenderer.render(object3d, camera);
  releaseLiveScene();
  liveScene = object3d;
  show("scene");
  stopLoop();
}

function goIdle(): void {
  token++;
  releaseLiveScene();
  stopLoop();
  show("idle");
}

// ---------------------------------------------------------------------------
// Looping backdrop (tv.play_loop)
// ---------------------------------------------------------------------------

function stopLoop(): void {
  if (!loopPlayer.info && !loopLoading) return;
  loopLoading = false;
  loopPlayer.stop();
  lastLoopReportMs = null;
  updateLayers();
}

/** CSS size of the visible loop element = its intrinsic size / dpr (one video pixel = one panel pixel). */
function sizeLoopLayer(): void {
  const e = loopPlayer.element();
  if (!e) return;
  const w = e === loopVideo ? loopVideo.videoWidth : loopCanvas.width;
  const h = e === loopVideo ? loopVideo.videoHeight : loopCanvas.height;
  if (!(w > 0 && h > 0)) return;
  e.style.width = `${w / dpr()}px`;
  e.style.height = `${h / dpr()}px`;
  shownSize = [w, h];
  const expected = config?.resolution_px;
  if (expected && (w !== expected[0] || h !== expected[1])) {
    lastError = `loop ${loopPlayer.info?.id}: ${w}x${h} instead of ${expected[0]}x${expected[1]}`;
  }
}

/** Copy the frame on screen to the image layer, which then covers the next loop while it loads. */
function freezeLoop(): void {
  const e = loopPlayer.element();
  if (!e || !shownSize) return;
  const [w, h] = shownSize;
  sizeCanvas(imageCanvas, w, h);
  imageCtx.fillStyle = backgroundCss();
  imageCtx.fillRect(0, 0, w, h);
  try {
    imageCtx.drawImage(e as CanvasImageSource, 0, 0);
  } catch {
    /* no frame to copy: the grey background stays */
  }
  show("image");
}

async function playLoop(m: PlayLoop): Promise<void> {
  const info = { id: m.id, url: m.url, frames: m.frames, fps: m.fps };
  if (mode === "loop" && loopPlayer.isPlaying(info)) {
    // the server re-sends the loop (with a new id) on every tv.ready: keep playing (no reload, no jump), adopt the
    // id, acknowledge it and report the current frame at once
    loopPlayer.adopt(m.id);
    lastId = m.id;
    lastLoopReportMs = null;
    link.send({ type: "tv.shown", id: m.id });
    return;
  }
  const key = `${m.url}|${m.frames}|${m.fps}`;
  if (loopLoading && pendingLoop === key) {
    wantedLoopId = m.id; // same video already loading (re-sent on tv.ready): acknowledged with this id when shown
    return;
  }
  wantedLoopId = m.id;
  const myToken = ++token;
  if (mode === "loop") freezeLoop();
  pendingLoop = key;
  loopLoading = true;
  lastLoopReportMs = null;
  updateLayers();
  try {
    await loopPlayer.play(info);
  } catch (e) {
    // keep what is on screen (frozen frame, pattern or grey idle screen), free the failed loop
    if (myToken === token) loopPlayer.stop();
    throw e;
  } finally {
    if (myToken === token) {
      loopLoading = false;
      updateLayers();
    }
  }
}

async function onLoopFirstFrame(_backend: LoopBackend): Promise<void> {
  if (wantedLoopId !== null) loopPlayer.adopt(wantedLoopId);
  const info = loopPlayer.info;
  if (!info) return;
  const myToken = token;
  loopLoading = false;
  sizeLoopLayer();
  releaseLiveScene();
  show("loop");
  await twoFrames();
  if (myToken !== token || loopPlayer.info !== info) return;
  lastId = info.id;
  link.send({ type: "tv.shown", id: info.id });
  updateDiagnostics();
}

function sendPing(): void {
  if (link.state === "connected") link.send({ type: "tv.ping", page_time_ms: performance.now() });
}

async function handle(m: MessageToTV): Promise<void> {
  if (m.type !== "tv.pong") lastMessage = m.type;
  try {
    switch (m.type) {
      case "tv.show_image":
        await showImage(m.id, m.url);
        break;
      case "tv.show_scene":
        await showScene(m);
        break;
      case "tv.idle":
        goIdle();
        break;
      case "tv.play_loop":
        await playLoop(m);
        break;
      case "tv.pong":
        clock.add(clockSample(Number(m.page_time_ms), Number(m.server_time), performance.now()));
        break;
      case "render.request":
        renderService.handle(
          m,
          (job_id) => link.send({ type: "render.done", job_id }),
          (message) => reportError(message),
        );
        break;
      default:
        break;
    }
  } catch (e) {
    reportError(`${m.type}: ${e instanceof Error ? e.message : String(e)}`);
  }
  updateDiagnostics();
}

// ---------------------------------------------------------------------------
// Texts, diagnostics, keyboard, resize
// ---------------------------------------------------------------------------

function linkStateText(s: LinkState): string {
  switch (s) {
    case "connected":
      return t("connected");
    case "connecting":
      return t("connecting...");
    case "replaced":
      return t("replaced by another TV page");
    case "refused":
      return t("refused: another TV page is connected");
    default:
      return t("disconnected");
  }
}

function modeText(m: Mode): string {
  if (m === "loop") return t("looping backdrop");
  return m === "idle" ? t("idle") : m === "image" ? t("pattern / image") : t("live scene");
}

function loopRows(): [string, string][] {
  const rows: [string, string][] = [];
  const s = loopPlayer.status();
  if (s.info) {
    rows.push([
      t("Loop"),
      t("id {id}: frame {index}/{frames} at {fps} fps ({backend})", {
        id: s.info.id,
        index: s.index ?? "-",
        frames: s.info.frames,
        fps: s.info.fps,
        backend: s.backend ?? (loopLoading ? t("loading") : "-"),
      }),
    ]);
    const st = s.monitor?.stats;
    if (st && s.info.frames > 1) {
      rows.push([
        t("Loop wraps"),
        t("{wraps} checked, {bad} bad, worst {ms} ms, {stalls} stalls, {rate} fps measured", {
          wraps: st.wraps,
          bad: st.badWraps,
          ms: st.worstWrapMs.toFixed(0),
          stalls: st.stalls,
          rate: st.measuredFps === null ? "-" : st.measuredFps.toFixed(2),
        }),
      ]);
    }
    if (s.backend === "webcodecs") rows.push([t("Late frames"), String(s.late)]);
    if (s.fallbackReason) rows.push([t("Loop fallback"), s.fallbackReason]);
  }
  const best = clock.best();
  rows.push([
    t("Clock offset"),
    best
      ? t("{offset} ms (round trip {rtt} ms, {n} samples)", {
          offset: best.offsetMs.toFixed(1),
          rtt: best.rttMs.toFixed(1),
          n: clock.count,
        })
      : t("no pong yet"),
  ]);
  return rows;
}

function updateTexts(): void {
  idle.textContent = t("TV ready — F for full screen, D for diagnostics");
  languageLabel.textContent = t("Language (L)");
  document.documentElement.lang = getLocale();
  checkScale();
  updateDiagnostics(true);
}

function updateDiagnostics(force = false): void {
  if (!force && diagnostics.style.display !== "block") return;
  const [pw, ph] = physicalSize();
  const rows: [string, string][] = [
    [t("Window"), t("{w}x{h} CSS -> {pw}x{ph} physical", { w: window.innerWidth, h: window.innerHeight, pw, ph })],
    [t("Screen"), t("{w}x{h} physical", { w: Math.round(screen.width * dpr()), h: Math.round(screen.height * dpr()) })],
    [t("Device pixel ratio"), String(dpr())],
    [t("Expected"), config?.resolution_px ? config.resolution_px.join("x") : t("config not loaded")],
    [t("Link /ws/tv"), linkStateText(link.state)],
    [t("Mode"), modeText(mode) + (shownSize ? `  (${shownSize.join("x")})` : "")],
    [t("Last id"), lastId === null ? "-" : String(lastId)],
    [t("Last message"), lastMessage],
    [t("Full screen"), document.fullscreenElement ? t("yes") : t("no")],
    ...loopRows(),
  ];
  if (sceneWarnings.length) rows.push([t("Scene warnings"), String(sceneWarnings.length)]);
  if (lastError) rows.push([t("Last error"), lastError]);
  const width = Math.max(...rows.map(([k]) => k.length)) + 2;
  diagnosticsText.textContent = rows.map(([k, v]) => k.padEnd(width) + v).join("\n");
}

function toggleFullscreen(): void {
  if (document.fullscreenElement) void document.exitFullscreen();
  else void document.documentElement.requestFullscreen().catch((err) => reportError(`full screen: ${String(err)}`));
}

window.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.altKey || e.metaKey) return;
  const key = e.key.toLowerCase();
  if (key === "f") toggleFullscreen();
  else if (key === "d") {
    diagnostics.style.display = diagnostics.style.display === "block" ? "none" : "block";
    updateDiagnostics();
  } else if (key === "l") setLocale(getLocale() === "fr" ? "en" : "fr");
  else if (key === "t" && !selfTest) link.takeOver(); // the self-test page never takes the TV link
});

let resizeTimer: number | null = null;
function onResize(): void {
  if (shownSize) {
    // The dpr may have changed: the CSS size follows.
    for (const c of [imageCanvas, sceneCanvas]) {
      c.style.width = `${c.width / dpr()}px`;
      c.style.height = `${c.height / dpr()}px`;
    }
    if (mode === "loop") sizeLoopLayer();
  }
  checkScale();
  updateDiagnostics();
  if (resizeTimer !== null) clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => {
    resizeTimer = null;
    sendReady();
  }, RESIZE_DEBOUNCE_MS);
}
window.addEventListener("resize", onResize);
document.addEventListener("fullscreenchange", onResize);
window.setInterval(() => updateDiagnostics(), DIAGNOSTICS_REFRESH_MS);
onLocaleChange(() => updateTexts());

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

const selfTest = parseSelfTestParams(location.search);
applyBackground();
show("idle");
updateTexts();
requestAnimationFrame(tickVsync);
if (selfTest) {
  // self-test page: no /ws/tv link (it would be refused, or take the real TV page over)
  idle.style.display = "none";
  void runSelfTest(selfTest, document.body);
} else {
  link.start();
  window.setInterval(sendPing, PING_PERIOD_MS);
}
getConfig()
  .then((c) => {
    config = c;
    if (c.locale && !localeChosenByUser()) setLocale(c.locale, false);
    applyBackground();
    checkScale();
    updateDiagnostics();
  })
  .catch((e) => {
    lastError = `config: ${e instanceof Error ? e.message : String(e)}`;
    updateDiagnostics();
  });
