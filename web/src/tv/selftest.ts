// Browser-side colour-path check of the TV loop (ARCHITECTURE.md §12, "Video colour path"):
//   tv.html?selftest=video&url=<loop.mp4>&png=<source.png>[&path=video|webcodecs|both][&frame=0][&fps=25][&step=1]
// decodes one frame of the video the way the TV page shows it (a <video> drawn to a canvas, and/or WebCodecs),
// compares it with the source PNG (decoded without colour management, like tv.show_image) and shows the mean, p95
// and max CIEDE2000 and the mean per-channel bias in 8-bit codes (a limited/full range or matrix error shows there).
// The result is also exposed as window.vsSelfTest and in document.title for automation. This page does not open
// /ws/tv (it would be refused, or take over the real TV page).
import { compareImages, type DeltaEStats } from "../shared/deltae";
import { t } from "../shared/i18n";
import { demuxMp4, presentationIndices } from "./mp4";
import { decoderConfig } from "./loop-player";

export type SelfTestPath = "video" | "webcodecs";

export interface SelfTestParams {
  url: string;
  png: string;
  paths: SelfTestPath[];
  frame: number;
  fps: number | null;
  step: number;
}

export interface SelfTestResult {
  path: SelfTestPath;
  width: number;
  height: number;
  stats: DeltaEStats | null;
  error: string | null;
}

/** Heat map: ΔE2000 at which the colour saturates, and its largest width (CSS pixels). */
const HEATMAP_FULL_SCALE_DE = 2;
const HEATMAP_MAX_WIDTH = 960;

/** Self-test parameters from the page URL; null when the page is not in self-test mode. */
export function parseSelfTestParams(search: string): SelfTestParams | { error: string } | null {
  const q = new URLSearchParams(search);
  if (q.get("selftest") !== "video") return null;
  const url = q.get("url");
  const png = q.get("png");
  if (!url || !png) return { error: "selftest=video needs url=<video> and png=<source image>" };
  const p = q.get("path") ?? "both";
  const paths: SelfTestPath[] = p === "video" ? ["video"] : p === "webcodecs" ? ["webcodecs"] : ["video", "webcodecs"];
  const frame = Math.max(0, Math.floor(Number(q.get("frame") ?? "0")) || 0);
  const fpsRaw = Number(q.get("fps"));
  const fps = Number.isFinite(fpsRaw) && fpsRaw > 0 ? fpsRaw : null;
  if (frame > 0 && fps === null && paths.includes("video")) return { error: "frame > 0 needs fps=<frames per second>" };
  const step = Math.max(1, Math.floor(Number(q.get("step") ?? "1")) || 1);
  return { url, png, paths, frame, fps, step };
}

function canvas2d(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d", { alpha: false, colorSpace: "srgb", willReadFrequently: true });
  if (!g) throw new Error("no 2D canvas");
  return [c, g];
}

async function fetchBlob(url: string): Promise<Blob> {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.blob();
}

async function pngPixels(url: string): Promise<ImageData> {
  const bitmap = await createImageBitmap(await fetchBlob(url), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const [, g] = canvas2d(bitmap.width, bitmap.height);
  g.drawImage(bitmap, 0, 0);
  bitmap.close();
  return g.getImageData(0, 0, g.canvas.width, g.canvas.height);
}

function once(target: EventTarget, ok: string, ko = "error"): Promise<void> {
  return new Promise((resolve, reject) => {
    const done = () => {
      target.removeEventListener(ok, done);
      target.removeEventListener(ko, fail);
      resolve();
    };
    const fail = () => {
      target.removeEventListener(ok, done);
      target.removeEventListener(ko, fail);
      reject(new Error(`${ko} while waiting for ${ok}`));
    };
    target.addEventListener(ok, done);
    target.addEventListener(ko, fail);
  });
}

/** Frame of the video drawn by the browser's <video> pipeline (what the native loop shows). */
async function videoPixels(blob: Blob, frame: number, fps: number | null): Promise<ImageData> {
  const v = document.createElement("video");
  v.muted = true;
  v.playsInline = true;
  v.preload = "auto";
  const src = URL.createObjectURL(blob);
  try {
    const loaded = once(v, "loadeddata");
    v.src = src;
    await loaded;
    if (frame > 0 && fps) {
      const seeked = once(v, "seeked");
      v.currentTime = (frame + 0.5) / fps; // middle of the frame: no rounding to the neighbour
      await seeked;
    }
    const [, g] = canvas2d(v.videoWidth, v.videoHeight);
    g.drawImage(v, 0, 0);
    return g.getImageData(0, 0, v.videoWidth, v.videoHeight);
  } finally {
    v.removeAttribute("src");
    v.load();
    URL.revokeObjectURL(src);
  }
}

/** Frame of the video decoded by WebCodecs and drawn on a canvas (what the decoded loop shows). */
async function webCodecsPixels(blob: Blob, frame: number): Promise<ImageData> {
  if (typeof VideoDecoder === "undefined") throw new Error("WebCodecs unavailable");
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const track = demuxMp4(bytes);
  const pres = presentationIndices(track.samples);
  if (frame >= track.samples.length) throw new Error(`frame ${frame} outside the video (${track.samples.length} frames)`);
  let start = 0;
  let end = 0;
  for (let d = 0; d < track.samples.length; d++) {
    if (track.samples[d].key && pres[d] <= frame) start = d;
    if (pres[d] <= frame) end = d;
  }
  const config = decoderConfig(track);
  const support = await VideoDecoder.isConfigSupported(config);
  if (!support.supported) throw new Error(`WebCodecs cannot decode ${config.codec}`);
  let wanted: VideoFrame | null = null;
  let failure: Error | null = null;
  const decoder = new VideoDecoder({
    output: (f) => {
      if (f.timestamp === frame && !wanted) wanted = f;
      else f.close();
    },
    error: (e) => (failure = new Error(e.message)),
  });
  decoder.configure(config);
  for (let d = start; d <= end; d++) {
    const s = track.samples[d];
    decoder.decode(
      new EncodedVideoChunk({
        type: s.key ? "key" : "delta",
        timestamp: pres[d],
        data: bytes.subarray(s.offset, s.offset + s.size),
      }),
    );
  }
  await decoder.flush();
  decoder.close();
  if (failure) throw failure;
  const f = wanted as VideoFrame | null;
  if (!f) throw new Error(`frame ${frame} not produced by the decoder`);
  try {
    const [, g] = canvas2d(f.displayWidth, f.displayHeight);
    g.drawImage(f, 0, 0);
    return g.getImageData(0, 0, f.displayWidth, f.displayHeight);
  } finally {
    f.close();
  }
}

function heatColor(de: number): [number, number, number] {
  const s = Math.max(0, Math.min(1, de / HEATMAP_FULL_SCALE_DE));
  return [Math.round(128 + 127 * s), Math.round(128 * (1 - s)), Math.round(128 * (1 - s))];
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, parent: HTMLElement, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  parent.appendChild(e);
  return e;
}

declare global {
  interface Window {
    vsSelfTest?: { status: "running" | "done" | "failed"; params?: SelfTestParams; results: SelfTestResult[]; error?: string };
  }
}

/** Run the self-test and show it in `root` (the TV page's normal layers stay hidden). */
export async function runSelfTest(parsed: SelfTestParams | { error: string }, root: HTMLElement): Promise<void> {
  const box = el("div", root);
  box.id = "tv-selftest";
  box.style.cssText =
    "position:fixed;inset:0;overflow:auto;background:#d8d8d8;color:#222;font:14px/1.5 system-ui,sans-serif;padding:16px 20px;z-index:20;cursor:default";
  el("h1", box, t("Video colour-path self-test")).style.cssText = "font-size:20px;margin:0 0 8px";
  const status = el("p", box, t("Running..."));
  window.vsSelfTest = { status: "running", results: [] };
  document.title = "selftest running";
  if ("error" in parsed) {
    status.textContent = t("Self-test parameters: {message}", { message: parsed.error });
    window.vsSelfTest = { status: "failed", results: [], error: parsed.error };
    document.title = "selftest failed";
    return;
  }
  const p = parsed;
  el("p", box, t("Video: {url} · source: {png} · frame {frame} · one pixel out of {step}", { url: p.url, png: p.png, frame: p.frame, step: p.step }));
  const results: SelfTestResult[] = [];
  try {
    const [source, blob] = await Promise.all([pngPixels(p.png), fetchBlob(p.url)]);
    for (const path of p.paths) {
      const result: SelfTestResult = { path, width: 0, height: 0, stats: null, error: null };
      results.push(result);
      const section = el("section", box);
      section.style.cssText = "margin:12px 0;padding:10px 12px;background:#ececec;border-radius:6px";
      el("h2", section, path === "video" ? t("<video> drawn to a canvas") : t("WebCodecs VideoDecoder")).style.cssText =
        "font-size:16px;margin:0 0 6px";
      const line = el("pre", section);
      line.style.cssText = "margin:0;font:13px/1.5 ui-monospace,Consolas,monospace;white-space:pre-wrap";
      try {
        const img = path === "video" ? await videoPixels(blob, p.frame, p.fps) : await webCodecsPixels(blob, p.frame);
        result.width = img.width;
        result.height = img.height;
        if (img.width !== source.width || img.height !== source.height) {
          throw new Error(`size ${img.width}x${img.height} instead of ${source.width}x${source.height}`);
        }
        const k = Math.max(1, Math.ceil(img.width / HEATMAP_MAX_WIDTH));
        const hw = Math.ceil(img.width / k);
        const hh = Math.ceil(img.height / k);
        const heat = new Float32Array(hw * hh);
        const stats = compareImages(source.data, img.data, img.width, img.height, {
          step: p.step,
          onPixel: (x, y, de) => {
            const i = Math.floor(y / k) * hw + Math.floor(x / k);
            if (de > heat[i]) heat[i] = de;
          },
        });
        result.stats = stats;
        line.textContent = [
          t("Size: {w}x{h}, {n} pixels compared", { w: img.width, h: img.height, n: stats.count }),
          t("ΔE2000 mean {mean} · p95 {p95} · max {max}", {
            mean: stats.mean.toFixed(3),
            p95: stats.p95.toFixed(2),
            max: stats.max.toFixed(2),
          }),
          t("Mean bias (decoded − source, 8-bit codes): R {r} G {g} B {b}", {
            r: stats.bias[0].toFixed(2),
            g: stats.bias[1].toFixed(2),
            b: stats.bias[2].toFixed(2),
          }),
        ].join("\n");
        const [hc, hg] = canvas2d(hw, hh);
        const id = hg.createImageData(hw, hh);
        for (let i = 0; i < hw * hh; i++) {
          const [r, g, b] = heatColor(heat[i]);
          id.data.set([r, g, b, 255], i * 4);
        }
        hg.putImageData(id, 0, 0);
        hc.style.cssText = `display:block;margin-top:8px;width:${Math.min(hw, HEATMAP_MAX_WIDTH)}px;max-width:100%;image-rendering:pixelated`;
        hc.title = t("Largest ΔE2000 per cell (grey 0, red {de} and above)", { de: HEATMAP_FULL_SCALE_DE });
        section.appendChild(hc);
      } catch (e) {
        result.error = e instanceof Error ? e.message : String(e);
        line.textContent = t("Failed: {message}", { message: result.error });
      }
    }
    const failed = results.some((r) => r.error !== null);
    status.textContent = failed ? t("Done, with errors.") : t("Done.");
    window.vsSelfTest = { status: failed ? "failed" : "done", params: p, results };
    document.title = `selftest ${failed ? "failed" : "done"}`;
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    status.textContent = t("Failed: {message}", { message });
    window.vsSelfTest = { status: "failed", params: p, results, error: message };
    document.title = "selftest failed";
  }
}
