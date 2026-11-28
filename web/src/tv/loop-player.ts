// Looping backdrop player of the TV page (tv.play_loop, ARCHITECTURE.md §12): pixel-exact, gapless, with the frame
// index reported for the compositor's sync.
//
// Two backends, chosen at run time:
// - "video" (default): a muted <video loop> sized to the panel in physical pixels (object-fit: none, so it is
//   never scaled). Every presented frame is observed with requestVideoFrameCallback and each wrap (frame N−1 ->
//   frame 0) is judged by WrapMonitor (loop-sync.ts).
// - "webcodecs" (fallback): when the native loop shows BAD_WRAPS_BEFORE_FALLBACK bad wraps (a held / repeated frame
//   or a skipped one at the wrap), the same file is demuxed (mp4.ts) and decoded ON THE FLY with VideoDecoder,
//   feeding the samples again from the first keyframe after the last one, so the decoder never restarts; frames are
//   drawn on a canvas on the page clock. Only a few decoded frames are alive at a time (DECODE_AHEAD): decoding the
//   whole loop into ImageBitmaps is out of budget (250 frames × 33 MB at 4K). Manual seeking of a <video> was not
//   kept: a seek per frame repeats frames and is slower than real time at 4K.
// ?loop=video or ?loop=webcodecs on tv.html forces a backend (tests).
// The file is fetched once and played from a blob URL, so the wrap never waits on a network range request.
import { demuxMp4, presentationIndices, type Mp4VideoTrack } from "./mp4";
import {
  LOOP_REPORT_PERIOD_MS,
  loopIndex,
  presentationTimeMs,
  scheduledFrame,
  VsyncEstimator,
  WrapMonitor,
} from "./loop-sync";

export interface LoopInfo {
  id: number;
  url: string;
  frames: number;
  fps: number;
}

export type LoopBackend = "video" | "webcodecs";

export interface LoopCallbacks {
  /** First frame presented (switch the visible layer, acknowledge with tv.shown). */
  onFirstFrame(backend: LoopBackend): void;
  /** Every presented frame: loop index, media time (s), page time of its display (performance.now() ms). */
  onFrame(index: number, mediaTime: number, pageTimeMs: number): void;
  onError(message: string): void;
  /** The backend changed while playing (native loop -> decoded loop). */
  onBackendChange(backend: LoopBackend, reason: string): void;
}

/** Decoded frames alive at a time (queue + decoder) in the WebCodecs backend. */
const DECODE_AHEAD = 6;
/** Encoded chunks queued in the decoder at most. */
const DECODER_QUEUE = 3;

export function forcedBackend(search: string): LoopBackend | null {
  const v = new URLSearchParams(search).get("loop");
  return v === "video" || v === "webcodecs" ? v : null;
}

export function webCodecsAvailable(): boolean {
  return typeof VideoDecoder !== "undefined" && typeof EncodedVideoChunk !== "undefined";
}

export function decoderConfig(track: Mp4VideoTrack): VideoDecoderConfig {
  const c: VideoDecoderConfig = {
    codec: track.codec,
    codedWidth: track.width,
    codedHeight: track.height,
    optimizeForLatency: true,
  };
  if (track.description) c.description = track.description;
  return c;
}

// ---------------------------------------------------------------------------
// WebCodecs backend
// ---------------------------------------------------------------------------

class DecodedLoop {
  private decoder: VideoDecoder | null = null;
  private queue: VideoFrame[] = [];
  private feedPos: number; // global decode position (loop * N + decode index)
  private readonly pres: number[];
  private readonly n: number;
  private raf = 0;
  private tStart: number | null = null;
  private base = 0;
  private shownNo = -1;
  private stopped = false;
  private readonly vsync = new VsyncEstimator();
  late = 0;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly track: Mp4VideoTrack,
    private readonly bytes: Uint8Array,
    private readonly info: LoopInfo,
    private readonly startIndex: number,
    private readonly cb: { first: () => void; frame: LoopCallbacks["onFrame"]; error: (m: string) => void },
  ) {
    this.pres = presentationIndices(track.samples);
    this.n = track.samples.length;
    // start from the last keyframe at or before the wanted frame (outputs before it are dropped)
    let k = 0;
    for (let d = 0; d < this.n; d++) if (track.samples[d].key && this.pres[d] <= startIndex) k = d;
    this.feedPos = k;
    if (!track.samples[0].key) throw new Error("the loop does not start with a keyframe");
  }

  private frameNo(f: VideoFrame): number {
    return Math.round((f.timestamp * this.info.fps) / 1e6);
  }

  async start(): Promise<void> {
    const config = decoderConfig(this.track);
    const support = await VideoDecoder.isConfigSupported(config);
    if (!support.supported) throw new Error(`WebCodecs cannot decode ${config.codec}`);
    this.decoder = new VideoDecoder({
      output: (f) => {
        if (this.stopped || this.frameNo(f) < this.startIndex) {
          f.close();
          return;
        }
        this.queue.push(f);
        this.queue.sort((a, b) => a.timestamp - b.timestamp);
      },
      error: (e) => this.cb.error(`decoder: ${e.message}`),
    });
    this.decoder.configure(config);
    this.feed();
    const tick = (now: number) => {
      if (this.stopped) return;
      this.vsync.tick(now);
      this.draw(now);
      this.feed();
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  private feed(): void {
    const d = this.decoder;
    if (!d || d.state !== "configured") return;
    const us = 1e6 / this.info.fps;
    // gate on the decoded frames waiting and the chunks not yet taken by the decoder only: a decoder that holds
    // several frames before its first output must still be fed
    while (d.decodeQueueSize < DECODER_QUEUE && this.queue.length + d.decodeQueueSize < DECODE_AHEAD) {
      const loop = Math.floor(this.feedPos / this.n);
      const i = this.feedPos % this.n;
      const s = this.track.samples[i];
      d.decode(
        new EncodedVideoChunk({
          type: s.key ? "key" : "delta",
          timestamp: Math.round((loop * this.n + this.pres[i]) * us),
          duration: Math.round(us),
          data: this.bytes.subarray(s.offset, s.offset + s.size),
        }),
      );
      this.feedPos++;
    }
  }

  private draw(now: number): void {
    if (this.tStart === null) {
      if (!this.queue.length) return;
      this.tStart = now;
      this.base = this.frameNo(this.queue[0]);
    }
    const target = this.base + scheduledFrame(now, this.tStart, this.info.fps);
    let show: VideoFrame | null = null;
    while (this.queue.length && this.frameNo(this.queue[0]) <= target) {
      show?.close();
      show = this.queue.shift()!;
    }
    if (!show) {
      if (target > this.shownNo + 1 && this.shownNo >= 0) this.late++;
      return;
    }
    const g = this.canvas.getContext("2d", { alpha: false, colorSpace: "srgb" });
    g?.drawImage(show, 0, 0); // natural size: pixel-exact, no scaling
    const no = this.frameNo(show);
    show.close();
    const first = this.shownNo < 0;
    this.shownNo = no;
    if (first) this.cb.first();
    const idx = ((no % this.info.frames) + this.info.frames) % this.info.frames;
    // drawn in the rAF callback of `now`: presented one vsync later (same reference as expectedDisplayTime)
    this.cb.frame(idx, idx / this.info.fps, presentationTimeMs(now, this.vsync.intervalMs()));
  }

  stop(): void {
    this.stopped = true;
    cancelAnimationFrame(this.raf);
    for (const f of this.queue) f.close();
    this.queue = [];
    try {
      if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
    } catch {
      /* already closed */
    }
    this.decoder = null;
  }
}

// ---------------------------------------------------------------------------
// Player
// ---------------------------------------------------------------------------

export interface LoopStatus {
  info: LoopInfo | null;
  backend: LoopBackend | null;
  index: number | null;
  monitor: WrapMonitor | null;
  late: number;
  fallbackReason: string | null;
}

export class LoopPlayer {
  info: LoopInfo | null = null;
  backend: LoopBackend | null = null;
  monitor: WrapMonitor | null = null;
  fallbackReason: string | null = null;
  private index: number | null = null;
  private objectUrl: string | null = null;
  private blob: Blob | null = null;
  private decoded: DecodedLoop | null = null;
  private token = 0;
  private staticTimer: number | null = null;
  private switching = false;
  private fallbackFailed = false; // latched: the decoded loop is not retried at every wrap

  constructor(
    readonly video: HTMLVideoElement,
    readonly canvas: HTMLCanvasElement,
    private readonly cb: LoopCallbacks,
    private readonly forced: LoopBackend | null = null,
  ) {
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    video.disablePictureInPicture = true;
    video.controls = false;
  }

  /** Same video already playing, whatever its id (the server re-sends the loop with a new id on every tv.ready). */
  isPlaying(m: LoopInfo): boolean {
    const i = this.info;
    return i !== null && i.url === m.url && i.frames === m.frames && i.fps === m.fps && this.backend !== null;
  }

  /** Keep playing without restarting; the reports now carry the new id. */
  adopt(id: number): void {
    if (this.info) this.info = { ...this.info, id };
  }

  /** Element currently showing the loop. */
  element(): HTMLElement | null {
    return this.backend === "video" ? this.video : this.backend === "webcodecs" ? this.canvas : null;
  }

  status(): LoopStatus {
    return {
      info: this.info,
      backend: this.backend,
      index: this.index,
      monitor: this.monitor,
      late: this.decoded?.late ?? 0,
      fallbackReason: this.fallbackReason,
    };
  }

  /** Load and play a loop; resolves once its first frame is presented (false: superseded by another call). */
  async play(info: LoopInfo): Promise<boolean> {
    const myToken = ++this.token;
    if (!(info.frames >= 1) || !(info.fps > 0)) throw new Error(`invalid loop ${info.frames} frames at ${info.fps} fps`);
    const res = await fetch(info.url, { cache: "no-store" });
    if (!res.ok) throw new Error(`loop ${info.id} not found (HTTP ${res.status}): ${info.url}`);
    const blob = await res.blob();
    if (myToken !== this.token) return false;
    this.release();
    this.info = info;
    this.blob = blob;
    this.fallbackReason = null;
    this.fallbackFailed = false;
    this.monitor = new WrapMonitor(info.fps, info.frames);
    const wanted: LoopBackend = this.forced === "webcodecs" && webCodecsAvailable() ? "webcodecs" : "video";
    if (wanted === "webcodecs") {
      await this.startDecoded(myToken, 0);
    } else {
      try {
        await this.startVideo(myToken);
      } catch (e) {
        // the <video> path cannot play this file: try the decoded loop before giving up
        if (myToken !== this.token || this.forced === "video" || !webCodecsAvailable()) throw e;
        const reason = e instanceof Error ? e.message : String(e);
        this.video.removeAttribute("src");
        this.video.load();
        this.fallbackReason = reason;
        await this.startDecoded(myToken, 0, reason);
      }
    }
    return myToken === this.token;
  }

  /** Stop and free everything (video source, decoder, blob URL). */
  stop(): void {
    this.token++;
    this.release();
    this.info = null;
  }

  private release(): void {
    if (this.staticTimer !== null) {
      clearInterval(this.staticTimer);
      this.staticTimer = null;
    }
    this.decoded?.stop();
    this.decoded = null;
    this.video.pause();
    this.video.removeAttribute("src");
    this.video.load();
    if (this.objectUrl) URL.revokeObjectURL(this.objectUrl);
    this.objectUrl = null;
    this.blob = null;
    this.backend = null;
    this.index = null;
  }

  private startVideo(myToken: number): Promise<void> {
    const info = this.info!;
    const v = this.video;
    this.objectUrl = URL.createObjectURL(this.blob!);
    v.loop = info.frames > 1;
    return new Promise<void>((resolve, reject) => {
      v.onerror = () => {
        if (myToken !== this.token) return;
        const err = v.error;
        reject(new Error(`video error ${err?.code ?? "?"}: ${err?.message ?? "cannot decode the loop"}`));
      };
      v.src = this.objectUrl!;
      let first = true;
      const onFrame = (_now: number, md: VideoFrameCallbackMetadata) => {
        if (myToken !== this.token || this.backend === "webcodecs") return resolve();
        const index = loopIndex(md.mediaTime, info.fps, info.frames);
        this.index = index;
        if (first) {
          first = false;
          this.backend = "video";
          this.cb.onFirstFrame("video");
          resolve();
          if (info.frames === 1) {
            // static backdrop: keep the first frame, no wrap to watch
            v.pause();
            this.startStaticReports();
            return;
          }
        }
        this.cb.onFrame(index, md.mediaTime, md.expectedDisplayTime);
        const report = this.monitor!.push({
          mediaTime: md.mediaTime,
          presentedFrames: md.presentedFrames,
          displayTimeMs: md.expectedDisplayTime,
        });
        if (report && this.monitor!.shouldFallBack() && this.forced !== "video" && !this.switching) {
          void this.fallBack(`${this.monitor!.stats.badWraps} bad wraps (last: ${report.verdict}, ${report.intervalMs.toFixed(0)} ms)`, index);
        }
        v.requestVideoFrameCallback(onFrame);
      };
      v.requestVideoFrameCallback(onFrame);
      v.play().catch((e) => {
        if (myToken === this.token) reject(new Error(`video playback refused: ${e instanceof Error ? e.message : String(e)}`));
      });
    });
  }

  private startStaticReports(): void {
    const send = () => this.cb.onFrame(0, 0, performance.now());
    send();
    this.staticTimer = window.setInterval(send, LOOP_REPORT_PERIOD_MS);
  }

  private async fallBack(reason: string, currentIndex: number): Promise<void> {
    if (this.fallbackFailed) return;
    if (!webCodecsAvailable()) {
      this.fallbackFailed = true;
      this.fallbackReason = `${reason}; WebCodecs unavailable`;
      return;
    }
    this.switching = true;
    const myToken = this.token;
    try {
      // continue from the next frames so the switch does not jump back to the loop start
      await this.startDecoded(myToken, (currentIndex + DECODE_AHEAD) % this.info!.frames, reason);
    } catch (e) {
      this.fallbackFailed = true;
      this.fallbackReason = `${reason}; decoded loop failed: ${e instanceof Error ? e.message : String(e)}`;
      this.cb.onError(`loop fallback: ${this.fallbackReason}`);
    } finally {
      this.switching = false;
    }
  }

  private async startDecoded(myToken: number, startIndex: number, reason?: string): Promise<void> {
    const info = this.info!;
    const bytes = new Uint8Array(await this.blob!.arrayBuffer());
    if (myToken !== this.token) return;
    const track = demuxMp4(bytes);
    if (track.samples.length !== info.frames) {
      // the index is taken modulo info.frames: a different frame count breaks the sync
      this.cb.onError(`loop ${info.id}: the video has ${track.samples.length} frames, tv.play_loop says ${info.frames}`);
    }
    await new Promise<void>((resolve, reject) => {
      const loop = new DecodedLoop(this.canvas, track, bytes, info, startIndex, {
        first: () => {
          if (myToken !== this.token) return;
          const wasVideo = this.backend === "video";
          this.backend = "webcodecs";
          this.decoded = loop;
          if (wasVideo) {
            // the canvas has its first frame: the video can go
            this.video.pause();
            this.video.removeAttribute("src");
            this.video.load();
            this.fallbackReason = reason ?? null;
            this.cb.onBackendChange("webcodecs", reason ?? "");
          } else {
            if (reason) this.fallbackReason = reason;
            this.cb.onFirstFrame("webcodecs");
          }
          if (info.frames === 1) {
            // static backdrop: the canvas keeps the frame, the decoder can go
            loop.stop();
            this.startStaticReports();
          }
          resolve();
        },
        frame: (index, mediaTime, pageTimeMs) => {
          if (myToken !== this.token) return;
          this.index = index;
          this.cb.onFrame(index, mediaTime, pageTimeMs);
        },
        error: (m) => {
          loop.stop();
          if (myToken === this.token) this.cb.onError(`decoded loop: ${m}`);
          reject(new Error(m));
        },
      });
      this.canvas.width = track.width;
      this.canvas.height = track.height;
      loop.start().catch((e) => {
        loop.stop();
        reject(e instanceof Error ? e : new Error(String(e)));
      });
    });
  }
}
