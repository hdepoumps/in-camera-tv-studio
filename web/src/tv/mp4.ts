// Minimal MP4 (ISO BMFF) demuxer for the TV loop (ARCHITECTURE.md §12): extracts the first video track's encoded
// samples so that WebCodecs can decode the loop on the fly (fallback of the TV page when <video loop> is not gapless).
// Supports progressive files (moov sample tables, +faststart or not) and fragmented files (moof / trun), H.264
// (avc1 / avc3), HEVC (hvc1 / hev1), AV1 (av01) and VP9 (vp09). Pure functions, no DOM: unit-tested in node.

export interface Mp4Sample {
  /** byte offset and size of the sample in the file */
  offset: number;
  size: number;
  /** decode and composition times, in track timescale units */
  dts: number;
  cts: number;
  duration: number;
  key: boolean;
}

export interface Mp4VideoTrack {
  /** WebCodecs codec string, e.g. "avc1.64001f" */
  codec: string;
  /** codec configuration record (avcC / hvcC / av1C payload) for VideoDecoderConfig.description, null for VP9 */
  description: Uint8Array | null;
  width: number;
  height: number;
  timescale: number;
  /** samples in DECODE order */
  samples: Mp4Sample[];
}

interface Box {
  type: string;
  start: number; // offset of the box header
  dataStart: number; // offset of the payload
  end: number;
}

class Reader {
  readonly view: DataView;
  constructor(readonly bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }
  u8(o: number): number {
    return this.view.getUint8(o);
  }
  u16(o: number): number {
    return this.view.getUint16(o);
  }
  u32(o: number): number {
    return this.view.getUint32(o);
  }
  i32(o: number): number {
    return this.view.getInt32(o);
  }
  u64(o: number): number {
    const hi = this.view.getUint32(o);
    const lo = this.view.getUint32(o + 4);
    return hi * 2 ** 32 + lo;
  }
  type(o: number): string {
    return String.fromCharCode(this.u8(o), this.u8(o + 1), this.u8(o + 2), this.u8(o + 3));
  }
}

/** Child boxes of the byte range [start, end). */
function boxes(r: Reader, start: number, end: number): Box[] {
  const out: Box[] = [];
  let o = start;
  while (o + 8 <= end) {
    let size = r.u32(o);
    const type = r.type(o + 4);
    let header = 8;
    if (size === 1) {
      size = r.u64(o + 8);
      header = 16;
    } else if (size === 0) {
      size = end - o;
    }
    if (size < header || o + size > end) throw new Error(`mp4: invalid box "${type}" at ${o}`);
    out.push({ type, start: o, dataStart: o + header, end: o + size });
    o += size;
  }
  return out;
}

function child(r: Reader, parent: Box, type: string): Box | undefined {
  return boxes(r, parent.dataStart, parent.end).find((b) => b.type === type);
}

function path(r: Reader, parent: Box, types: string[]): Box | undefined {
  let b: Box | undefined = parent;
  for (const t of types) {
    if (!b) return undefined;
    b = child(r, b, t);
  }
  return b;
}

const hex2 = (n: number) => n.toString(16).padStart(2, "0");

/** RFC 6381 codec string of an AVC decoder configuration record (avcC payload). */
export function avcCodecString(fourcc: string, avcC: Uint8Array): string {
  if (avcC.length < 4) throw new Error("mp4: avcC too short");
  return `${fourcc}.${hex2(avcC[1])}${hex2(avcC[2])}${hex2(avcC[3])}`;
}

/** Codec string of an HEVC decoder configuration record (hvcC payload), ISO/IEC 14496-15 annex E. */
export function hevcCodecString(fourcc: string, hvcC: Uint8Array): string {
  if (hvcC.length < 13) throw new Error("mp4: hvcC too short");
  const space = ["", "A", "B", "C"][hvcC[1] >> 6];
  const tier = (hvcC[1] >> 5) & 1 ? "H" : "L";
  const profile = hvcC[1] & 0x1f;
  let compat = ((hvcC[2] << 24) | (hvcC[3] << 16) | (hvcC[4] << 8) | hvcC[5]) >>> 0;
  let reversed = 0;
  for (let i = 0; i < 32; i++) {
    reversed = ((reversed << 1) | (compat & 1)) >>> 0;
    compat >>>= 1;
  }
  const constraints = Array.from(hvcC.subarray(6, 12));
  while (constraints.length && constraints[constraints.length - 1] === 0) constraints.pop();
  const level = hvcC[12];
  const parts = [`${fourcc}`, `${space}${profile}`, reversed.toString(16), `${tier}${level}`];
  for (const c of constraints) parts.push(c.toString(16));
  return parts.join(".");
}

/** Codec string of an AV1 configuration record (av1C payload). */
export function av1CodecString(av1C: Uint8Array): string {
  if (av1C.length < 3) throw new Error("mp4: av1C too short");
  const profile = av1C[1] >> 5;
  const level = av1C[1] & 0x1f;
  const tier = (av1C[2] >> 7) & 1 ? "H" : "M";
  const high = (av1C[2] >> 6) & 1;
  const twelve = (av1C[2] >> 5) & 1;
  const depth = high ? (twelve ? 12 : 10) : 8;
  return `av01.${profile}.${String(level).padStart(2, "0")}${tier}.${String(depth).padStart(2, "0")}`;
}

interface SampleEntry {
  codec: string;
  description: Uint8Array | null;
  width: number;
  height: number;
}

/** Visual sample entry: 8 (SampleEntry) + 70 (VisualSampleEntry) bytes before the child boxes. */
const VISUAL_SAMPLE_ENTRY_SIZE = 78;

function sampleEntry(r: Reader, stsd: Box): SampleEntry {
  const entries = boxes(r, stsd.dataStart + 8, stsd.end);
  const e = entries[0];
  if (!e) throw new Error("mp4: empty stsd");
  const width = r.u16(e.dataStart + 24);
  const height = r.u16(e.dataStart + 26);
  const kids = boxes(r, e.dataStart + VISUAL_SAMPLE_ENTRY_SIZE, e.end);
  const payload = (t: string) => {
    const b = kids.find((k) => k.type === t);
    return b ? r.bytes.slice(b.dataStart, b.end) : null;
  };
  switch (e.type) {
    case "avc1":
    case "avc3": {
      const c = payload("avcC");
      if (!c) throw new Error("mp4: avcC missing");
      return { codec: avcCodecString(e.type, c), description: c, width, height };
    }
    case "hvc1":
    case "hev1": {
      const c = payload("hvcC");
      if (!c) throw new Error("mp4: hvcC missing");
      return { codec: hevcCodecString(e.type, c), description: c, width, height };
    }
    case "av01": {
      const c = payload("av1C");
      if (!c) throw new Error("mp4: av1C missing");
      return { codec: av1CodecString(c), description: c, width, height };
    }
    case "vp09": {
      const c = payload("vpcC"); // full box: version + flags, then profile, level, bitDepth << 4 | ...
      if (!c || c.length < 7) throw new Error("mp4: vpcC missing");
      const dec2 = (n: number) => String(n).padStart(2, "0");
      return { codec: `vp09.${dec2(c[4])}.${dec2(c[5])}.${dec2(c[6] >> 4)}`, description: null, width, height };
    }
    default:
      throw new Error(`mp4: unsupported video codec "${e.type}"`);
  }
}

/** Samples of a progressive track from its sample tables. */
function tableSamples(r: Reader, stbl: Box): Mp4Sample[] {
  const get = (t: string) => child(r, stbl, t);
  const stsz = get("stsz");
  const stsc = get("stsc");
  const chunks = get("stco") ?? get("co64");
  const stts = get("stts");
  if (!stsz || !stsc || !chunks || !stts) return [];
  const fixedSize = r.u32(stsz.dataStart + 4);
  const count = r.u32(stsz.dataStart + 8);
  if (count === 0) return [];
  const sizes: number[] = [];
  for (let i = 0; i < count; i++) sizes.push(fixedSize || r.u32(stsz.dataStart + 12 + 4 * i));

  const nChunks = r.u32(chunks.dataStart + 4);
  const chunkOffsets: number[] = [];
  for (let i = 0; i < nChunks; i++) {
    chunkOffsets.push(chunks.type === "co64" ? r.u64(chunks.dataStart + 8 + 8 * i) : r.u32(chunks.dataStart + 8 + 4 * i));
  }
  const nStsc = r.u32(stsc.dataStart + 4);
  const stscEntries: { first: number; perChunk: number }[] = [];
  for (let i = 0; i < nStsc; i++) {
    const o = stsc.dataStart + 8 + 12 * i;
    stscEntries.push({ first: r.u32(o), perChunk: r.u32(o + 4) });
  }
  const offsets: number[] = [];
  for (let e = 0; e < stscEntries.length; e++) {
    const lastChunk = e + 1 < stscEntries.length ? stscEntries[e + 1].first - 1 : nChunks;
    for (let c = stscEntries[e].first; c <= lastChunk; c++) {
      let o = chunkOffsets[c - 1];
      for (let k = 0; k < stscEntries[e].perChunk && offsets.length < count; k++) {
        offsets.push(o);
        o += sizes[offsets.length - 1];
      }
    }
  }

  const durations: number[] = [];
  const nStts = r.u32(stts.dataStart + 4);
  for (let i = 0; i < nStts; i++) {
    const o = stts.dataStart + 8 + 8 * i;
    const n = r.u32(o);
    const d = r.u32(o + 4);
    for (let k = 0; k < n && durations.length < count; k++) durations.push(d);
  }
  const ctsOffsets = new Array<number>(count).fill(0);
  const ctts = get("ctts");
  if (ctts) {
    const signed = r.u8(ctts.dataStart) === 1;
    const n = r.u32(ctts.dataStart + 4);
    let s = 0;
    for (let i = 0; i < n; i++) {
      const o = ctts.dataStart + 8 + 8 * i;
      const k = r.u32(o);
      const off = signed ? r.i32(o + 4) : r.u32(o + 4);
      for (let j = 0; j < k && s < count; j++) ctsOffsets[s++] = off;
    }
  }
  const stss = get("stss");
  let sync: Set<number> | null = null;
  if (stss) {
    sync = new Set();
    const n = r.u32(stss.dataStart + 4);
    for (let i = 0; i < n; i++) sync.add(r.u32(stss.dataStart + 8 + 4 * i) - 1);
  }
  const out: Mp4Sample[] = [];
  let dts = 0;
  for (let i = 0; i < count; i++) {
    const duration = durations[i] ?? durations[durations.length - 1] ?? 0;
    out.push({ offset: offsets[i], size: sizes[i], dts, cts: dts + ctsOffsets[i], duration, key: sync ? sync.has(i) : true });
    dts += duration;
  }
  return out;
}

interface TrackDefaults {
  duration: number;
  size: number;
  flags: number;
}

/** sample_is_non_sync_sample bit of the ISO BMFF sample flags. */
const NON_SYNC_FLAG = 0x10000;

/** Samples of a fragmented file (moof / traf / trun) for one track. */
function fragmentSamples(r: Reader, top: Box[], trackId: number, defaults: TrackDefaults): Mp4Sample[] {
  const out: Mp4Sample[] = [];
  let nextDts = 0;
  for (const moof of top.filter((b) => b.type === "moof")) {
    for (const traf of boxes(r, moof.dataStart, moof.end).filter((b) => b.type === "traf")) {
      const tfhd = child(r, traf, "tfhd");
      if (!tfhd || r.u32(tfhd.dataStart + 4) !== trackId) continue;
      const flags = r.u32(tfhd.dataStart) & 0xffffff;
      let o = tfhd.dataStart + 8;
      let base = moof.start; // default-base-is-moof (and the usual case without a base offset)
      if (flags & 0x1) {
        base = r.u64(o);
        o += 8;
      }
      if (flags & 0x2) o += 4;
      let dDuration = defaults.duration;
      let dSize = defaults.size;
      let dFlags = defaults.flags;
      if (flags & 0x8) {
        dDuration = r.u32(o);
        o += 4;
      }
      if (flags & 0x10) {
        dSize = r.u32(o);
        o += 4;
      }
      if (flags & 0x20) dFlags = r.u32(o);
      const tfdt = child(r, traf, "tfdt");
      if (tfdt) nextDts = r.u8(tfdt.dataStart) === 1 ? r.u64(tfdt.dataStart + 4) : r.u32(tfdt.dataStart + 4);
      for (const trun of boxes(r, traf.dataStart, traf.end).filter((b) => b.type === "trun")) {
        const version = r.u8(trun.dataStart);
        const tf = r.u32(trun.dataStart) & 0xffffff;
        const n = r.u32(trun.dataStart + 4);
        let p = trun.dataStart + 8;
        let dataOffset = base;
        if (tf & 0x1) {
          dataOffset = base + r.i32(p);
          p += 4;
        }
        let firstFlags: number | null = null;
        if (tf & 0x4) {
          firstFlags = r.u32(p);
          p += 4;
        }
        for (let i = 0; i < n; i++) {
          let duration = dDuration;
          let size = dSize;
          let sflags = i === 0 && firstFlags !== null ? firstFlags : dFlags;
          let ctsOff = 0;
          if (tf & 0x100) {
            duration = r.u32(p);
            p += 4;
          }
          if (tf & 0x200) {
            size = r.u32(p);
            p += 4;
          }
          if (tf & 0x400) {
            sflags = r.u32(p);
            p += 4;
          }
          if (tf & 0x800) {
            ctsOff = version === 1 ? r.i32(p) : r.u32(p);
            p += 4;
          }
          out.push({ offset: dataOffset, size, dts: nextDts, cts: nextDts + ctsOff, duration, key: (sflags & NON_SYNC_FLAG) === 0 });
          dataOffset += size;
          nextDts += duration;
        }
      }
    }
  }
  return out;
}

/** First video track of an MP4 file: codec, configuration and samples in decode order. */
export function demuxMp4(data: ArrayBuffer | Uint8Array): Mp4VideoTrack {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  const r = new Reader(bytes);
  const top = boxes(r, 0, bytes.length);
  const moov = top.find((b) => b.type === "moov");
  if (!moov) throw new Error("mp4: no moov box");
  for (const trak of boxes(r, moov.dataStart, moov.end).filter((b) => b.type === "trak")) {
    const hdlr = path(r, trak, ["mdia", "hdlr"]);
    if (!hdlr || r.type(hdlr.dataStart + 8) !== "vide") continue;
    const mdhd = path(r, trak, ["mdia", "mdhd"])!;
    const timescale = r.u8(mdhd.dataStart) === 1 ? r.u32(mdhd.dataStart + 20) : r.u32(mdhd.dataStart + 12);
    const tkhd = child(r, trak, "tkhd")!;
    const trackId = r.u8(tkhd.dataStart) === 1 ? r.u32(tkhd.dataStart + 20) : r.u32(tkhd.dataStart + 12);
    const stbl = path(r, trak, ["mdia", "minf", "stbl"]);
    if (!stbl) throw new Error("mp4: no stbl");
    const stsd = child(r, stbl, "stsd");
    if (!stsd) throw new Error("mp4: no stsd");
    const entry = sampleEntry(r, stsd);
    let samples = tableSamples(r, stbl);
    if (samples.length === 0) {
      const defaults: TrackDefaults = { duration: 0, size: 0, flags: 0 };
      const mvex = child(r, moov, "mvex");
      const trex = mvex
        ? boxes(r, mvex.dataStart, mvex.end).find((b) => b.type === "trex" && r.u32(b.dataStart + 4) === trackId)
        : undefined;
      if (trex) {
        defaults.duration = r.u32(trex.dataStart + 12);
        defaults.size = r.u32(trex.dataStart + 16);
        defaults.flags = r.u32(trex.dataStart + 20);
      }
      samples = fragmentSamples(r, top, trackId, defaults);
    }
    if (samples.length === 0) throw new Error("mp4: the video track has no sample");
    for (const s of samples) {
      if (s.offset + s.size > bytes.length) throw new Error("mp4: sample outside the file");
    }
    return { ...entry, timescale, samples };
  }
  throw new Error("mp4: no video track");
}

/** Display rank of each sample (decode order in, 0-based presentation index out): frame k of the loop. */
export function presentationIndices(samples: Mp4Sample[]): number[] {
  const order = samples.map((s, i) => [s.cts, i] as const).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const out = new Array<number>(samples.length);
  order.forEach(([, i], rank) => (out[i] = rank));
  return out;
}
