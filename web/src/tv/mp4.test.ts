import { describe, expect, it } from "vitest";
import { av1CodecString, avcCodecString, demuxMp4, hevcCodecString, presentationIndices } from "./mp4";
import { FRAGMENTED_MP4_BASE64, PLAIN_MP4_BASE64 } from "./mp4.fixtures";

function decode(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

// Packets of the fixtures as listed by ffprobe (decode order): size, byte position, keyframe.
const SIZES = [1350, 40, 13, 13, 44, 752, 19, 13, 13, 20];
const KEYS = [true, false, false, false, false, true, false, false, false, false];
const PLAIN_POS = [974, 2324, 2364, 2377, 2390, 2434, 3186, 3205, 3218, 3231];
const FRAG_POS = [930, 2280, 2320, 2333, 2346, 2542, 3294, 3313, 3326, 3339];
// Display order: I0 P3 B1 B2 P4 | I5 P8 B6 B7 P9 (GOP 5, 2 B-frames).
const PRESENTATION = [0, 3, 1, 2, 4, 5, 8, 6, 7, 9];

describe("MP4 demuxer", () => {
  it.each([
    ["progressive", PLAIN_MP4_BASE64, PLAIN_POS],
    ["fragmented", FRAGMENTED_MP4_BASE64, FRAG_POS],
  ] as const)("reads the %s H.264 fixture", (_, b64, positions) => {
    const bytes = decode(b64);
    const track = demuxMp4(bytes);
    expect(track.codec).toBe("avc1.64000a");
    expect(track.width).toBe(64);
    expect(track.height).toBe(36);
    expect(track.description?.[0]).toBe(1); // avcC configurationVersion
    expect(track.samples.map((s) => s.size)).toEqual(SIZES);
    expect(track.samples.map((s) => s.offset)).toEqual(positions);
    expect(track.samples.map((s) => s.key)).toEqual(KEYS);
    expect(presentationIndices(track.samples)).toEqual(PRESENTATION);
    // constant frame rate: 1/25 s per sample
    for (const s of track.samples) expect(s.duration / track.timescale).toBeCloseTo(1 / 25, 9);
    // samples start with an H.264 length-prefixed NAL unit that fits in the sample
    for (const s of track.samples) {
      const len = (bytes[s.offset] << 24) | (bytes[s.offset + 1] << 16) | (bytes[s.offset + 2] << 8) | bytes[s.offset + 3];
      expect(len).toBeGreaterThan(0);
      expect(len + 4).toBeLessThanOrEqual(s.size);
    }
  });

  it("rejects files without a video track", () => {
    expect(() => demuxMp4(new Uint8Array([0, 0, 0, 8, 0x66, 0x72, 0x65, 0x65]))).toThrow(/moov/);
    expect(() => demuxMp4(new Uint8Array([0, 0, 0, 64, 0x66, 0x72, 0x65, 0x65]))).toThrow(/invalid box/);
  });
});

describe("codec strings", () => {
  it("formats AVC, HEVC and AV1 strings", () => {
    expect(avcCodecString("avc1", new Uint8Array([1, 0x64, 0x00, 0x33]))).toBe("avc1.640033");
    // HEVC Main, level 5.1, general_profile_compatibility 0x60000000, constraint 0x90
    const hvcC = new Uint8Array([1, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 153]);
    expect(hevcCodecString("hvc1", hvcC)).toBe("hvc1.1.6.L153.90");
    // AV1 main profile, level 8 (4.0), main tier, 8 bits
    expect(av1CodecString(new Uint8Array([0x81, 0x08, 0x0c]))).toBe("av01.0.08M.08");
  });
});
