// TV page: self-test parameters, loop backend selection, decoder config, French catalog.
import { describe, expect, it } from "vitest";
import fr from "../../../locales/fr/tv.json";
import { collectUiStrings, placeholders } from "../calculator/uiStrings";
import { decoderConfig, forcedBackend } from "./loop-player";
import { demuxMp4 } from "./mp4";
import { PLAIN_MP4_BASE64 } from "./mp4.fixtures";
import { parseSelfTestParams } from "./selftest";

const sources = import.meta.glob(["./*.ts", "!./*.test.ts", "!./*.fixtures.ts"], {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

describe("self-test parameters", () => {
  it("is off without selftest=video", () => {
    expect(parseSelfTestParams("")).toBeNull();
    expect(parseSelfTestParams("?selftest=other")).toBeNull();
  });

  it("reads the video, the source image and the options", () => {
    const p = parseSelfTestParams("?selftest=video&url=/a/loop.mp4&png=/a/f0.png");
    expect(p).toEqual({ url: "/a/loop.mp4", png: "/a/f0.png", paths: ["video", "webcodecs"], frame: 0, fps: null, step: 1 });
    const q = parseSelfTestParams("?selftest=video&url=u&png=p&path=webcodecs&frame=12&step=4");
    expect(q).toMatchObject({ paths: ["webcodecs"], frame: 12, step: 4 });
  });

  it("reports missing parameters", () => {
    expect(parseSelfTestParams("?selftest=video&url=u")).toHaveProperty("error");
    expect(parseSelfTestParams("?selftest=video&url=u&png=p&frame=3")).toHaveProperty("error"); // seek needs fps
    expect(parseSelfTestParams("?selftest=video&url=u&png=p&frame=3&fps=25&path=video")).toMatchObject({ frame: 3, fps: 25 });
  });
});

describe("loop player helpers", () => {
  it("forces a backend from the URL", () => {
    expect(forcedBackend("?loop=webcodecs")).toBe("webcodecs");
    expect(forcedBackend("?loop=video")).toBe("video");
    expect(forcedBackend("?loop=x")).toBeNull();
  });

  it("builds the VideoDecoder config from the demuxed track", () => {
    const bin = atob(PLAIN_MP4_BASE64);
    const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
    const c = decoderConfig(demuxMp4(bytes));
    expect(c).toMatchObject({ codec: "avc1.64000a", codedWidth: 64, codedHeight: 36 });
    expect(c.description).toBeInstanceOf(Uint8Array);
  });
});

describe("French catalog of the TV page", () => {
  const catalog = fr as Record<string, string>;
  const keys = collectUiStrings(Object.values(sources));

  it("finds the UI strings", () => {
    expect(keys.length).toBeGreaterThan(40);
  });

  it.each(keys)("translates %s", (key) => {
    expect(catalog[key], key).toBeTypeOf("string");
    expect(placeholders(catalog[key])).toEqual(placeholders(key));
  });
});
