import { describe, expect, it } from "vitest";
import { afterClose, CLOSE_ALREADY_CONNECTED, CLOSE_REPLACED } from "./link";

describe("TV link close codes", () => {
  it("does not reconnect a page replaced by another TV page", () => {
    expect(afterClose(CLOSE_REPLACED, 500)).toEqual({ state: "replaced", retryMs: null });
  });
  it("retries slowly when another TV page is already connected", () => {
    const r = afterClose(CLOSE_ALREADY_CONNECTED, 500);
    expect(r.state).toBe("refused");
    expect(r.retryMs).toBeGreaterThanOrEqual(5000);
  });
  it("reconnects with the back-off delay otherwise", () => {
    expect(afterClose(1006, 1000)).toEqual({ state: "disconnected", retryMs: 1000 });
  });
});
