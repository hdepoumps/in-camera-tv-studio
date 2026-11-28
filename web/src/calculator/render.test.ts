// Smoke test: both pages render (server-side, effects not run) in English and in French.
import { createElement } from "react";
import { renderToString } from "react-dom/server";
import { afterAll, describe, expect, it } from "vitest";
import { setLocale } from "../shared/i18n";
import { App as CalculatorApp } from "./App";
import { App as PilotApp } from "../pilot/App";

afterAll(() => setLocale("en", false));

describe("page rendering", () => {
  it("renders the calculator in English then French", () => {
    setLocale("en", false);
    const en = renderToString(createElement(CalculatorApp));
    expect(en).toContain("Setup Calculator");
    expect(en).toContain("Compare with server");
    expect(en).toContain("<svg");
    setLocale("fr", false);
    const fr = renderToString(createElement(CalculatorApp));
    expect(fr).toContain("Calculateur d&#x27;installation");
    expect(fr).toContain("Comparer avec le serveur");
  });

  it("renders the pilot in English then French", () => {
    setLocale("en", false);
    const en = renderToString(createElement(PilotApp));
    expect(en).toContain("Calibrate lens");
    expect(en).toContain("Camera battery");
    expect(en).toContain("Link lost");
    setLocale("fr", false);
    const fr = renderToString(createElement(PilotApp));
    expect(fr).toContain("Calibrer l&#x27;objectif");
    expect(fr).toContain("Batterie de la caméra");
  });
});
