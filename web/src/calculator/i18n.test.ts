// Every English UI string of the calculator has a French translation with the same placeholders.
import { describe, expect, it } from "vitest";
import fr from "../../../locales/fr/calculator.json";
import { collectUiStrings, placeholders } from "./uiStrings";

const sources = import.meta.glob(["./*.ts", "./*.tsx", "!./*.test.ts", "!./uiStrings.ts"], { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;

describe("French catalog of the calculator", () => {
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
