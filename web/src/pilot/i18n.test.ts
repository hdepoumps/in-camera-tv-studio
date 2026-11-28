// Every English UI string of the pilot has a French translation with the same placeholders.
import { describe, expect, it } from "vitest";
import fr from "../../../locales/fr/pilot.json";
import { collectUiStrings, placeholders } from "../calculator/uiStrings";

const sources = import.meta.glob(["./*.ts", "./*.tsx", "!./*.test.ts"], { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;

// Proper nouns (app names) shown untranslated.
const PROPER_NOUNS = ["Cartes sur Table", "Fanfa"];

describe("French catalog of the pilot", () => {
  const catalog = fr as Record<string, string>;
  const keys = collectUiStrings(Object.values(sources), PROPER_NOUNS);

  it("finds the UI strings", () => {
    expect(keys.length).toBeGreaterThan(40);
  });

  it.each(keys)("translates %s", (key) => {
    expect(catalog[key], key).toBeTypeOf("string");
    expect(placeholders(catalog[key])).toEqual(placeholders(key));
  });
});
