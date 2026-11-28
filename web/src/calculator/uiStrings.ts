// Test helper: collects the English UI strings (translation keys) written in source files.
// Recognised forms: t("…"), text: "…", label: "…", yes="…" / no="…", and the values of *_LABELS objects.

const PATTERNS = [/\bt\(\s*"((?:[^"\\]|\\.)+)"/g, /\b(?:text|label):\s*"((?:[^"\\]|\\.)+)"/g, /\b(?:yes|no)="([^"]+)"/g];

export function collectUiStrings(sources: string[], exclude: string[] = []): string[] {
  const found = new Set<string>();
  for (const src of sources) {
    for (const re of PATTERNS) for (const m of src.matchAll(re)) found.add(JSON.parse(`"${m[1]}"`));
    for (const block of src.matchAll(/_LABELS[^=]*=\s*\{([^}]*)\}/g)) {
      for (const m of block[1].matchAll(/:\s*"((?:[^"\\]|\\.)+)"/g)) found.add(JSON.parse(`"${m[1]}"`));
    }
  }
  return [...found].filter((k) => !exclude.includes(k)).sort();
}

/** Sorted {placeholder} names of a string. */
export function placeholders(s: string | undefined): string[] {
  return [...(s ?? "").matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
}
