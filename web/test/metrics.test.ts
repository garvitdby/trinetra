import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { MEASURED_ON, TABLES } from "../src/about/metrics";

const md = readFileSync(new URL("../../docs/metrics.md", import.meta.url), "utf8").replace(/\r\n/g, "\n");
const lines = new Set(md.split("\n").map((l) => l.trim()));

describe("About tab metrics match docs/metrics.md", () => {
  it("has the same generation date", () => {
    expect(md).toContain(`on ${MEASURED_ON}.`);
  });
  for (const t of TABLES) {
    it(t.title, () => {
      expect(lines.has(`| ${t.head.join(" | ")} |`)).toBe(true);
      for (const r of t.rows) expect(lines.has(`| ${r.join(" | ")} |`), r.join(" | ")).toBe(true);
    });
  }
});
