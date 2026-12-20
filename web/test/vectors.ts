import { readFileSync } from "node:fs";
import { join } from "node:path";

const DIR = join(import.meta.dirname, "..", "..", "tests", "vectors");

/** Shared vectors from scripts/gen_vectors.py. Plain JSON, so tests index it freely. */
export const load = (name: string): any => JSON.parse(readFileSync(join(DIR, name), "utf8"));
