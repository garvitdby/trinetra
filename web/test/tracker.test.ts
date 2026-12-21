import { expect, it } from "vitest";
import { hungarian, Tracker } from "../src/vision/tracker";
import type { Box } from "../src/vision/yolo";

const det = (label: string, box: Box, score = 0.9) => ({ label, score, box });

it("keeps ids for moving boxes and separates labels", () => {
  const t = new Tracker();
  const a = t.update([det("person", [0, 0, 100, 200]), det("laptop", [300, 300, 400, 380])], 0);
  const b = t.update([det("laptop", [302, 300, 402, 380]), det("person", [10, 0, 110, 200])], 0.1);
  expect(b.map((d) => d.trackId)).toEqual([a[1].trackId, a[0].trackId]);
  const far = t.update([det("person", [500, 0, 600, 200])], 0.2);
  expect(far[0].trackId).not.toBe(a[0].trackId);
});

it("forgets tracks unseen for longer than maxAge", () => {
  const t = new Tracker(0.3, 1);
  const first = t.update([det("person", [0, 0, 100, 200])], 0)[0].trackId;
  expect(t.update([det("person", [0, 0, 100, 200])], 0.9)[0].trackId).toBe(first);
  expect(t.update([det("person", [0, 0, 100, 200])], 2.5)[0].trackId).not.toBe(first);
});

it("keeps ids when two people cross", () => {
  const t = new Tracker();
  let ids: number[] = [];
  for (let i = 0; i <= 9; i++) {
    const a = det("person", [i * 50, 0, i * 50 + 100, 200], 0.8); // walks right
    const b = det("person", [420 - i * 50, 10, 520 - i * 50, 210], 0.9); // walks left
    const out = t.update([a, b], i * 0.1).map((d) => d.trackId!);
    if (i === 0) ids = out;
    else expect(out, `frame ${i}`).toEqual(ids);
  }
});

it("matches the best overall pairing, not greedily", () => {
  const t = new Tracker(0.1);
  const [p, q] = t.update([det("person", [0, 0, 100, 100]), det("person", [60, 0, 160, 100])], 0).map((d) => d.trackId);
  // the high-score box overlaps p a bit more, but giving it to q leaves p its only match
  const out = t.update([det("person", [20, 0, 120, 100], 0.9), det("person", [-30, 0, 70, 100], 0.5)], 0.1);
  expect(out.map((d) => d.trackId)).toEqual([q, p]);
});

it("hungarian finds the min-cost assignment", () => {
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const best = (c: number[][], row = 0, used = new Set<number>()): number =>
    row === c.length ? 0 : Math.min(...c[0].map((_, j) => (used.has(j) ? Infinity : c[row][j] + best(c, row + 1, new Set([...used, j])))));
  for (let k = 0; k < 200; k++) {
    const n = 1 + Math.floor(rand() * 4), m = n + Math.floor(rand() * 3);
    const c = Array.from({ length: n }, () => Array.from({ length: m }, () => Math.round(rand() * 20) / 10 - 1));
    const a = hungarian(c);
    expect(new Set(a).size).toBe(n);
    expect(a.reduce((s, j, i) => s + c[i][j], 0)).toBeCloseTo(best(c));
  }
});

it("gives a new id to a person who walks in, keeping the old one", () => {
  const t = new Tracker();
  const first = t.update([det("person", [100, 0, 200, 200])], 0)[0].trackId;
  const out = t.update([det("person", [500, 0, 600, 200], 0.95), det("person", [105, 0, 205, 200], 0.6)], 0.1);
  expect(out[1].trackId).toBe(first);
  expect(out[0].trackId).not.toBe(first);
});
