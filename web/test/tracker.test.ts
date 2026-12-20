import { expect, it } from "vitest";
import { Tracker } from "../src/vision/tracker";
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
