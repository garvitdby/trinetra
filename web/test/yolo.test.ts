import { expect, it } from "vitest";
import { decode, letterboxParams, nms, roundHalfEven } from "../src/vision/yolo";
import { load } from "./vectors";

const y = load("yolo_decode.json");

it("letterbox params match Python", () => {
  for (const c of y.letterbox) {
    const lb = letterboxParams(c.width, c.height, c.size);
    expect(lb.scale).toBeCloseTo(c.scale, 12);
    expect([lb.padX, lb.padY]).toEqual(c.pad);
  }
  expect([0.5, 1.5, 2.5, -0.5, 2.4].map(roundHalfEven)).toEqual([0, 2, 2, -0, 2]);
});

it("decode matches Python", () => {
  const out = new Float32Array(y.output.flat());
  for (const c of y.cases) {
    const keep = c.keep_ids ? new Set<number>(c.keep_ids) : null;
    expect(decode(out, y.n_cls, c.conf, c.iou, c.scale, c.pad, c.shape, keep)).toEqual(c.expected);
  }
});

it("nms matches OpenCV", () => {
  for (const c of y.nms) expect(nms(c.boxes, c.scores, c.score_thr, c.iou_thr), JSON.stringify(c)).toEqual(c.keep);
});
