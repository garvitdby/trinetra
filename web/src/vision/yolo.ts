// Port of trinetra/yolo.py and trinetra/onnx_runtime.py (letterbox, nms). Python computes the
// half-sizes in float32, everything after the pad shift in float64, and OpenCV's NMSBoxes compares
// float32 scores and thresholds; Math.fround reproduces that. test/yolo.test.ts checks it against
// tests/vectors/yolo_decode.json.

export type Box = [number, number, number, number]; // x1, y1, x2, y2
export type RawDet = [classId: number, score: number, box: Box];

const f = Math.fround;

/** Python's round(): halves go to the even integer. */
export function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export interface Letterbox {
  scale: number;
  width: number; // resized image size inside the square
  height: number;
  padX: number;
  padY: number;
}

export function letterboxParams(w: number, h: number, size: number): Letterbox {
  const scale = Math.min(size / h, size / w);
  const nh = roundHalfEven(h * scale);
  const nw = roundHalfEven(w * scale);
  return { scale, width: nw, height: nh, padX: Math.floor((size - nw) / 2), padY: Math.floor((size - nh) / 2) };
}

/** OpenCV dnn::NMSBoxes on xyxy boxes: score > thr, stable sort by score, drop if IoU > iou. */
export function nms(boxes: Box[], scores: number[], scoreThr: number, iouThr: number): number[] {
  const thr = f(scoreThr), iouMax = f(iouThr);
  const order = scores
    .map((s, i) => [f(s), i] as const)
    .filter(([s]) => s > thr)
    .sort((a, b) => b[0] - a[0]) // Array.prototype.sort is stable
    .map(([, i]) => i);
  const keep: number[] = [];
  for (const i of order) {
    if (keep.every((k) => overlap(boxes[i], boxes[k]) <= iouMax)) keep.push(i);
  }
  return keep;
}

function overlap(a: Box, b: Box): number {
  // cv2 Rect2d from the xywh Python passes.
  const aw = a[2] - a[0], ah = a[3] - a[1];
  const bw = b[2] - b[0], bh = b[3] - b[1];
  const areaA = aw * ah, areaB = bw * bh;
  if (areaA + areaB <= Number.EPSILON) return 1; // two empty boxes count as identical
  const iw = Math.min(a[0] + aw, b[0] + bw) - Math.max(a[0], b[0]);
  const ih = Math.min(a[1] + ah, b[1] + bh) - Math.max(a[1], b[1]);
  const inter = iw > 0 && ih > 0 ? iw * ih : 0;
  return inter / (areaA + areaB - inter);
}

/**
 * Decode one image's YOLOv8/11 output, laid out (4 + nCls, N) row-major, into
 * [classId, score, xyxy box] in original-image pixels.
 */
export function decode(
  out: ArrayLike<number>,
  nCls: number,
  conf: number,
  iou: number,
  scale: number,
  pad: [number, number],
  shape: [height: number, width: number],
  keepIds?: ReadonlySet<number> | null,
): RawDet[] {
  const n = out.length / (4 + nCls);
  const [px, py] = pad;
  const [h, w] = shape;
  const offStep = Math.max(h, w) + 1;
  const boxes: Box[] = [], scores: number[] = [], ids: number[] = [];
  for (let i = 0; i < n; i++) {
    let best = 0, score = out[4 * n + i];
    for (let c = 1; c < nCls; c++) {
      const s = out[(4 + c) * n + i];
      if (s > score) (best = c), (score = s);
    }
    if (!(score >= f(conf)) || (keepIds && !keepIds.has(best))) continue;
    const cx = out[i], cy = out[n + i], bw = out[2 * n + i], bh = out[3 * n + i];
    const hw = f(bw / 2), hh = f(bh / 2);
    const x1 = (f(cx - hw) - px) / scale, y1 = (f(cy - hh) - py) / scale;
    const x2 = (f(cx + hw) - px) / scale, y2 = (f(cy + hh) - py) / scale;
    boxes.push([clip(x1, w), clip(y1, h), clip(x2, w), clip(y2, h)]);
    scores.push(score);
    ids.push(best);
  }
  const shifted = boxes.map((b, i) => b.map((v) => v + ids[i] * offStep) as Box);
  return nms(shifted, scores, conf, iou).map((i) => [
    ids[i],
    Number(scores[i].toFixed(4)),
    boxes[i].map((v) => Math.trunc(v)) as Box,
  ]);
}

function clip(v: number, hi: number): number {
  return Math.min(Math.max(v, 0), hi);
}
