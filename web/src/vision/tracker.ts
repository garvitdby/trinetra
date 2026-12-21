// IoU tracker for the browser. The CLI uses ByteTrack (supervision), which isn't available here.
// Each track predicts its next box from its recent velocity, and detections are matched to the
// predictions all at once (Hungarian, max total IoU), so ids survive two people crossing.
import type { Detection } from "../rules/guarded";
import type { Box } from "./yolo";

interface Track {
  id: number;
  label: string;
  box: Box;
  lastSeen: number;
  vx: number; // box centre velocity, px/s
  vy: number;
}

export function iou(a: Box, b: Box): number {
  const iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

const shift = (b: Box, dx: number, dy: number): Box => [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy];
const cx = (b: Box) => (b[0] + b[2]) / 2;
const cy = (b: Box) => (b[1] + b[3]) / 2;

/** Min-cost assignment for an n x m matrix (n <= m). Returns the column for each row. */
export function hungarian(cost: number[][]): number[] {
  const n = cost.length, m = cost[0].length, INF = Infinity;
  const u = new Array(n + 1).fill(0), v = new Array(m + 1).fill(0);
  const p = new Array(m + 1).fill(0), way = new Array(m + 1).fill(0);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array(m + 1).fill(INF), used = new Array(m + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = INF, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]) (minv[j] = cur), (way[j] = j0);
        if (minv[j] < delta) (delta = minv[j]), (j1 = j);
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) (u[p[j]] += delta), (v[j] -= delta);
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  const rowToCol = new Array(n).fill(-1);
  for (let j = 1; j <= m; j++) if (p[j]) rowToCol[p[j] - 1] = j - 1;
  return rowToCol;
}

export class Tracker {
  private tracks: Track[] = [];
  private nextId = 1;

  constructor(private minIou = 0.3, private maxAgeS = 1.5) {}

  update(dets: Omit<Detection, "trackId">[], ts: number): Detection[] {
    this.tracks = this.tracks.filter((t) => ts - t.lastSeen <= this.maxAgeS);
    const T = this.tracks;
    const pred = T.map((t) => shift(t.box, t.vx * (ts - t.lastSeen), t.vy * (ts - t.lastSeen)));
    const score = (i: number, j: number) => (T[j].label === dets[i].label ? iou(pred[j], dets[i].box) : 0);

    const match = new Array<number>(dets.length).fill(-1); // detection -> track index
    if (dets.length && T.length) {
      const big = dets.length <= T.length;
      const rows = big ? dets.length : T.length, cols = big ? T.length : dets.length;
      const cost = Array.from({ length: rows }, (_, r) =>
        Array.from({ length: cols }, (_, c) => {
          const v = big ? score(r, c) : score(c, r);
          return v >= this.minIou ? -v : 1; // pairs under minIou are never kept
        }),
      );
      hungarian(cost).forEach((c, r) => {
        if (c < 0 || cost[r][c] > 0) return;
        if (big) match[r] = c;
        else match[c] = r;
      });
    }

    return dets.map((d, i) => {
      let t = match[i] >= 0 ? T[match[i]] : undefined;
      if (t) {
        const dt = ts - t.lastSeen;
        if (dt > 0) {
          t.vx = 0.5 * t.vx + 0.5 * ((cx(d.box) - cx(t.box)) / dt);
          t.vy = 0.5 * t.vy + 0.5 * ((cy(d.box) - cy(t.box)) / dt);
        }
        t.box = d.box;
        t.lastSeen = ts;
      } else {
        t = { id: this.nextId++, label: d.label, box: d.box, lastSeen: ts, vx: 0, vy: 0 };
        this.tracks.push(t);
      }
      return { ...d, trackId: t.id };
    });
  }
}
