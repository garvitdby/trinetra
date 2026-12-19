// Greedy IoU tracker for the browser. The CLI uses ByteTrack (supervision), which isn't available
// here; this is simpler, so ids can switch when two people cross. The rules only need ids to
// stay stable while one person stays in view.
import type { Detection } from "../rules/guarded";
import type { Box } from "./yolo";

interface Track {
  id: number;
  label: string;
  box: Box;
  lastSeen: number;
}

export function iou(a: Box, b: Box): number {
  const iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

export class Tracker {
  private tracks: Track[] = [];
  private nextId = 1;

  constructor(private minIou = 0.3, private maxAgeS = 1.5) {}

  update(dets: Omit<Detection, "trackId">[], ts: number): Detection[] {
    this.tracks = this.tracks.filter((t) => ts - t.lastSeen <= this.maxAgeS);
    const free = new Set(this.tracks);
    const order = dets.map((_, i) => i).sort((a, b) => dets[b].score - dets[a].score);
    const out: Detection[] = new Array(dets.length);
    for (const i of order) {
      const d = dets[i];
      let best: Track | null = null, bestIou = this.minIou;
      for (const t of free) {
        const v = t.label === d.label ? iou(t.box, d.box) : 0;
        if (v >= bestIou) (best = t), (bestIou = v);
      }
      if (best) {
        free.delete(best);
        best.box = d.box;
        best.lastSeen = ts;
      } else {
        best = { id: this.nextId++, label: d.label, box: d.box, lastSeen: ts };
        this.tracks.push(best);
      }
      out[i] = { ...d, trackId: best.id };
    }
    return out;
  }
}
