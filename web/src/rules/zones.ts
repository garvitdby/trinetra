// Port of trinetra/zones.py. test/geometry.test.ts checks it against tests/vectors/geometry.json.
import type { Box } from "../vision/yolo";

export type Point = [number, number];

export interface Zone {
  name: string;
  points: Point[];
  restricted: boolean; // any person inside raises `intrusion`
  guard: string[]; // COCO classes guarded here
}

export interface ZoneSpec {
  name: string;
  points?: Point[];
  box?: Box;
  restricted?: boolean;
  guard?: string | string[];
}

export function parseZone(d: ZoneSpec): Zone {
  let points = d.points;
  if (d.box) {
    const [x1, y1, x2, y2] = d.box;
    points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
  }
  if (!points || points.length < 3) throw new Error(`Zone '${d.name}' needs at least 3 points`);
  if (polygonArea(points) <= 0) throw new Error(`Zone '${d.name}' has zero area`);
  const guard = d.guard ? (typeof d.guard === "string" ? [d.guard] : [...d.guard]) : [];
  return { name: String(d.name), points, restricted: Boolean(d.restricted), guard };
}

/** Scale a zone stored in 0..1 coordinates to pixels. */
export function toPixels(z: Zone, width: number, height: number): Zone {
  return { ...z, points: z.points.map(([x, y]) => [x * width, y * height] as Point) };
}

function onSegment(p: Point, a: Point, b: Point, eps = 1e-9): boolean {
  const [px, py] = p, [ax, ay] = a, [bx, by] = b;
  const cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
  if (Math.abs(cross) > eps * Math.max(1, Math.abs(bx - ax) + Math.abs(by - ay))) return false;
  return (
    Math.min(ax, bx) - eps <= px && px <= Math.max(ax, bx) + eps &&
    Math.min(ay, by) - eps <= py && py <= Math.max(ay, by) + eps
  );
}

/** Ray casting. Points on an edge or vertex count as inside. */
export function pointInPolygon(point: Point, poly: Point[]): boolean {
  const [x, y] = point;
  let inside = false;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    if (onSegment(point, a, b)) return true;
    const [ax, ay] = a, [bx, by] = b;
    if (ay > y !== by > y && x < ax + ((y - ay) * (bx - ax)) / (by - ay)) inside = !inside;
  }
  return inside;
}

export function polygonArea(poly: Point[]): number {
  if (poly.length < 3) return 0;
  let s1 = 0, s2 = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x, y] = poly[i], [nx, ny] = poly[(i + 1) % poly.length];
    s1 += x * ny;
    s2 += y * nx;
  }
  return Math.abs(s1 - s2) / 2;
}

/** Sutherland-Hodgman: clip any polygon against an axis-aligned box. */
export function clipToBox(poly: Point[], box: Box): Point[] {
  const [x1, y1, x2, y2] = box;
  const cutX = (a: Point, b: Point, x: number): Point => [x, a[1] + ((x - a[0]) / (b[0] - a[0])) * (b[1] - a[1])];
  const cutY = (a: Point, b: Point, y: number): Point => [a[0] + ((y - a[1]) / (b[1] - a[1])) * (b[0] - a[0]), y];
  const edges: [(p: Point) => boolean, (a: Point, b: Point) => Point][] = [
    [(p) => p[0] >= x1, (a, b) => cutX(a, b, x1)],
    [(p) => p[0] <= x2, (a, b) => cutX(a, b, x2)],
    [(p) => p[1] >= y1, (a, b) => cutY(a, b, y1)],
    [(p) => p[1] <= y2, (a, b) => cutY(a, b, y2)],
  ];
  let out = [...poly];
  for (const [inside, cut] of edges) {
    if (!out.length) break;
    const src = out;
    out = [];
    src.forEach((cur, i) => {
      const prev = src[(i - 1 + src.length) % src.length];
      if (inside(cur)) {
        if (!inside(prev)) out.push(cut(prev, cur));
        out.push(cur);
      } else if (inside(prev)) out.push(cut(prev, cur));
    });
  }
  return out;
}

/** Fraction of the box's area that lies inside the polygon (0..1). */
export function boxOverlapRatio(box: Box, poly: Point[]): number {
  const area = Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
  if (area === 0) return 0;
  return Math.min(1, polygonArea(clipToBox(poly, box)) / area);
}

/** Fraction of box a's area covered by box b. */
export function boxIntersectionRatio(a: Box, b: Box): number {
  const iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  const area = (a[2] - a[0]) * (a[3] - a[1]);
  return iw > 0 && ih > 0 && area > 0 ? (iw * ih) / area : 0;
}

export function center(b: Box): Point {
  return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
}
