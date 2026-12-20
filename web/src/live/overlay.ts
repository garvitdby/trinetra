import type { Detection } from "../rules/guarded";
import type { Point, Zone } from "../rules/zones";
import type { Det } from "../vision/protocol";

export const COLORS = {
  weapon: "#ff4d4f",
  fire: "#ff9f1a",
  smoke: "#b8c0cc",
  person: "#4dabf7",
  object: "#63e6be",
  zone: "#ffd43b",
  restricted: "#ff6b6b",
  experimental: "#adb5bd",
};

export interface Frame {
  weapon: Det[];
  fire: Det[];
  tracked: Detection[];
  zones: Zone[]; // pixels
  draft: Point[]; // pixels
  banner: string | null;
}

export function draw(ctx: CanvasRenderingContext2D, f: Frame) {
  const { width: w, height: h } = ctx.canvas;
  ctx.clearRect(0, 0, w, h);
  const lw = Math.max(2, Math.round(w / 320));
  ctx.lineWidth = lw;
  ctx.font = `600 ${Math.max(12, Math.round(w / 55))}px system-ui, sans-serif`;
  ctx.textBaseline = "top";

  for (const z of f.zones) {
    const c = z.restricted ? COLORS.restricted : COLORS.zone;
    poly(ctx, z.points, c, true);
    const [x, y] = z.points[0];
    tag(ctx, `${z.name}${z.guard.length ? ` · ${z.guard.join(", ")}` : ""}${z.restricted ? " · restricted" : ""}`, x, y, c);
  }
  if (f.draft.length) {
    poly(ctx, f.draft, COLORS.zone, false);
    for (const [x, y] of f.draft) {
      ctx.fillStyle = COLORS.zone;
      ctx.fillRect(x - lw * 2, y - lw * 2, lw * 4, lw * 4);
    }
  }
  for (const d of f.tracked) {
    const c = d.label === "person" ? COLORS.person : COLORS.object;
    box(ctx, d.box, c, `${d.label.replace("_", " ")} #${d.trackId}`);
  }
  for (const d of f.fire) box(ctx, d.box, d.label === "fire" ? COLORS.fire : COLORS.smoke, `${d.label} ${pct(d.score)}`);
  for (const d of f.weapon) {
    box(ctx, d.box, d.experimental ? COLORS.experimental : COLORS.weapon, `${d.label} ${pct(d.score)}${d.experimental ? " (exp.)" : ""}`);
  }
  if (f.banner) {
    const pad = lw * 4;
    const tw = ctx.measureText(f.banner).width;
    ctx.fillStyle = "rgba(200, 30, 30, 0.85)";
    ctx.fillRect(0, 0, tw + pad * 2, parseInt(ctx.font.split(" ")[1]) + pad * 2);
    ctx.fillStyle = "#fff";
    ctx.fillText(f.banner, pad, pad);
  }
}

const pct = (s: number) => `${Math.round(s * 100)}%`;

function poly(ctx: CanvasRenderingContext2D, pts: Point[], color: string, closed: boolean) {
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  if (closed) ctx.closePath();
  ctx.strokeStyle = color;
  ctx.setLineDash(closed ? [] : [8, 6]);
  ctx.stroke();
  ctx.setLineDash([]);
  if (closed) {
    ctx.fillStyle = `${color}22`;
    ctx.fill();
  }
}

function box(ctx: CanvasRenderingContext2D, b: number[], color: string, label: string) {
  const [x1, y1, x2, y2] = b;
  ctx.strokeStyle = color;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  tag(ctx, label, x1, y1, color);
}

function tag(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string) {
  const size = parseInt(ctx.font.split(" ")[1]);
  const w = ctx.measureText(text).width + 8;
  const top = y - size - 6 < 0 ? y : y - size - 6;
  ctx.fillStyle = color;
  ctx.fillRect(x, top, w, size + 6);
  ctx.fillStyle = "#0d1117";
  ctx.fillText(text, x + 4, top + 3);
}
