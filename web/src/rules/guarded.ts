// Port of trinetra/rules/guarded_object.py without zone-change mode (that stays in the CLI).
// test/guarded.test.ts replays tests/vectors/guarded_object.json, the same file pytest uses.
import type { Box } from "../vision/yolo";
import { boxIntersectionRatio, boxOverlapRatio, center, clipToBox, pointInPolygon, polygonArea, type Zone } from "./zones";

export interface Detection {
  label: string;
  score: number;
  box: Box;
  trackId: number | null;
  experimental?: boolean;
}

export type EventType = "interaction" | "removed" | "loitering" | "intrusion";

export interface RuleEvent {
  type: EventType;
  zone: string;
  trackIds: number[];
  ts: number;
}

export interface RuleConfig {
  interaction_s: number;
  missing_s: number;
  seen_s: number;
  loiter_s: number;
  cooldown_s: number;
  vote_n: number;
  vote_m: number;
  person_overlap: number;
  touch_overlap: number;
  track_grace_s: number;
  touch_memory_s: number;
  occlude_overlap: number;
}

export const DEFAULT_RULES: RuleConfig = {
  interaction_s: 1.0,
  missing_s: 3.0,
  seen_s: 2.0,
  loiter_s: 30.0,
  cooldown_s: 30.0,
  vote_n: 3,
  vote_m: 5,
  person_overlap: 0.3,
  touch_overlap: 0.1,
  track_grace_s: 2.0,
  touch_memory_s: 10.0,
  occlude_overlap: 0.5,
};

/** N-of-M frame vote to debounce a flickering condition. */
export class Vote {
  private hist: boolean[] = [];
  constructor(private n: number, private m: number) {}
  update(value: boolean): boolean {
    this.hist.push(value);
    if (this.hist.length > this.m) this.hist.shift();
    return this.hist.filter(Boolean).length >= this.n;
  }
}

interface ZoneState {
  zone: Zone;
  votes: { touch: Vote; in: Vote };
  since: Map<string, number>;
  lastFired: Map<EventType, number>;
  armed: boolean;
  counts: number[]; // guarded objects per frame, last vote_m frames
  expected: number; // how many guarded objects the zone holds
  lastBoxes: Box[]; // where they were when all were seen
  loiter: Map<number, [first: number, last: number]>;
  lastTouchers: number[];
  lastTouchTs: number;
}

const ids = (dets: Detection[]) =>
  dets.flatMap((d) => (d.trackId == null ? [] : [d.trackId])).sort((a, b) => a - b);

export class GuardedObjectRules {
  readonly cfg: RuleConfig;
  private states: ZoneState[];

  constructor(zones: Zone[], cfg: Partial<RuleConfig> = {}) {
    this.cfg = { ...DEFAULT_RULES, ...cfg };
    const vote = () => new Vote(this.cfg.vote_n, this.cfg.vote_m);
    this.states = zones.map((zone) => ({
      zone,
      votes: { touch: vote(), in: vote() },
      since: new Map(),
      lastFired: new Map(),
      armed: false,
      counts: [],
      expected: 0,
      lastBoxes: [],
      loiter: new Map(),
      lastTouchers: [],
      lastTouchTs: -1e18,
    }));
  }

  /** Feed one frame's tracked detections, in pixel coordinates. Returns new events. */
  update(detections: Detection[], ts: number): RuleEvent[] {
    const persons = detections.filter((d) => d.label === "person");
    return this.states.flatMap((st) => this.updateZone(st, persons, detections, ts));
  }

  private updateZone(st: ZoneState, persons: Detection[], detections: Detection[], ts: number): RuleEvent[] {
    const z = st.zone, cfg = this.cfg, events: RuleEvent[] = [];
    const objects = detections.filter((d) => z.guard.includes(d.label) && pointInPolygon(center(d.box), z.points));
    objects.push(...this.relabelled(st, detections, objects));
    const inside = persons.filter((p) => this.inZone(z, p));
    const touching = this.touching(z, persons, objects);
    if (touching.length) (st.lastTouchers = ids(touching)), (st.lastTouchTs = ts);

    if (z.restricted && st.votes.in.update(inside.length > 0)) {
      events.push(...this.fire(st, "intrusion", ids(inside), ts));
    }

    if (z.guard.length) {
      if (st.votes.touch.update(touching.length > 0)) {
        const start = setDefault(st.since, "touch", ts);
        if (ts - start >= cfg.interaction_s) events.push(...this.fire(st, "interaction", ids(touching), ts));
      } else st.since.delete("touch");

      st.counts.push(objects.length);
      if (st.counts.length > cfg.vote_m) st.counts.shift();
      const stable = this.stableCount(st.counts);
      if (!st.armed) st.expected = stable;
      if (stable && stable >= st.expected) {
        st.since.delete("missing");
        if (objects.length >= st.expected) st.lastBoxes = objects.map((o) => o.box);
        const gap = st.since.get("gap"), since = st.since.get("seen");
        st.since.delete("gap");
        if (gap != null && since != null) st.since.set("seen", since + (ts - gap)); // a short detection gap pauses the count
        const seen = setDefault(st.since, "seen", ts);
        st.armed = st.armed || ts - seen >= cfg.seen_s;
        if (st.armed && stable > st.expected) {
          // another object put down: learn it
          if (ts - setDefault(st.since, "more", ts) >= cfg.seen_s) st.expected = stable;
        } else st.since.delete("more");
      } else {
        st.since.delete("more");
        if (!st.armed && ts - setDefault(st.since, "gap", ts) >= cfg.missing_s) {
          st.since.delete("seen"); // gone too long: start over
          st.lastBoxes = [];
        }
        if (st.armed && this.hidden(st, persons, objects)) {
          st.since.delete("missing"); // behind a person: can't tell yet
        } else if (st.armed) {
          const missing = setDefault(st.since, "missing", ts);
          if (ts - missing >= cfg.missing_s) {
            const fired = this.fire(st, "removed", this.blame(st, ts), ts);
            if (fired.length) {
              st.armed = false;
              st.since.delete("missing");
              st.since.delete("seen");
              st.lastBoxes = [];
            }
            events.push(...fired);
          }
        }
      }
    }

    for (const p of inside) {
      if (p.trackId == null) continue;
      const span = st.loiter.get(p.trackId);
      if (span) span[1] = ts;
      else st.loiter.set(p.trackId, [ts, ts]);
    }
    for (const [t, [, last]] of st.loiter) if (ts - last > cfg.track_grace_s) st.loiter.delete(t);
    const loiterers = [...st.loiter].filter(([, [first]]) => ts - first >= cfg.loiter_s).map(([t]) => t);
    if (loiterers.length) events.push(...this.fire(st, "loitering", loiterers.sort((a, b) => a - b), ts));
    return events;
  }

  private inZone(z: Zone, p: Detection): boolean {
    const [x1, , x2, y2] = p.box;
    return pointInPolygon([(x1 + x2) / 2, y2], z.points) || boxOverlapRatio(p.box, z.points) >= this.cfg.person_overlap;
  }

  private touching(z: Zone, persons: Detection[], objects: Detection[]): Detection[] {
    const thr = this.cfg.touch_overlap;
    if (objects.length) return persons.filter((p) => objects.some((o) => boxIntersectionRatio(o.box, p.box) >= thr));
    if (!z.guard.length) return [];
    const zoneArea = polygonArea(z.points);
    return persons.filter((p) => polygonArea(clipToBox(z.points, p.box)) / zoneArea >= thr);
  }

  /** Largest k seen in >= vote_n of the recent frames (N-of-M vote on the count). */
  private stableCount(counts: number[]): number {
    let best = 0;
    for (let k = 1; k <= Math.max(0, ...counts); k++) {
      if (counts.filter((c) => c >= k).length >= this.cfg.vote_n) best = k;
    }
    return best;
  }

  /** Stand-ins for guarded objects the detector now calls something else (laptop -> book). */
  private relabelled(st: ZoneState, detections: Detection[], objects: Detection[]): Detection[] {
    const others = detections.filter((d) => d.label !== "person" && !st.zone.guard.includes(d.label));
    const out: Detection[] = [];
    for (const b of st.lastBoxes) {
      if (objects.some((o) => sameSpot(b, o.box))) continue;
      const d = others.find((o) => sameSpot(b, o.box) && !out.includes(o));
      if (d) out.push(d);
    }
    return out;
  }

  /** A person covers the last spot of an object that is not detected now. */
  private hidden(st: ZoneState, persons: Detection[], objects: Detection[]): boolean {
    const gone = st.lastBoxes.filter((b) => !objects.some((o) => boxIntersectionRatio(b, o.box) >= 0.5));
    const thr = this.cfg.occlude_overlap;
    return gone.some((b) => persons.some((p) => boxIntersectionRatio(b, p.box) >= thr));
  }

  /** Recent touchers, then forget them so a later event can't blame them again. */
  private blame(st: ZoneState, ts: number): number[] {
    const out = ts - st.lastTouchTs <= this.cfg.touch_memory_s ? st.lastTouchers : [];
    st.lastTouchers = [];
    return out;
  }

  private fire(st: ZoneState, type: EventType, trackIds: number[], ts: number): RuleEvent[] {
    if (ts - (st.lastFired.get(type) ?? -1e18) < this.cfg.cooldown_s) return [];
    st.lastFired.set(type, ts);
    return [{ type, zone: st.zone.name, trackIds: [...trackIds], ts }];
  }
}

const sameSpot = (a: Box, b: Box) => boxIntersectionRatio(a, b) >= 0.5 && boxIntersectionRatio(b, a) >= 0.5;

function setDefault<K>(m: Map<K, number>, k: K, v: number): number {
  if (!m.has(k)) m.set(k, v);
  return m.get(k)!;
}
