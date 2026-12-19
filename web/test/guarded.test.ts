import { describe, expect, it } from "vitest";
import { GuardedObjectRules, type Detection } from "../src/rules/guarded";
import { parseZone } from "../src/rules/zones";
import { load } from "./vectors";

const { scenarios } = load("guarded_object.json");

describe("guarded object rules match Python", () => {
  for (const sc of scenarios) {
    it(sc.name, () => {
      const rules = new GuardedObjectRules(sc.zones.map(parseZone), sc.config);
      const got = [];
      let i = 0;
      for (const seg of sc.frames) {
        const dets: Detection[] = seg.dets.map(([label, score, box, trackId]: Detection[keyof Detection][]) => ({
          label, score, box, trackId,
        }));
        for (let r = 0; r < seg.repeat; r++, i++) {
          for (const e of rules.update(dets, i * (1 / sc.fps))) {
            got.push({ frame: i, type: e.type, zone: e.zone, track_ids: e.trackIds });
          }
        }
      }
      expect(got).toEqual(sc.expected);
    });
  }
});
