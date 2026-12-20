import { expect, it } from "vitest";
import { boxIntersectionRatio, boxOverlapRatio, pointInPolygon } from "../src/rules/zones";
import { load } from "./vectors";

const g = load("geometry.json");

it("point in polygon matches Python", () => {
  for (const c of g.point_in_polygon) expect(pointInPolygon(c.point, c.poly), JSON.stringify(c)).toBe(c.inside);
});

it("overlap ratios match Python", () => {
  for (const c of g.box_overlap_ratio) expect(boxOverlapRatio(c.box, c.poly)).toBeCloseTo(c.ratio, 9);
  for (const c of g.box_intersection_ratio) expect(boxIntersectionRatio(c.a, c.b)).toBeCloseTo(c.ratio, 9);
});
