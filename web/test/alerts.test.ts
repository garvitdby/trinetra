import { expect, it } from "vitest";
import { CONFIG } from "../src/config.gen";
import { weaponHit, weaponVote } from "../src/vision/alerts";

const gun = { label: "gun", score: 0.9, box: [0, 0, 10, 10] as [number, number, number, number], experimental: false };
const knife = { ...gun, label: "knife", experimental: true };

it("ignores experimental classes", () => {
  expect(weaponHit([knife])).toBeUndefined();
  expect(weaponHit([knife, gun])).toBe(gun);
});

it("weapon vote needs N of the last M frames", () => {
  expect(CONFIG.models.weapon.vote).toEqual([2, 3]);
  const v = weaponVote();
  expect([true, false, false, true, true, false, false].map((x) => v.update(x))).toEqual([
    false, false, false, false, true, true, false,
  ]);
});
