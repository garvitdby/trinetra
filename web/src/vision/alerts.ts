import { CONFIG } from "../config.gen";
import { Vote } from "../rules/guarded";
import type { Det } from "./protocol";

/** First weapon detection that may raise an alert: experimental classes (knife) never do. */
export const weaponHit = (dets: Det[]): Det | undefined => dets.find((d) => !d.experimental);

/** Video debounce for weapon alerts (`weapon.vote` in config.yaml): N of the last M frames must hit. */
export const weaponVote = (): Vote => {
  const [n, m] = CONFIG.models.weapon.vote;
  return new Vote(n, m);
};

/** First fire/smoke detection: any one raises an alert. */
export const fireHit = (dets: Det[]): Det | undefined => dets[0];
