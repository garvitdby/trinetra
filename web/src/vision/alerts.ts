import type { Det } from "./protocol";

/** First weapon detection that may raise an alert: experimental classes (knife) never do. */
export const weaponHit = (dets: Det[]): Det | undefined => dets.find((d) => !d.experimental);

/** First fire/smoke detection: any one raises an alert. */
export const fireHit = (dets: Det[]): Det | undefined => dets[0];
