// Zones are kept in 0..1 video coordinates in localStorage, so they survive reloads and camera
// resolution changes. Nothing leaves the device.
import { parseZone, type Zone } from "../rules/zones";

const KEY = "trinetra.zones.v1";

export function loadZones(): Zone[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(raw) ? raw.map(parseZone) : [];
  } catch {
    return [];
  }
}

export function saveZones(zones: Zone[]) {
  localStorage.setItem(KEY, JSON.stringify(zones));
}
