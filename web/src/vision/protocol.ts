import type { Box } from "./yolo";

export type ModelKey = "weapon" | "fire_smoke" | "coco";

export interface Det {
  label: string;
  score: number;
  box: Box;
  experimental: boolean;
}

export interface ModelResult {
  model: ModelKey;
  ms: number;
  detections: Det[];
}

export interface DetectRequest {
  type: "detect";
  id: number;
  models: ModelKey[];
  bitmap: ImageBitmap;
}

export type WorkerRequest = { type: "load"; models: ModelKey[] } | DetectRequest;

export type WorkerReply =
  | { type: "ready"; models: ModelKey[]; threads: number }
  | { type: "result"; id: number; results: ModelResult[] }
  | { type: "error"; id: number; message: string };
