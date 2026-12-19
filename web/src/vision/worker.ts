// Runs the ONNX models off the main thread. CPU WASM only: the WebGPU build of onnxruntime-web
// is 28 MiB, over Cloudflare's 25 MiB per-file limit.
import * as ort from "onnxruntime-web/wasm";
import { CONFIG } from "../config.gen";
import { decode, letterboxParams } from "./yolo";
import type { DetectRequest, ModelKey, WorkerReply, WorkerRequest } from "./protocol";

type Model = (typeof CONFIG.models)[ModelKey];

const scope = self as unknown as {
  name: string;
  crossOriginIsolated: boolean;
  postMessage(msg: WorkerReply): void;
  onmessage: ((e: MessageEvent<WorkerRequest>) => void) | null;
};

ort.env.wasm.numThreads = scope.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const sessions = new Map<ModelKey, Promise<ort.InferenceSession>>();
const keepIds = new Map<ModelKey, Set<number> | null>();
const size = 640;
const canvas = new OffscreenCanvas(size, size);
const ctx = canvas.getContext("2d", { willReadFrequently: true })!;

function session(key: ModelKey): Promise<ort.InferenceSession> {
  let s = sessions.get(key);
  if (!s) {
    const m: Model = CONFIG.models[key];
    s = ort.InferenceSession.create(`/models/${m.file}`, { executionProviders: ["wasm"] });
    s.catch(() => sessions.delete(key));
    sessions.set(key, s);
    keepIds.set(key, m.keep ? new Set(m.keep.map((c) => (m.classes as readonly string[]).indexOf(c))) : null);
  }
  return s;
}

/** Letterbox like trinetra/onnx_runtime.py and return an NCHW float tensor (RGB, 0..1). */
function preprocess(bitmap: ImageBitmap, inputSize: number) {
  if (inputSize !== size) throw new Error(`input size ${inputSize} not supported`);
  const lb = letterboxParams(bitmap.width, bitmap.height, size);
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(bitmap, lb.padX, lb.padY, lb.width, lb.height);
  const px = ctx.getImageData(0, 0, size, size).data;
  const area = size * size;
  const x = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    x[i] = px[4 * i] / 255;
    x[area + i] = px[4 * i + 1] / 255;
    x[2 * area + i] = px[4 * i + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", x, [1, 3, size, size]), lb };
}

async function detect(req: DetectRequest) {
  const { bitmap } = req;
  try {
    const results = [];
    for (const key of req.models) {
      const m: Model = CONFIG.models[key];
      const s = await session(key);
      const t0 = performance.now();
      const { tensor, lb } = preprocess(bitmap, m.inputSize);
      const out = await s.run({ [s.inputNames[0]]: tensor });
      const raw = decode(
        out[s.outputNames[0]].data as Float32Array,
        m.classes.length,
        m.confidence,
        m.iou,
        lb.scale,
        [lb.padX, lb.padY],
        [bitmap.height, bitmap.width],
        keepIds.get(key),
      );
      const weak: readonly string[] = m.experimentalClasses;
      results.push({
        model: key,
        ms: performance.now() - t0,
        detections: raw.map(([c, score, box]) => ({
          label: m.classes[c],
          score,
          box,
          experimental: weak.includes(m.classes[c]),
        })),
      });
    }
    scope.postMessage({ type: "result", id: req.id, results });
  } catch (err) {
    scope.postMessage({ type: "error", id: req.id, message: String(err) });
  } finally {
    bitmap.close();
  }
}

// In the production bundle onnxruntime-web lives in this file, so its WASM threads start this
// same script as workers named "em-pthread". They must keep ORT's own message handler.
const isOrtThread = scope.name.startsWith("em-pthread");

const handle = async (e: MessageEvent<WorkerRequest>) => {
  const msg = e.data;
  if (msg.type === "load") {
    try {
      await Promise.all(msg.models.map(session));
      scope.postMessage({ type: "ready", models: msg.models, threads: ort.env.wasm.numThreads ?? 1 });
    } catch (err) {
      scope.postMessage({ type: "error", id: -1, message: `Could not load models: ${err}` });
    }
  } else void detect(msg);
};

if (!isOrtThread) scope.onmessage = handle;
