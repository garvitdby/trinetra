// Main-thread client for vision/worker.ts: one request in flight at a time.
import type { ModelKey, ModelResult, WorkerReply, WorkerRequest } from "./protocol";

export class Engine {
  private worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  private pending = new Map<number, { resolve: (r: ModelResult[]) => void; reject: (e: Error) => void }>();
  private loading: { resolve: (threads: number) => void; reject: (e: Error) => void } | null = null;
  private nextId = 1;

  constructor() {
    this.worker.onmessage = (e: MessageEvent<WorkerReply>) => {
      const msg = e.data;
      if (msg.type === "ready") {
        this.loading?.resolve(msg.threads);
        this.loading = null;
      } else if (msg.type === "result") {
        this.pending.get(msg.id)?.resolve(msg.results);
        this.pending.delete(msg.id);
      } else if (msg.id === -1) {
        this.loading?.reject(new Error(msg.message));
        this.loading = null;
      } else {
        this.pending.get(msg.id)?.reject(new Error(msg.message));
        this.pending.delete(msg.id);
      }
    };
    // A crashed worker (WASM failed to load, out of memory) would otherwise leave the loop waiting forever.
    // Without a message, the worker script itself did not load.
    this.worker.onerror = (e) =>
      this.failAll(
        new Error(e.message ? `Detection worker crashed: ${e.message}` : "The detector could not start. Reload the page and try again."),
      );
    this.worker.onmessageerror = () => this.failAll(new Error("Detection worker sent an unreadable message"));
  }

  private failAll(err: Error) {
    this.loading?.reject(err);
    this.loading = null;
    this.pending.forEach((p) => p.reject(err));
    this.pending.clear();
  }

  /** Load models (no-op for ones already loaded). Resolves with the WASM thread count. */
  load(models: ModelKey[]): Promise<number> {
    return new Promise((resolve, reject) => {
      this.loading = { resolve, reject };
      this.worker.postMessage({ type: "load", models } satisfies WorkerRequest);
    });
  }

  detect(bitmap: ImageBitmap, models: ModelKey[]): Promise<ModelResult[]> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "detect", id, models, bitmap } satisfies WorkerRequest, [bitmap]);
    });
  }

  /** Stop the worker; calls still waiting on it reject, so nobody waits forever. */
  terminate() {
    this.worker.terminate();
    this.failAll(new Error("Detection worker stopped"));
  }
}
