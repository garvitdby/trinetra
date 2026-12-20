import { useEffect, useRef, useState } from "preact/hooks";
import { draw } from "../live/overlay";
import { fireHit, weaponHit } from "../vision/alerts";
import { Engine } from "../vision/engine";
import type { Det, ModelKey } from "../vision/protocol";

type Key = Extract<ModelKey, "weapon" | "fire_smoke">;
const MODELS: { key: Key; name: string }[] = [
  { key: "weapon", name: "Weapon" },
  { key: "fire_smoke", name: "Fire / smoke" },
];
const MAX_MB = 20;
/** Longest side kept after loading: bigger photos cost hundreds of MB and exceed phone canvas limits. */
const MAX_SIDE = 4096;

interface Result {
  weapon: Det[];
  fire: Det[];
  ms: Partial<Record<Key, number>>;
}

/** Loads a photo, shrunk so its longest side is at most MAX_SIDE. Applies EXIF orientation. */
async function loadImage(f: File): Promise<{ bitmap: ImageBitmap; scaled: boolean }> {
  const full = await createImageBitmap(f);
  const k = MAX_SIDE / Math.max(full.width, full.height);
  if (k >= 1) return { bitmap: full, scaled: false };
  try {
    const opts = { resizeWidth: Math.round(full.width * k), resizeHeight: Math.round(full.height * k), resizeQuality: "high" } as const;
    return { bitmap: await createImageBitmap(full, opts), scaled: true };
  } finally {
    full.close();
  }
}

/** Runs the same in-browser models as the Live tab on one image: nothing is uploaded. */
export function UploadTab({ active }: { active: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const engine = useRef<Engine | null>(null);
  const loaded = useRef(new Set<ModelKey>());
  const runId = useRef(0); // bumped by every new run, new image or tab exit, so stale results are dropped
  const queue = useRef<Promise<unknown>>(Promise.resolve()); // one engine call at a time
  const [bitmap, setBitmap] = useState<ImageBitmap | null>(null);
  const [scaled, setScaled] = useState(false);
  const [name, setName] = useState<string | null>(null);
  const [on, setOn] = useState<Record<Key, boolean>>({ weapon: true, fire_smoke: true });
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [drag, setDrag] = useState(false);

  const stopEngine = () => {
    engine.current?.terminate();
    engine.current = null;
    loaded.current.clear();
  };

  // Free the worker and its models when leaving the tab, so it never runs beside the Live tab's.
  useEffect(() => {
    if (active) return;
    runId.current++;
    stopEngine();
    setStatus(null);
  }, [active]);
  useEffect(() => stopEngine, []);
  useEffect(() => () => bitmap?.close(), [bitmap]);

  // Draw the image and, once there is a result, its boxes.
  useEffect(() => {
    const c = canvas.current;
    if (!c || !bitmap) return;
    c.width = bitmap.width;
    c.height = bitmap.height;
    const ctx = c.getContext("2d")!;
    draw(ctx, { weapon: result?.weapon ?? [], fire: result?.fire ?? [], tracked: [], zones: [], draft: [], banner: null });
    ctx.globalCompositeOperation = "destination-over"; // boxes on top of the photo
    ctx.drawImage(bitmap, 0, 0);
    ctx.globalCompositeOperation = "source-over";
  }, [bitmap, result]);

  const pick = async (f: File | undefined) => {
    if (!f) return;
    const id = ++runId.current;
    setResult(null);
    setError(null);
    setStatus(null);
    if (!f.type.startsWith("image/")) return setError("Choose an image file.");
    if (f.size > MAX_MB * 1024 * 1024) return setError(`Image is larger than ${MAX_MB} MB.`);
    try {
      const img = await loadImage(f);
      if (id !== runId.current) return img.bitmap.close(); // another image was picked meanwhile
      setBitmap(img.bitmap);
      setScaled(img.scaled);
      setName(f.name);
    } catch {
      if (id !== runId.current) return;
      setError("This browser can't decode that image. Try a JPEG or PNG.");
    }
  };

  const run = async () => {
    if (!bitmap) return;
    const models = MODELS.filter((m) => on[m.key]).map((m) => m.key);
    const id = ++runId.current;
    const stale = () => id !== runId.current;
    setError(null);
    setResult(null);
    setStatus("Waiting…");
    let copy: ImageBitmap | null = null;
    const previous = queue.current;
    let done!: () => void;
    queue.current = new Promise<void>((r) => (done = r));
    try {
      // Copy now: the worker takes ownership of what it is sent, and picking another image closes this one.
      copy = await createImageBitmap(bitmap);
      await previous; // a stale run may still be using the engine
      if (stale()) return;
      engine.current ??= new Engine();
      const eng = engine.current;
      const missing = models.filter((m) => !loaded.current.has(m));
      if (missing.length) {
        setStatus("Loading models (first run only)…");
        await eng.load(missing);
        if (stale()) return;
        missing.forEach((m) => loaded.current.add(m));
      }
      setStatus("Detecting…");
      const sent = copy;
      copy = null;
      const results = await eng.detect(sent, models);
      if (stale()) return;
      const r: Result = { weapon: [], fire: [], ms: {} };
      for (const x of results) {
        if (x.model === "weapon") r.weapon = x.detections;
        if (x.model === "fire_smoke") r.fire = x.detections;
        r.ms[x.model as Key] = x.ms;
      }
      setResult(r);
    } catch (err) {
      if (stale()) return; // the tab was left (worker stopped on purpose) or a new run started
      stopEngine(); // may have crashed; start fresh next time
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      copy?.close();
      done();
      if (!stale()) setStatus(null);
    }
  };

  const dets = result ? [...result.weapon, ...result.fire] : [];
  const isAlert = !!result && !!(weaponHit(result.weapon) || fireHit(result.fire));

  return (
    <section class="upload">
      <div class="panel">
        <p class="hint">
          Check one photo with the same models as the Live tab. It runs in this browser: the image is not uploaded.
        </p>
        <label
          class={`drop${drag ? " over" : ""}`}
          onDragOver={(e) => (e.preventDefault(), setDrag(true))}
          onDragLeave={(e) => {
            // Moving over the box's own text fires dragleave too; only clear when the pointer really leaves.
            if (!(e.currentTarget as HTMLElement).contains(e.relatedTarget as Node | null)) setDrag(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            void pick(e.dataTransfer?.files[0]);
          }}
        >
          <input type="file" accept="image/*" onChange={(e) => void pick((e.currentTarget as HTMLInputElement).files?.[0])} />
          <span>{name ?? "Choose an image or drop it here"}</span>
          <small>Any image your browser can open, up to {MAX_MB} MB</small>
        </label>
        <fieldset>
          <legend>Models</legend>
          {MODELS.map((m) => (
            <label key={m.key} class="check">
              <input
                type="checkbox"
                checked={on[m.key]}
                onChange={(e) => setOn({ ...on, [m.key]: (e.currentTarget as HTMLInputElement).checked })}
              />
              {m.name}
            </label>
          ))}
        </fieldset>
        <div class="controls">
          <button class="primary" disabled={!bitmap || !!status || !(on.weapon || on.fire_smoke)} onClick={run}>
            {status ? "Working…" : "Detect"}
          </button>
        </div>
        <p class="hint" role="status" aria-live="polite">{status ?? ""}</p>
        {error && <p class="error" role="alert">{error}</p>}
        {result && (
          <div class="result">
            <p>
              <span class={`badge ${isAlert ? "alert" : "ok"}`}>{isAlert ? "Alert" : "No alert"}</span>
              <span class="hint mono">
                {" "}
                {Object.values(result.ms).map((ms) => `${Math.round(ms!)} ms`).join(" + ")} on this device
              </span>
            </p>
            {dets.length ? (
              <table>
                <thead>
                  <tr><th>Label</th><th>Score</th><th>Box (x1, y1, x2, y2){scaled ? `, ≤${MAX_SIDE} px copy` : ""}</th></tr>
                </thead>
                <tbody>
                  {dets.map((d, i) => (
                    <tr key={i}>
                      <td>
                        {d.label}
                        {d.experimental && <span class="badge exp">exp.</span>}
                      </td>
                      <td class="mono">{(d.score * 100).toFixed(1)}%</td>
                      <td class="mono">{d.box.map(Math.round).join(", ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p class="hint">Nothing detected above the threshold.</p>
            )}
          </div>
        )}
      </div>
      <div class="stage upload-stage">
        {bitmap ? <canvas ref={canvas} aria-label={result ? "Image with detections drawn" : "Selected image"} /> : <p class="hint">No image yet.</p>}
      </div>
    </section>
  );
}
