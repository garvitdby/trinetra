import { useEffect, useRef, useState } from "preact/hooks";
import { CONFIG } from "../config.gen";
import { GuardedObjectRules, type Detection, type RuleEvent } from "../rules/guarded";
import { parseZone, toPixels, type Point, type Zone } from "../rules/zones";
import { fireHit, weaponHit, weaponVote } from "../vision/alerts";
import { Engine } from "../vision/engine";
import type { Det, ModelKey } from "../vision/protocol";
import { Tracker } from "../vision/tracker";
import { draw } from "./overlay";
import { loadZones, saveZones } from "./zoneStore";

type Toggles = { weapon: boolean; fire_smoke: boolean; guard: boolean };
interface LogEntry {
  id: number;
  time: string;
  kind: string;
  text: string;
  img: string | null;
}

const GUARDABLE = (CONFIG.models.coco.keep ?? []).filter((c) => c !== "person");
const MAX_LOG = 30;
const BANNER_S = 3;

export function LiveTab() {
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const engine = useRef<Engine | null>(null);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("Camera off. Frames are processed on this device and never uploaded.");
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState({ fps: 0, ms: {} as Partial<Record<ModelKey, number>>, threads: 0 });
  const [toggles, setToggles] = useState<Toggles>({ weapon: true, fire_smoke: true, guard: true });
  const [facing, setFacing] = useState<"environment" | "user">("environment");
  const [zones, setZones] = useState<Zone[]>(loadZones);
  const [draft, setDraft] = useState<Point[] | null>(null);
  const [form, setForm] = useState({ name: "", guard: "", restricted: false });
  const [log, setLog] = useState<LogEntry[]>([]);
  const [aspect, setAspect] = useState<[number, number]>([16, 9]);

  // Mutable state the detection loop reads without re-rendering.
  const snaps = useRef(new Map<number, string | null>()); // live log entry id -> snapshot URL
  const live = useRef({
    toggles,
    zones,
    draft: [] as Point[],
    weapon: [] as Det[],
    fire: [] as Det[],
    tracked: [] as Detection[],
    banner: null as null | { text: string; until: number },
    rules: null as GuardedObjectRules | null,
    rulesKey: "",
    tracker: new Tracker(),
    weaponVote: weaponVote(),
    lastAlert: {} as Record<string, number>,
    loaded: new Set<ModelKey>(),
  });
  live.current.toggles = toggles;
  live.current.zones = zones;
  live.current.draft = draft ?? [];

  const redraw = () => {
    const v = video.current, c = canvas.current;
    if (!v || !c) return;
    // Before the camera starts, draw zones at the canvas's on-screen size.
    const vw = v.videoWidth || c.clientWidth, vh = v.videoHeight || c.clientHeight;
    if (!vw || !vh) return;
    if (c.width !== vw || c.height !== vh) {
      c.width = vw;
      c.height = vh;
    }
    const L = live.current, w = c.width, h = c.height;
    const now = performance.now() / 1000;
    draw(c.getContext("2d")!, {
      weapon: L.toggles.weapon ? L.weapon : [],
      fire: L.toggles.fire_smoke ? L.fire : [],
      tracked: L.toggles.guard ? L.tracked : [],
      zones: L.zones.map((z) => toPixels(z, w, h)),
      draft: L.draft.map(([x, y]) => [x * w, y * h] as Point),
      banner: L.banner && L.banner.until > now ? L.banner.text : null,
    });
  };

  useEffect(redraw, [zones, draft, toggles]);
  useEffect(() => saveZones(zones), [zones]);

  const addLog = (kind: string, text: string) => {
    const L = live.current;
    L.banner = { text, until: performance.now() / 1000 + BANNER_S };
    redraw();
    const entry: LogEntry = { id: Date.now() + Math.random(), time: new Date().toLocaleTimeString(), kind, text, img: null };
    const kept = snaps.current;
    kept.set(entry.id, null);
    for (const [id, url] of kept) {
      if (kept.size <= MAX_LOG) break;
      if (url) URL.revokeObjectURL(url);
      kept.delete(id);
    }
    setLog((l) => [entry, ...l.slice(0, MAX_LOG - 1)]);
    void snapshot().then((img) => {
      if (!img) return;
      if (!kept.has(entry.id)) return URL.revokeObjectURL(img); // dropped from the log meanwhile
      kept.set(entry.id, img);
      setLog((l) => l.map((e) => (e.id === entry.id ? { ...e, img } : e)));
    });
  };

  /** Local JPEG of the current frame with its overlay; an object URL, never uploaded. */
  const snapshot = async (): Promise<string | null> => {
    const v = video.current, c = canvas.current;
    if (!v || !c) return null;
    const snap = document.createElement("canvas");
    snap.width = v.videoWidth;
    snap.height = v.videoHeight;
    const ctx = snap.getContext("2d")!;
    ctx.drawImage(v, 0, 0);
    ctx.drawImage(c, 0, 0);
    const blob = await new Promise<Blob | null>((r) => snap.toBlob(r, "image/jpeg", 0.8));
    return blob ? URL.createObjectURL(blob) : null;
  };

  /** Forget tracks and rule state, so nothing carries over from a paused or different camera. */
  const resetGuard = () => {
    const L = live.current;
    L.tracker = new Tracker();
    L.weaponVote = weaponVote();
    L.tracked = [];
    L.rules = null;
    L.rulesKey = "";
  };

  const handleEvents = (events: RuleEvent[]) => {
    for (const e of events) {
      const who = e.trackIds.length ? ` · track ${e.trackIds.join(", ")}` : "";
      addLog(e.type, `${e.type} · ${e.zone}${who}`);
    }
  };

  const alertOnce = (kind: string, text: string, ts: number) => {
    const L = live.current;
    if (ts - (L.lastAlert[kind] ?? -1e18) < CONFIG.alertCooldownS) return;
    L.lastAlert[kind] = ts;
    addLog(kind, text);
  };

  // Detection loop: COCO every cycle for Guarded Object, weapon and fire/smoke take turns.
  useEffect(() => {
    if (!running) return;
    let alive = true, turn = 0, cycles = 0, windowStart = performance.now(), guardWasOn = false;
    const L = live.current;
    const loop = async () => {
      while (alive) {
        const v = video.current;
        if (!v || v.readyState < 2 || !v.videoWidth) {
          await new Promise((r) => setTimeout(r, 100));
          continue;
        }
        const t = L.toggles;
        if (t.guard && !guardWasOn) resetGuard();
        guardWasOn = t.guard;
        const models: ModelKey[] = [];
        if (t.guard) models.push("coco");
        const alternating = (["weapon", "fire_smoke"] as const).filter((k) => t[k]);
        if (alternating.length) models.push(alternating[turn++ % alternating.length]);
        if (!models.length) {
          await new Promise((r) => setTimeout(r, 200));
          continue;
        }
        const missing = models.filter((m) => !L.loaded.has(m));
        if (missing.length) {
          setStatus(`Loading ${missing.map(label).join(", ")}…`);
          const threads = await engine.current!.load(missing);
          missing.forEach((m) => L.loaded.add(m));
          setStats((s) => ({ ...s, threads }));
          setStatus("Running on this device.");
        }
        const ts = performance.now() / 1000;
        const results = await engine.current!.detect(await createImageBitmap(v), models);
        if (!alive) break;
        const ms: Partial<Record<ModelKey, number>> = {};
        for (const r of results) {
          ms[r.model] = r.ms;
          if (r.model === "weapon") {
            L.weapon = r.detections;
            const hit = weaponHit(r.detections);
            if (L.weaponVote.update(!!hit) && hit) alertOnce("weapon", `weapon · ${hit.label} ${Math.round(hit.score * 100)}%`, ts);
          } else if (r.model === "fire_smoke") {
            L.fire = r.detections;
            const hit = fireHit(r.detections);
            if (hit) alertOnce("fire", `${hit.label} · ${Math.round(hit.score * 100)}%`, ts);
          } else {
            L.tracked = L.tracker.update(r.detections, ts);
            const w = v.videoWidth, h = v.videoHeight;
            const key = `${w}x${h}:${JSON.stringify(L.zones)}`;
            if (key !== L.rulesKey) {
              L.rules = new GuardedObjectRules(L.zones.map((z) => toPixels(z, w, h)), CONFIG.rules);
              L.rulesKey = key;
            }
            handleEvents(L.rules!.update(L.tracked, ts));
          }
        }
        redraw();
        cycles++;
        const now = performance.now();
        if (now - windowStart >= 1000) {
          const fps = (cycles * 1000) / (now - windowStart);
          setStats((s) => ({ ...s, fps, ms: { ...s.ms, ...ms } }));
          cycles = 0;
          windowStart = now;
        } else setStats((s) => ({ ...s, ms: { ...s.ms, ...ms } }));
      }
    };
    loop().catch((err) => {
      // Start over with a fresh worker next time: this one may have crashed.
      engine.current?.terminate();
      engine.current = null;
      L.loaded.clear();
      setError(err instanceof Error ? err.message : String(err));
      stop();
    });
    return () => {
      alive = false;
    };
  }, [running]);

  const start = async (face = facing) => {
    setError(null);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser has no camera API (HTTPS is required).");
      stopTracks();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: face }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      const v = video.current!;
      v.srcObject = stream;
      await v.play();
      engine.current ??= new Engine();
      resetGuard();
      setStatus("Starting…");
      setRunning(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const stopTracks = () => {
    const s = video.current?.srcObject as MediaStream | null;
    s?.getTracks().forEach((t) => t.stop());
    if (video.current) video.current.srcObject = null;
  };

  const stop = () => {
    setRunning(false);
    stopTracks();
    setStatus("Camera off.");
  };

  useEffect(() => () => {
    stopTracks();
    engine.current?.terminate();
    snaps.current.forEach((url) => url && URL.revokeObjectURL(url));
  }, []);

  const flip = () => {
    const next = facing === "environment" ? "user" : "environment";
    setFacing(next);
    if (running) void start(next);
  };

  // -- zone drawing ---------------------------------------------------------------------------
  const onCanvasClick = (e: MouseEvent) => {
    if (!draft) return;
    const r = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect();
    const p: Point = [clamp01((e.clientX - r.left) / r.width), clamp01((e.clientY - r.top) / r.height)];
    setDraft([...draft, p]);
  };

  const beginZone = () => {
    setDraft([]);
    setForm({ name: `zone ${zones.length + 1}`, guard: "", restricted: false });
  };

  const finishZone = () => {
    if (!draft) return;
    try {
      const name = form.name.trim() || `zone ${zones.length + 1}`;
      if (zones.some((z) => z.name === name)) throw new Error(`A zone named "${name}" exists`);
      const z = parseZone({ name, points: draft, restricted: form.restricted, guard: form.guard || undefined });
      setZones([...zones, z]);
      setDraft(null);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const onMeta = () => {
    const v = video.current;
    if (v?.videoWidth) setAspect([v.videoWidth, v.videoHeight]);
    redraw();
  };

  return (
    <section class="live">
      <div class="stage-wrap">
        <div class={`stage ${draft ? "drawing" : ""}`} style={{
            aspectRatio: `${aspect[0]} / ${aspect[1]}`,
            // Width, not max-height, so the stage keeps the video's shape and the overlay lines up.
            width: `min(100%, calc(75dvh * ${aspect[0] / aspect[1]}))`,
          }}>
          <video ref={video} playsInline muted onLoadedMetadata={onMeta} onResize={onMeta} />
          <canvas ref={canvas} onClick={onCanvasClick} aria-label="Detections overlay" />
          {!running && (
            <div class="stage-empty">
              <button class="primary" onClick={() => start()}>Start camera</button>
              <p>Runs entirely in your browser. Nothing is uploaded.</p>
            </div>
          )}
        </div>
        <div class="statusbar" role="status">
          <span>{status}</span>
          {running && (
            <span class="mono">
              {stats.fps.toFixed(1)} cycles/s · WASM ×{stats.threads}
              {Object.entries(stats.ms).map(([k, v]) => ` · ${label(k as ModelKey)} ${Math.round(v!)} ms`)}
            </span>
          )}
        </div>
        {error && <p class="error" role="alert">{error}</p>}
      </div>

      <aside class="panel">
        <div class="controls">
          {running ? <button onClick={stop}>Stop</button> : <button class="primary" onClick={() => start()}>Start camera</button>}
          <button onClick={flip}>Switch camera</button>
        </div>

        <fieldset>
          <legend>Detectors</legend>
          {(["weapon", "fire_smoke", "guard"] as const).map((k) => (
            <label key={k} class="check">
              <input type="checkbox" checked={toggles[k]} onChange={() => setToggles({ ...toggles, [k]: !toggles[k] })} />
              {k === "guard" ? "Guarded Object (people + objects)" : label(k)}
            </label>
          ))}
        </fieldset>

        <fieldset>
          <legend>Zones</legend>
          {draft ? (
            <div class="zone-form">
              <p class="hint">Tap the video to add corners ({draft.length} so far, need 3+).</p>
              <label>
                Name
                <input value={form.name} onInput={(e) => setForm({ ...form, name: e.currentTarget.value })} />
              </label>
              <label>
                Guard object
                <select value={form.guard} onChange={(e) => setForm({ ...form, guard: e.currentTarget.value })}>
                  <option value="">none</option>
                  {GUARDABLE.map((c) => <option key={c} value={c}>{c.replace("_", " ")}</option>)}
                </select>
              </label>
              <label class="check">
                <input type="checkbox" checked={form.restricted} onChange={() => setForm({ ...form, restricted: !form.restricted })} />
                Restricted (any person = intrusion)
              </label>
              <div class="controls">
                <button class="primary" disabled={draft.length < 3} onClick={finishZone}>Save zone</button>
                <button onClick={() => setDraft(draft.slice(0, -1))} disabled={!draft.length}>Undo point</button>
                <button onClick={() => setDraft(null)}>Cancel</button>
              </div>
            </div>
          ) : (
            <>
              <ul class="zones">
                {zones.map((z) => (
                  <li key={z.name}>
                    <span>
                      <b>{z.name}</b>
                      {z.guard.length ? ` · guards ${z.guard.join(", ").replace("_", " ")}` : ""}
                      {z.restricted ? " · restricted" : ""}
                    </span>
                    <button class="small" onClick={() => setZones(zones.filter((x) => x !== z))} aria-label={`Delete ${z.name}`}>✕</button>
                  </li>
                ))}
                {!zones.length && <li class="hint">No zones. Draw one around an object to guard it.</li>}
              </ul>
              <button onClick={beginZone}>Draw zone</button>
            </>
          )}
        </fieldset>

        <fieldset>
          <legend>Events</legend>
          <ul class="events">
            {log.map((e) => (
              <li key={e.id} class={`ev-${e.kind}`}>
                {e.img ? <a href={e.img} download={`trinetra-${e.kind}.jpg`}><img src={e.img} alt="" /></a> : <div class="thumb" />}
                <span><time>{e.time}</time> {e.text}</span>
              </li>
            ))}
            {!log.length && <li class="hint">Events and snapshots appear here. They stay on this device.</li>}
          </ul>
        </fieldset>
      </aside>
    </section>
  );
}

function label(k: ModelKey | "guard"): string {
  return { weapon: "Weapon", fire_smoke: "Fire / smoke", coco: "People + objects", guard: "Guarded Object" }[k];
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
