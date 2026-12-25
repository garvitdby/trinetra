# TriNetra roadmap (phase by phase)

The source of truth between Claude Code sessions. Each phase is **one session**:
1. Start with the phase's prompt.
2. Build and test.
3. Commit.
4. Run `/handoff` (updates NOTES.md).
5. `/clear`.

Done so far: Phase 0 (cleanup), Phase 1 (ONNX core, FastAPI, CLI), Phase 2 (repo, CI, ruff) Phase 3 (Guarded Object, 42 tests, manual webcam test passed), Phase 4 (both models trained on Kaggle), Phase 5 (new models swapped in, evaluation harness) Phase 6 (in-browser site live at trinetra.garvitdubey.me, no server) and Phase 7 (ntfy/Telegram alerts, SQLite event log) and Phase 8 (portfolio page, resume bullets, README). Next: the Later list. Roboflow was removed.

---

## How to use Claude Code efficiently
| When | Command | Why |
|---|---|---|
| Start of every phase | Paste the phase's **start prompt** below | Claude reloads context from files, not from chat history |
| A phase touches more than 3 files | Shift+Tab into plan mode, or `/spec-plan` | Your global rule: plan first |
| Mid-phase, context getting long | `/compact` | Keeps the decisions and drops the tool noise. **Don't** `/clear` mid-phase |
| Phase finished and tests green | `/review`, then `/cust-ship` | Catch bugs and secrets, then build, test and commit |
| After the commit | `/handoff`, then **`/clear`** | NOTES.md carries state forward, and a fresh context is cheaper and sharper |
| Deploy phases | `/deploy` | Follows your zero-cost hosting rules |

Rules for every phase:
- Keep `pytest -q` green.
- No secrets in code; use env vars.
- Don't push to `main` without asking.
- Never commit `data/`, `alerts/` or weights.

---

## Phase 2: Repo, CI and hygiene (about 1 session)
**Start prompt:** `Read docs/ROADMAP.md and NOTES.md. Do Phase 2.`
1. Delete the legacy `test/` folder. `tests/` replaces it.
2. Add `.github/workflows/ci.yml`:
   - Python 3.12, install `requirements.txt` + `pytest httpx`, run `pytest -q`.
   - Model tests skip on CI because they're guarded by `needs_models`.
3. Add `ruff` (lint and format) to dev requirements and fix any findings.
4. Create a public GitHub repo `trinetra` and make the first commit on a `dev` branch. **Ask before pushing.**

**Done when:** CI is green on GitHub, and `git status` is clean with no weights or data tracked.
**Then:** `/cust-ship`, `/handoff`, `/clear`

## Phase 3: Guarded Object and intrusion zones (1–2 sessions, no training needed)
**Start prompt:** `Read docs/ROADMAP.md and NOTES.md. Plan Phase 3 (Guarded Object), then build it.`

**Goal:** replace the deleted ORB "precious object" tracker. It saved an image on every frame, and any person anywhere in the frame triggered it. The new version alerts only on real events near a guarded object, with one snapshot per event.

**Design:**
- `scripts/export_onnx.py coco`: export a COCO-pretrained YOLO11n to `models/onnx/yolo11n_coco.onnx`, about 10 MB. Needs `ultralytics` (dev-only, AGPL-3.0).
- `trinetra/detectors/coco.py`: `CocoDetector`, which reuses the YOLO11 output path already in `trinetra/detectors/weapon.py`. Move the shared YOLO decoding into `trinetra/yolo.py`. Filter to `person` plus guardable classes (laptop, backpack, handbag, suitcase, cell phone, bottle, …).
- `trinetra/zones.py`: `Zone` (polygon, name), point-in-polygon, box overlap ratio. Pure numpy, no model.
- `trinetra/rules/guarded_object.py`: a per-zone state machine fed with **tracked** detections (`trinetra/tracking.py`). It emits `Event(type, zone, track_ids, ts)`:

  | Event | Fires when |
  |---|---|
  | `interaction` | A person box overlaps the guarded object or zone for ≥ `interaction_s` (default 1 s) |
  | `removed` | The guarded object is absent from the zone for ≥ `missing_s` (default 3 s), after it was seen for ≥ 2 s |
  | `loitering` | The same person track stays in the zone for ≥ `loiter_s` (default 30 s) |
  | `intrusion` | A person enters a zone marked `restricted` |

  Debounce with an N-of-M frame vote. Each event type per zone fires once, then rearms after `cooldown_s`.
- Snapshots: reuse `trinetra/alerts.py` `AlertSink`. Save one annotated JPEG and a JSON with the event, zone and track ids. Snapshots stay on the device.
- `config/config.yaml`: a `guarded_object:` section (classes, thresholds, cooldown). Zones go in `config/zones.yaml`, using pixel or normalised coordinates.
- `cli.py`:
  - `--guard laptop --zone 0.4,0.5,0.7,0.9` to guard an object type inside a box.
  - `--zones config/zones.yaml`.
  - Draws zones, track ids and the event banner.
- Small or unknown objects (like earbuds) fall back to **zone-change mode** (`mode: change`): while a person overlaps the zone it is marked touched; when they leave, the zone is compared with a reference frame (`cv2.absdiff` plus a threshold) and a `changed` event fires if it differs. Comparing after the person leaves avoids counting the person's own pixels as a change.
- The API stays single-image. Guarded Object is stateful, so it runs in the CLI now and in the browser in Phase 6.

**Tests (no model needed):** feed synthetic detection sequences to the state machine.
- A person overlapping for 0.5 s gives no event; at 1.2 s it gives `interaction`.
- The object disappearing for 3 s gives `removed`.
- The cooldown suppresses duplicates.
- Point-in-polygon edge cases.
- One model test checks that `CocoDetector` finds a person in a fixture image.

**Done when:**
- The tests pass.
- `python cli.py --source 0 --guard laptop --zone ... --show --save-alerts` raises `interaction` and `removed` correctly in a manual webcam test.
- Exactly one snapshot is saved per event.

**Then:** `/review`, `/cust-ship`, `/handoff`, `/clear`

## Phase 4: Retrain the models on Kaggle (Claude writes it; you run it on Kaggle)
**Start prompt:** `Read docs/ROADMAP.md and NOTES.md. Do Phase 4: write the Kaggle notebooks.`
1. `training/weapon_yolo11n.ipynb`:
   - Weapon dataset (Roboflow Universe zip, CC BY 4.0) uploaded as a private Kaggle dataset.
   - YOLO11n, 100+ epochs, imgsz 640, augmentation.
   - Export ONNX (FP16) and record mAP@0.5, precision and recall per class.
2. `training/fire_smoke_yolo11n.ipynb`: the same pipeline on D-Fire. This replaces the whole-frame classifier with a detector.
3. You run both on Kaggle (free GPU, about 30 h/week) and download `<name>.zip` (ONNX FP32 + FP16, `best.pt`, `results.csv`, `metrics.json`, plots).

As built:
- Weapon data is pooled (`train`, `valid`, `export`) and re-split 80/10/10 by source image, so Roboflow's augmented copies don't leak across splits. The local export had no test split and only 13 knife boxes in `train`; knife is still scarce (about 186/22/29 boxes).
- D-Fire keeps its official test split; 10% of train becomes val. `metrics.json` also records false alarms on background images and on black, grey and white frames.
- FP16 is converted with `keep_io_types=True`, so input and output stay float32 and `trinetra/yolo.py` needs no change. Both notebooks pass a CPU smoke test (`TRINETRA_SMOKE=1`).
- The notebooks are generated: edit `training/build_notebooks.py` and rerun it. `tests/test_notebooks.py` fails if they drift.
- Training stops itself before the 11 h mark, so Kaggle's 12 h limit can't kill it before export.

**Done when:** both notebooks are committed and you have the trained ONNX files plus metrics.
**Then:** `/clear`. Training runs on Kaggle, so you don't need Claude while it's running.

## Phase 5: Swap in the new models and add an evaluation harness (1 session)
**Start prompt:** `Read docs/ROADMAP.md and NOTES.md. Do Phase 5. New models are in models/onnx/.`
1. Point `config.yaml` at the new weapon and fire models. Fire/smoke becomes a detector, reusing `trinetra/yolo.py`.
2. Keep accident as `experimental` (badge in the API response) or hide it.
3. `scripts/evaluate.py`: precision and recall per module on held-out images, plus false alerts per minute on clips. Write the results to `docs/metrics.md`.
4. Update the README metrics table with the measured numbers only.
5. Publish the ONNX models to a Hugging Face Hub model repo. The Dockerfile downloads them at build time.

As built:
- Config uses `weapon_yolo11n_fp16.onnx` and `fire_smoke_yolo11n_fp16.onnx`. FP16 passed the parity check and runs as fast as FP32 on CPU. Both run through `YoloDetector` (`trinetra/detectors/yolo_detectors.py`); the VGG16 fire classifier is gone.
- Knife is in `weapon.experimental_classes`: it is returned with `experimental: true` but never sets `alert`. Accident responses carry `experimental: true`.
- `python -m scripts.evaluate` reads only local data: the weapon test split (`training/splits/weapon_test.txt`), the old fire classifier's image set and clips, the accident test set and three negative clips. `--dfire PATH` adds box-level D-Fire scores. Old vs new weapon models are compared only on test images the old model never trained on.
- `python -m scripts.publish_models --repo <user>/trinetra-models [--public]` uploads with `HF_TOKEN` from env and rewrites `config/models.sha256`. The Dockerfile runs `scripts/fetch_models.py` (repo from `MODELS_REPO`, version from `MODELS_REV`), which checks each file against `config/models.sha256`. Uploaded to huggingface.co/GarvItdby/trinetra-models (public, commit 9a6f238); the Dockerfile pins that commit.

**Done when:** `docs/metrics.md` is generated and the tests pass with the new models.
**Then:** `/cust-ship`, `/handoff`, `/clear`

## Phase 6: Web frontend and deploy (1–2 sessions)
**Start prompt:** `Read docs/ROADMAP.md and NOTES.md. Plan Phase 6 (frontend + deploy).`
1. `web/`: a static Vite + TypeScript site.
   - **Live tab:** webcam with ONNX Runtime Web (WASM/WebGPU) running weapon, fire and Guarded Object in the browser. You draw zones with the mouse. The rules engine is ported to TypeScript and shares its test vectors with the Python tests.
   - **Upload tab:** calls the HF Space API.
   - **About tab:** metrics, limitations and privacy.
2. Deploy the API to a Hugging Face Space (Docker, the existing `Dockerfile`).
3. Deploy the web app to Cloudflare Workers Static Assets at `trinetra.garvitdubey.me` (`/deploy`, cloudflare-static skill). Models must be ≤ 25 MiB per file, using FP16 or INT8.
4. Restrict API CORS to the live domain.

As built (6A, Live tab):
- Preact + Vite + TypeScript. `npm run models` fetches the FP16 models from the HF revision pinned in the Dockerfile and checks them against `config/models.sha256`; `npm test` and `npm run build` don't need them.
- `web/src/config.gen.ts` is generated by `python -m scripts.gen_web_config` from `config/config.yaml`; `tests/test_web_config.py` fails if it's stale.
- The YOLO decode/NMS, zones and Guarded Object rules are ported to TS. `tests/vectors/*.json` (written by `python -m scripts.gen_vectors`, checked for drift by pytest) are replayed by both `tests/test_vectors.py` and `web/test/*.test.ts`; decode and NMS match the Python/OpenCV output exactly (float32 maths, OpenCV NMS rules).
- CPU WASM only (`onnxruntime-web/wasm`, 14.2 MiB): the WebGPU build is 28.2 MiB, over Cloudflare's 25 MiB limit. COOP/COEP headers enable 4 threads, about 200 ms per model per frame on the dev laptop. COCO runs every cycle; weapon and fire/smoke take turns.
- The browser uses an IoU tracker, not ByteTrack (since 2026-12-21: constant-velocity prediction + Hungarian matching). Zone-change mode stays CLI-only. `yolo11n_coco_fp16.onnx` was added to the HF repo (commit 1df2bd4); the CLI uses it too.

As built (6B):
- **No HF Space.** Free Docker and Gradio Spaces now need HF PRO (`402 Payment Required` on create, 2026-12-20). The user chose to run Upload in the browser too, so the public site has no server at all. The API (`api/main.py`, Dockerfile) stays for self-hosting; `api.cors_origins` defaults to `[]`.
- Upload tab (`web/src/upload/UploadTab.tsx`): runs one image (≤ 20 MB) through the in-browser weapon and fire/smoke models (its own `Engine` worker) and draws boxes with `live/overlay.ts`. On `tests/fixtures/weapon_gun.jpg` it gives the same result as Python (gun 0.7358, box 165,358,276,458). Accident is not in the public demo.
- About tab: metric rows in `web/src/about/metrics.ts` are copied from `docs/metrics.md`; `web/test/metrics.test.ts` fails if a row isn't in that file.
- Cloudflare: `web/wrangler.jsonc` (assets from `dist/`, SPA fallback, custom domain). Deployed 2026-12-20 with `npm run models && npm run build && npx wrangler deploy`; live at https://trinetra.garvitdubey.me with COOP/COEP from `public/_headers`. The largest file is the 14.8 MB WASM.
- Phone test (user, 2026-12-20, Live tab on the live site): person/object 112–117 ms, weapon and fire/smoke 102–107 ms each per frame. The Live tab also works offline after the first load. Redeployed with the timings in the About tab.

**Status: done (2026-12-20).**
- Repo made public on GitHub with an AGPL-3.0 `LICENSE` (Ultralytics is AGPL-3.0); `dev` merged into `main`.

**Done when:** the live URL works on mobile and desktop, the webcam demo runs offline after load, and the upload returns results.
**Then:** `/cust-ship`, `/handoff`, `/clear`

## Phase 7: Alerts and event log (1 session)
**Start prompt:** `Read docs/ROADMAP.md and NOTES.md. Do Phase 7.`
1. `trinetra/notify.py`: Telegram bot and ntfy.sh senders. Tokens come from env and are opt-in. Send the snapshot plus a one-line message.
2. Event log in SQLite locally (`events.db`) and `cli.py events` to list or export events.
3. Optional: daily summary.

As built:
- No new dependencies: `trinetra/notify.py` uses stdlib `urllib` (ntfy `PUT` with the JPEG, Telegram `sendPhoto` multipart), and `trinetra/events.py` uses `sqlite3`. A channel is on only when its env vars are set (`NTFY_TOPIC` [+ `NTFY_SERVER`, `NTFY_TOKEN`], or `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`). `cli.py` reads a repo-root `.env` (stdlib loader, never overrides set vars).
- `NotifyQueue`: one daemon thread, bounded queue (drops the oldest), 10 s timeout, failures are printed with tokens redacted and never stop the loop. It prints `notified <channel> in N.Ns` per send.
- `trinetra/alerts.py` `Dispatcher` is the single path for snapshot, log row and push. The detector cooldowns live there (no longer in `AlertSink`): one snapshot/log row per module per `alerts.cooldown_seconds` (10 s), and one push per module per `notify.cooldown_s` (60 s). They use stream time for video files. Alerts are dispatched with the raw boxes, before tracking. Each snapshot is JPEG-encoded once; it is re-encoded at ≤1280 px only when larger.
- CLI: `--notify`, `--no-log`; `--save-alerts` writes `alerts/events.db`. `cli.py events [--since/--until/--type/--limit/--export x.csv|x.json]` and `cli.py events --summary [--day] [--notify]` (daily summary; the README shows schtasks/cron lines).
- Checked on a fire clip against a local fake ntfy server: 4 alerts sent with JPEGs in ≤0.3 s each and logged; `events`, `--export` and `--summary --notify` work. The web site is unchanged.
- Phone test (user, 2026-12-20): webcam Guarded Object events arrived on the phone through ntfy.sh with snapshots, each within 2–5 s.

**Status: done (2026-12-20).**

**Done when:** a webcam test event arrives on your phone within about 5 s, and no secrets are in the repo.
**Then:** `/cust-ship`, `/handoff`, `/clear`

## Phase 8: Portfolio and resume (1 session)
**Start prompt:** `Read docs/ROADMAP.md, docs/metrics.md and NOTES.md. Do Phase 8.`
1. A project page on garvitdubey.me with:
   - a demo GIF and an architecture diagram
   - the metrics table and a known-limitations box
   - links to the live demo and GitHub
2. Resume bullets built **only** from measured numbers in `docs/metrics.md`.
3. Final pass on the README.

As built:
- Portfolio repo `D:\projects\portfolio` (Astro, Workers Builds deploy on merge to `main`), branch `trinetra-phase8`. The TriNetra entry in `src/data/projects.ts` replaces the old college-version text (TFLite, ORB+FLANN, unmeasured claims). The project page gained optional `demo`, `metrics` and `limitations` fields, a "How it works" diagram (`src/components/diagrams/TriNetraDiagram.astro`, HTML so it reflows on phones), "Measured results" tables and a "Known limitations" box. Four trade-offs confirmed by the user (browser-only inference, ONNX everywhere, shared test vectors, knife never alerts).
- `tests/trinetra-metrics.test.ts` (portfolio) checks every table row and every number in the highlights against `../Smart_Surveillence/docs/metrics.md`; it skips when that file isn't next to the repo (Workers Builds).
- `docs/resume.md`: four bullets plus a table mapping each number to its metrics.md section; the portfolio highlights use the same text. The resume PDF is updated by hand.
- `python -m scripts.make_demo <rec.mp4> --out docs/demo.webp [--start --dur --crop x,y,w,h]` turns a screen recording into an animated WebP + poster (Pillow, in requirements-dev).
- README: live demo and project page links, web dev commands, the roadmap list replaced by a pointer to "Later".

## Later (optional)
- Retrain fire/smoke on Kaggle with extra box-labelled, non-D-Fire scenes (indoor, CCTV, night), starting from the current `best.pt`. `python -m scripts.tune_fire` (2026-12-21) showed thresholds can't fix recall: 0.15 gives recall 0.73 but flags 22% of fire-free images; kept 0.4.
- Retrain knife with more box-labelled knife images (recall 0.069 on 29 boxes).
- Video accident and fight detection: temporal model on clips.
- Fall detection with YOLO-pose.
- OpenVINO build for your Intel Iris Xe.
- Multi-camera RTSP.
- Raspberry Pi edge build.
