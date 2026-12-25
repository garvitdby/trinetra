# TriNetra: Awake. Aware. Always.

CCTV analytics that puts privacy first: weapon and fire/smoke detection (plus an experimental accident classifier) running on **ONNX Runtime** (CPU only, no GPU needed). The runtime has no Torch or TensorFlow.
It is decision support with a human in the loop, not autonomous enforcement.

**Live demo:** [trinetra.garvitdubey.me](https://trinetra.garvitdubey.me) (runs entirely in your browser; frames never leave the device) · **Project page:** [garvitdubey.me/projects/trinetra](https://garvitdubey.me/projects/trinetra/)

<img src="docs/demo.webp" width="320" alt="TriNetra demo on a phone: a zone is drawn around a laptop, a hand takes the laptop, and an interaction event is logged with a snapshot">

## Architecture
```
Browser (web/, Cloudflare Workers Static Assets: trinetra.garvitdubey.me)
  ├─ live webcam → ONNX Runtime Web: weapon, fire/smoke, Guarded Object (frames stay on the device)
  └─ upload → the same in-browser models on one photo (never uploaded)
Local / self-hosted: trinetra/ core: detectors → Prediction → annotate / alerts
  ├─ cli.py: webcam / RTSP / video + ByteTrack + Guarded Object + alert snapshots,
  │          SQLite event log, opt-in ntfy / Telegram push
  └─ api/main.py (Docker): single-image FastAPI
```
| Path | Role |
|---|---|
| `trinetra/` | Inference package: config, ONNX sessions, detectors, tracking, alerts, event log (`events.py`), push (`notify.py`) |
| `trinetra/zones.py`, `trinetra/rules/` | Guarded Object: zones and the event rules (interaction, removed, loitering, intrusion, changed) |
| `api/main.py` | `GET /health`, `GET /modules`, `POST /detect/{weapon,fire-smoke,accident}?annotate=true` (responses carry `experimental`) |
| `cli.py` | Local runner for camera, RTSP, video or image; `cli.py events` lists and exports the log |
| `scripts/` | ONNX export, parity check, face model download, `evaluate.py` (writes `docs/metrics.md`), `publish_models.py` (HF Hub), `make_demo.py` (screen recording → animated WebP) |
| `training/` | Kaggle notebooks for the YOLO11n weapon and fire/smoke detectors, weapon test split |

## Quick start
```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements-dev.txt
python -m scripts.fetch_models --repo GarvItdby/trinetra-models   # runtime models, SHA-256 checked
pytest -q
python -m scripts.evaluate             # measured metrics → docs/metrics.md (local datasets)
uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs
python cli.py --source 0 --module weapon --track --save-alerts
python cli.py --source 0 --guard laptop --zone 0.4,0.5,0.7,0.9 --show --save-alerts   # Guarded Object
python cli.py --source 0 --zones config/zones.yaml --show
```
`fetch_models` also downloads the COCO model for Guarded Object; `python -m scripts.export_onnx coco` rebuilds it from Ultralytics instead.

Web app (`web/`, Preact + Vite + ONNX Runtime Web):
```bash
cd web && npm ci
npm run models     # FP16 models from the pinned HF revision, SHA-256 checked
npm run dev        # http://localhost:5173
npm test && npm run build
```
Docker (self-hosted API): `docker build -t trinetra . && docker run -p 7860:7860 trinetra` (models are downloaded from the Hugging Face Hub at build time)

## Alerts and event log (CLI)
- `--save-alerts` saves one annotated JPEG + JSON per event in `alerts/` and logs it to `alerts/events.db` (SQLite; `--no-log` skips it). Detector alerts are limited to one per module every `alerts.cooldown_seconds` (10 s); Guarded Object events have their own cooldown.
- `--notify` pushes the snapshot plus one line (`REMOVED in desk #3 - 2026-12-20 14:03:11`) to your phone. Sends run on a background thread, so a slow network never stalls the video. Pushes are limited to one per detector module per `notify.cooldown_s` (60 s), so false alerts can't flood the phone (ntfy.sh also limits anonymous senders per day); Guarded Object events keep their own 30 s cooldown. It also works on a single image. It is off unless you configure a channel in env vars or `.env` (copy `.env.example`):
  - **ntfy**: install the ntfy app, subscribe to a topic, set `NTFY_TOPIC` (optional `NTFY_SERVER`, `NTFY_TOKEN`). Anyone who knows a public ntfy.sh topic name can read it, so use a long random name or your own server with a token.
  - **Telegram**: create a bot with @BotFather, message it, set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
- A snapshot leaves the device only when you turn on `--notify`. It then goes to the service you chose.
```bash
python cli.py --source 0 --guard "cell phone" --zone 0.3,0.3,0.7,0.9 --show --save-alerts --notify
python cli.py events                                   # latest 50
python cli.py events --since 2026-12-20 --type removed --export events.csv   # or .json
python cli.py events --summary --notify                # today's counts per type, sent to the phone
```
Daily summary: schedule the last line, e.g. Windows `schtasks /create /sc daily /st 21:00 /tn TriNetraSummary /tr "<repo>\venv\Scripts\python.exe <repo>\cli.py events --summary --notify"`, or cron `0 21 * * * cd <repo> && venv/bin/python cli.py events --summary --notify`.

## Modules and honest metrics
Measured with `scripts/evaluate.py` through the deployed ONNX pipeline; full tables and method in [docs/metrics.md](docs/metrics.md). P and R are at the deployed thresholds (weapon 0.45, picked on the validation split with `scripts/tune_weapon.py`; fire/smoke 0.4), IoU ≥ 0.5.

| Module | Model | Measured | Known failure modes |
|---|---|---|---|
| Weapon | YOLO11n FP16, 120 epochs, 640px | Held-out test (1660 images): gun P 0.880 / R 0.762 / AP50 0.834; heavy-weapon P 0.921 / R 0.817 / AP50 0.893. On the old model's validation images, gun AP50 0.529 → 0.740 | Knife R 0.069 on 29 boxes, so knife is reported but never alerts. On video a weapon alert needs 2 of the last 3 analysed frames, so it fires about 1 s after a weapon appears (not measured: no weapon clips). 0.55 false alerts/min in a kitchen clip (was 2.4 before tuning and the vote): a dark countertop appliance, steel bottles and a pot can read as "gun"; 0 in 7.3 min of night home CCTV. |
| Fire / smoke | YOLO11n FP16, D-Fire, 640px boxes | Old classifier's image set (171 images, other source): P 0.884, R 0.437, false-positive rate 0.060. False alerts/min: 0.00 (home CCTV), 0.37 (kitchen with lit stove) | Misses many fires from sources unlike D-Fire (recall 0.437; 0% of frames flagged in one smoke clip). Box-level D-Fire scores here need `--dfire`. |
| Accident (experimental) | Small CNN, 250px, 2-class | Own Kaggle test split (100 images): P 0.913, R 0.894, accuracy 0.910 | Single still images only, untested on CCTV video. API responses carry `experimental: true`. |
| Guarded Object (CLI and browser) | COCO YOLO11n + ByteTrack (browser: IoU tracker with motion prediction and Hungarian matching) + zone rules | not evaluated yet | A removal behind a person is held until the spot is visible, then reported 3 s later; the zone counts objects per class, so taking one of two is caught. Small items (earbuds) need `mode: change` (CLI only). Video only; the API stays single-image. |
| Faces (local only) | OpenCV Zoo YuNet + SFace | not evaluated | Off unless `ENABLE_FACES=1`. Never deployed publicly. |

Warm CPU latency per image (median, i7 laptop, idle): weapon 52 ms, fire/smoke 49 ms, accident 31 ms; about 5× slower when the machine is busy. The first request after a cold start is slower while the models load.

## Privacy and ethics
- The API keeps uploads in memory only. Nothing is saved or reused for training.
- Face recognition is local-only and opt-in, because it processes biometric data (India DPDP Act 2023; EU AI Act limits on remote biometric ID). Age and gender inference was removed.
- `data/`, `alerts/` (snapshots and `events.db`), `.env` and all model weights are git-ignored. Notification credentials come only from env vars.

## Datasets (all free, no API key needed)
| Use | Dataset | Get it |
|---|---|---|
| Weapon | Roboflow weapon-detection v16, 3 classes | Download the YOLO-format zip in a browser from the Roboflow Universe page linked below |
| Fire / smoke | D-Fire, about 21k images with boxes | github.com/gaiasd/DFireDataset (trained from the Kaggle copy by sayedgamal99) |
| Accident | Kaggle accident-detection still images | Kaggle (free account) |
| People / zones | COCO-pretrained YOLO weights | Bundled with Ultralytics |

## Credits and licences
- This project: [AGPL-3.0](LICENSE), because it builds on Ultralytics YOLO (AGPL-3.0).
- Weapon dataset: [Roboflow weapon-detection v16](https://universe.roboflow.com/yolov7test-u13vc/weapon-detection-m7qso/dataset/16) (CC BY 4.0).
- Fire/smoke dataset: D-Fire, P. V. A. B. de Venâncio et al., "An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices", *Neural Computing and Applications*, 2022 ([CC0 1.0](https://github.com/gaiasd/DFireDataset); `PublicDataset*` images keep their providers' terms). Kaggle copy: `sayedgamal99/smoke-fire-detection-yolo`.
- YOLOv5 and YOLO11 by Ultralytics (AGPL-3.0). A hosted service built on it should keep its source public.
- YuNet / SFace: [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache-2.0).

## Roadmap
Done: in-browser site on Cloudflare (no server), Guarded Object rules, retrained YOLO11n models with an evaluation harness, phone alerts and an event log. Next (see "Later" in [docs/ROADMAP.md](docs/ROADMAP.md)): retrain fire/smoke on more varied scenes, more knife data, temporal models (video accident, fight and fall detection), and an OpenVINO build.
