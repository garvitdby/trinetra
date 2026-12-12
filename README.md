# TriNetra: Awake. Aware. Always.

CCTV analytics that puts privacy first: weapon, fire/smoke and accident detection running on **ONNX Runtime** (CPU only, no GPU needed). The runtime has no Torch or TensorFlow.
It is decision support with a human in the loop, not autonomous enforcement.

## Architecture
```
Browser (Phase 2, Cloudflare Workers Static Assets: trinetra.garvitdubey.me)
  ├─ live webcam → ONNX Runtime Web (frames stay on the device)
  └─ upload → FastAPI on Hugging Face Space (in-memory, never stored)
                 └─ trinetra/ core: detectors → Prediction → annotate / alerts
Local (cli.py): webcam / RTSP / video → same core + ByteTrack + alert snapshots
```
| Path | Role |
|---|---|
| `trinetra/` | Inference package: config, ONNX sessions, detectors, tracking, alerts |
| `trinetra/zones.py`, `trinetra/rules/` | Guarded Object: zones and the event rules (interaction, removed, loitering, intrusion, changed) |
| `api/main.py` | `GET /health`, `GET /modules`, `POST /detect/{weapon,fire-smoke,accident}?annotate=true` |
| `cli.py` | Local runner for camera, RTSP, video or image |
| `scripts/` | One-time ONNX export, parity check, face model download, dataset download |

## Quick start
```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/export_onnx.py          # legacy .pt/.h5/.tflite → models/onnx/*.onnx
python scripts/check_parity.py         # ONNX vs original, max |diff| < 1e-3
pytest -q
uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs
python cli.py --source 0 --module weapon --track --save-alerts
python scripts/export_onnx.py coco     # YOLO11n COCO for Guarded Object
python cli.py --source 0 --guard laptop --zone 0.4,0.5,0.7,0.9 --show --save-alerts
python cli.py --source 0 --zones config/zones.yaml --show
```
Docker / HF Space: `docker build -t trinetra . && docker run -p 7860:7860 trinetra`

## Modules and honest metrics
| Module | Model | Measured | Known failure modes |
|---|---|---|---|
| Weapon | YOLOv5s fine-tuned, 10 epochs, 640px | val **mAP@0.5 = 0.53**, precision 0.90, **recall 0.47** | Misses about half the weapons. Low-confidence false positives on CCTV (hands, phones). |
| Fire / smoke | VGG16 + GAP head, 3-class whole-frame classifier | no held-out metric recorded | Labels black or dark frames "Fire" and calls some ordinary CCTV scenes "Smoke". Doesn't localize. |
| Accident | Small CNN, 250px, 2-class | val accuracy 0.93 on a small Kaggle still-image set | Single frame only. Untested on real traffic video. |
| Guarded Object (local CLI) | COCO YOLO11n + ByteTrack + zone rules | not evaluated yet | Hidden objects look "removed". Small items (earbuds) need `mode: change`. Video only; the API stays single-image. |
| Faces (local only) | OpenCV Zoo YuNet + SFace | not evaluated | Off unless `ENABLE_FACES=1`. Never deployed publicly. |

Warm CPU latency per image on an i7 laptop: accident ≈ 60 ms, weapon ≈ 90 ms, fire/smoke ≈ 130 ms. The first request after a cold start takes about 1 s while the models load. Expect slower numbers on the free 2-vCPU Space.

## Privacy and ethics
- The API keeps uploads in memory only. Nothing is saved or reused for training.
- Face recognition is local-only and opt-in, because it processes biometric data (India DPDP Act 2023; EU AI Act limits on remote biometric ID). Age and gender inference was removed.
- `data/`, `alerts/` and all model weights are git-ignored.

## Datasets (all free, no API key needed)
| Use | Dataset | Get it |
|---|---|---|
| Weapon | Roboflow weapon-detection v16, 3 classes | Download the YOLO-format zip in a browser from the Roboflow Universe page linked below |
| Fire / smoke (planned detector) | D-Fire, about 21k images with boxes | github.com/gaiasd/DFireDataset |
| Accident | Kaggle accident-detection still images | Kaggle (free account) |
| People / zones | COCO-pretrained YOLO weights | Bundled with Ultralytics |

## Credits and licences
- Weapon dataset: [Roboflow weapon-detection v16](https://universe.roboflow.com/yolov7test-u13vc/weapon-detection-m7qso/dataset/16) (CC BY 4.0).
- YOLOv5 and YOLO11 by Ultralytics (AGPL-3.0). A hosted service built on it should keep its source public.
- YuNet / SFace: [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache-2.0).

## Roadmap
1. Static frontend with in-browser live detection; deploy to HF Space and Cloudflare.
2. Retrain the weapon detector as YOLO11n on a free Kaggle GPU (target mAP@0.5 ≥ 0.75). Train a fire/smoke detector on D-Fire. INT8 quantization.
3. Event engine: Telegram/ntfy alerts and an event log. (Zone rules for intrusion, loitering and object removal are done.)
4. Temporal models (video accident and fight detection, fall detection with pose) and OpenVINO edge builds.
