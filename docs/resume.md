# Resume bullets (TriNetra)

Every number below is copied from [metrics.md](metrics.md) (generated 2026-12-21). If metrics.md is regenerated, recheck these. The same text is used for the highlights on garvitdubey.me/projects/trinetra.

**TriNetra: privacy-first CCTV analytics** · Python, ONNX Runtime (Web), YOLO11n, OpenCV, TypeScript, Cloudflare Workers · [live](https://trinetra.garvitdubey.me) · [code](https://github.com/garvitdby/trinetra)

- Trained YOLO11n weapon and fire/smoke detectors on Kaggle and exported them to FP16 ONNX. They run on CPU in Python (52 ms and 49 ms per image) and entirely in the browser on a static Cloudflare site, so camera frames never leave the device and there is no server to pay for.
- Weapon detector on a 1,660-image held-out test split grouped by source image: gun precision 0.880 and recall 0.762, heavy-weapon AP50 0.893. On the previous YOLOv5s model's own validation images, gun AP50 rose from 0.529 to 0.740 and heavy-weapon from 0.262 to 0.854.
- Cut false alarms with a threshold tuned on the validation split and a 2-of-3 frame vote: 0 false alerts in 7.3 minutes of night-time home CCTV and 0.55 per minute in a kitchen clip. Knife (recall 0.069 on 29 test boxes) is reported but never raises an alert.
- Built a Guarded Object rule engine (interaction, removal, loitering, intrusion) on tracked detections. The Python and TypeScript versions replay the same JSON test vectors. Alerts go to a SQLite event log and, opt-in, to the phone via ntfy or Telegram.

## Numbers used
| Number | metrics.md section |
|---|---|
| 52 ms, 49 ms | CPU latency (weapon, fire-smoke) |
| 1,660 images; gun P 0.880 / R 0.762; heavy-weapon AP50 0.893; knife R 0.069 on 29 boxes | Weapon (box level) |
| gun AP50 0.529 → 0.740; heavy-weapon AP50 0.262 → 0.854 | Old vs new weapon model, `valid/` rows |
| 0 alerts in 7.3 min (`nofire1`); 0.55 / min (`nofire2`) | False alerts on clips with no weapon or fire |

Left out on purpose: phone timings and push latency (measured by hand, not in metrics.md), and fire/smoke recall (0.437), which is a limitation rather than a result.
