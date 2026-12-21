"""Measure every public module through the deployed ONNX pipeline and write docs/metrics.md.

  python -m scripts.evaluate                                    # everything found locally
  python -m scripts.evaluate --limit 50 --clip-seconds 20       # quick smoke run
  python -m scripts.evaluate --dfire PATH                       # + box-level D-Fire test

Box metrics: P and R at the deployed confidence, IoU >= 0.5; AP50 is COCO-style (101-point)
from detections down to conf 0.001. Clip metrics: alert events per minute (10 s cooldown, like
the CLI's `alerts.cooldown_seconds`) on clips with no weapon or fire. Data paths are local; nothing is downloaded.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from trinetra.config import ROOT, load_config, models_dir
from trinetra.detectors import get_detector
from trinetra.detectors.yolo_detectors import WeaponDetector
from trinetra.rules.guarded_object import Vote

FIRE_DATA = ROOT / "modules/fire_smoke_detection/fire_smoke_dataset"
NEG_CLIPS = {  # clip -> modules it is a negative for (checked by eye: no weapon, no fire)
    "modules/fire_smoke_detection/fire_smoke_dataset/video_data/train_videos/nofire1.mp4": (
        "weapon",
        "fire-smoke",
    ),
    "modules/fire_smoke_detection/fire_smoke_dataset/video_data/train_videos/nofire2.mp4": (
        "weapon",
        "fire-smoke",
    ),
    "modules/accident_detection/test_vid.mp4": ("weapon",),  # traffic; has crash dust
}
POS_CLIPS = [
    f"modules/fire_smoke_detection/fire_smoke_dataset/video_data/train_videos/{n}.mp4"
    for n in ("fire1", "fire3", "fire4", "fire and smoke", "smoke1", "smoke2", "newsmoke1")
]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------- box metrics ----------
def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box `a` against boxes `b` (xyxy)."""
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


def match(preds, gts, n_cls: int, thr: float = 0.5):
    """Greedy per-class matching. Returns [(cls, score, is_tp)] and gt counts per class."""
    out, counts = [], np.zeros(n_cls, int)
    for c in range(n_cls):
        g = np.array([b for k, b in gts if k == c], float).reshape(-1, 4)
        counts[c] += len(g)
        used = np.zeros(len(g), bool)
        for s, b in sorted(((s, b) for k, s, b in preds if k == c), key=lambda t: -t[0]):
            tp = False
            if len(g):
                ious = iou(np.array(b, float), g)
                ious[used] = 0
                j = int(ious.argmax())
                if ious[j] >= thr:
                    used[j] = tp = True
            out.append((c, s, tp))
    return out, counts


def ap50(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores)
    tp = np.cumsum(tps[order])
    recall = tp / n_gt
    precision = tp / np.arange(1, len(tp) + 1)
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.flip(np.maximum.accumulate(np.flip(np.concatenate([[1.0], precision, [0.0]]))))
    x = np.linspace(0, 1, 101)
    return float(getattr(np, "trapezoid", np.trapz)(np.interp(x, r, p), x))


def box_eval(det, items, classes, conf):
    """items: [(image_path, [(cls, xyxy), ...])]. Returns per-class and overall rows."""
    n = len(classes)
    rows, counts = [], np.zeros(n, int)
    for img_path, gts in items:
        img = cv2.imread(str(img_path))
        preds = [(classes.index(d.label), d.score, d.box) for d in det.raw(img, conf=0.001)][:300]
        m, c = match(preds, gts, n)
        rows += m
        counts += c
    res = {}
    for k in range(n):
        s = np.array([r[1] for r in rows if r[0] == k])
        t = np.array([r[2] for r in rows if r[0] == k], bool)
        hit = s >= conf
        tp, fp = int(t[hit].sum()), int((~t[hit]).sum())
        res[classes[k]] = {
            "boxes": int(counts[k]),
            "P": tp / (tp + fp) if tp + fp else 0.0,
            "R": tp / counts[k] if counts[k] else 0.0,
            "AP50": ap50(s, t, counts[k]),
        }
    return res


def yolo_labels(img_path: Path, w: int, h: int):
    lbl = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    out = []
    if lbl.exists():
        for line in lbl.read_text().split("\n"):
            v = line.split()
            if len(v) == 5:
                c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
                out.append(
                    (
                        c,
                        (
                            (cx - bw / 2) * w,
                            (cy - bh / 2) * h,
                            (cx + bw / 2) * w,
                            (cy + bh / 2) * h,
                        ),
                    )
                )
    return out


def load_items(paths):
    items = []
    for p in paths:
        h, w = cv2.imread(str(p)).shape[:2]
        items.append((p, yolo_labels(p, w, h)))
    return items


# ---------- image-level and clip metrics ----------
def binary(tp, fp, fn, tn):
    return {
        "n": tp + fp + fn + tn,
        "P": tp / (tp + fp) if tp + fp else 0.0,
        "R": tp / (tp + fn) if tp + fn else 0.0,
        "acc": (tp + tn) / max(1, tp + fp + fn + tn),
        "FPR": fp / (fp + tn) if fp + tn else 0.0,
    }


def image_eval(det, folder: Path, positive: set[str], limit: int | None):
    tp = fp = fn = tn = 0
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = sorted(f for f in sub.iterdir() if f.suffix.lower() in IMG_EXTS)[:limit]
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            alert, pos = det.predict(img).alert, sub.name in positive
            tp += alert and pos
            fp += alert and not pos
            fn += pos and not alert
            tn += not alert and not pos
    return binary(tp, fp, fn, tn)


def clip_eval(det, path: Path, fps: float, cooldown: float, limit_s: float | None):
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(src_fps / fps))
    frame_no = sampled = alerts = events = 0
    last = -1e9
    vote = Vote(*det.cfg["vote"]) if det.cfg.get("vote") else None  # same debounce as the CLI
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = frame_no / src_fps
        if limit_s and ts > limit_s:
            break
        if frame_no % step == 0:
            sampled += 1
            alert = det.predict(frame).alert
            if vote:
                alert = vote.update(alert) and alert
            if alert:
                alerts += 1
                if ts - last >= cooldown:
                    events, last = events + 1, ts
        frame_no += 1
    cap.release()
    minutes = frame_no / src_fps / 60
    return {
        "minutes": minutes,
        "frames": sampled,
        "alert_frames": alerts / max(1, sampled),
        "events": events,
        "per_min": events / max(minutes, 1e-9),
    }


def latency(det, img, runs=20):
    for _ in range(3):
        det.predict(img)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        det.predict(img)
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


# ---------- report ----------
def pct(x):
    return f"{x:.3f}"


def box_table(res):
    lines = ["| Class | Boxes | P | R | AP50 |", "|---|---|---|---|---|"]
    for c, r in res.items():
        lines.append(f"| {c} | {r['boxes']} | {pct(r['P'])} | {pct(r['R'])} | {pct(r['AP50'])} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weapon-data", default=str(ROOT / "weapon-detection-16"))
    ap.add_argument("--weapon-split", default=str(ROOT / "training/splits/weapon_test.txt"))
    ap.add_argument("--dfire", help="D-Fire root with test/images and test/labels")
    ap.add_argument("--clip-fps", type=float, default=2.0, help="frames analysed per second")
    ap.add_argument("--limit", type=int, help="max images per set (smoke run)")
    ap.add_argument("--clip-seconds", type=float, help="analyse only the first N s of each clip")
    ap.add_argument("--out", default=str(ROOT / "docs/metrics.md"))
    args = ap.parse_args()
    smoke = args.limit is not None or args.clip_seconds is not None
    cfg = load_config()
    cooldown = cfg["alerts"]["cooldown_seconds"]
    md = [
        "# TriNetra measured metrics",
        "",
        f"Generated by `scripts/evaluate.py` on {date.today().isoformat()}"
        + (" as a smoke run (`--limit` / `--clip-seconds`), not final" if smoke else "")
        + ". Every number below comes from the deployed ONNX pipeline (`trinetra/`), on CPU.",
        "",
        "Box metrics: precision (P) and recall (R) at the deployed confidence threshold, "
        "IoU ≥ 0.5; AP50 is COCO-style 101-point AP from all detections down to conf 0.001. "
        "Ultralytics reports P/R at the max-F1 threshold, so its numbers differ slightly.",
        "",
    ]

    # Weapon
    wd = Path(args.weapon_data)
    split = Path(args.weapon_split)
    weapon = get_detector("weapon")
    classes = cfg["weapon"]["classes"]
    if wd.exists() and split.exists():
        rel = [r for r in split.read_text().split("\n") if r.strip()]
        items = load_items([wd / r for r in rel][: args.limit])
        print(f"weapon: {len(items)} test images")
        res = box_eval(weapon, items, classes, cfg["weapon"]["confidence"])
        md += [
            "## Weapon (box level)",
            "",
            f"Model `{cfg['weapon']['model']}`, conf {cfg['weapon']['confidence']} "
            "(picked on the validation split and weapon-free images by `scripts/tune_weapon.py`, "
            "never on this test split or the clips below). "
            f"Held-out test split from the training notebook ({len(items)} images, "
            "`training/splits/weapon_test.txt`, grouped by source image). "
            "Knife is experimental: it is reported but never raises an alert.",
            "",
            *box_table(res),
            "",
        ]
        legacy_path = models_dir() / "weapon_yolov5s.onnx"
        groups = {
            src: [it for it, r in zip(items, rel, strict=False) if r.startswith(src + "/")]
            for src in ("valid", "export")
        }
        groups = {k: v for k, v in groups.items() if v}
        if legacy_path.exists() and groups:
            legacy = WeaponDetector({**cfg["weapon"], "model": legacy_path.name})
            rows = []
            for src, group in groups.items():
                print(f"weapon legacy comparison: {src} {len(group)} images")
                new = box_eval(weapon, group, classes, cfg["weapon"]["confidence"])
                old = box_eval(legacy, group, classes, cfg["weapon"]["confidence"])
                rows += [
                    f"| `{src}/` ({len(group)}) | {c} | {new[c]['boxes']} "
                    f"| {pct(old[c]['P'])} | {pct(old[c]['R'])} | {pct(old[c]['AP50'])} "
                    f"| {pct(new[c]['P'])} | {pct(new[c]['R'])} | {pct(new[c]['AP50'])} |"
                    for c in classes
                    if new[c]["boxes"]
                ]
            md += [
                "### Old vs new weapon model, same images",
                "",
                "Test images the old YOLOv5s never trained on, split by Roboflow folder. "
                "`valid/` was the old model's validation set (it picked its best epoch there, "
                "which favours it). `export/` is extra gun images the old model never saw; the "
                "new model trained on other `export/` images, so that row favours the new model.",
                "",
                "| Source (images) | Class | Boxes | Old P | Old R | Old AP50 "
                "| New P | New R | New AP50 |",
                "|---|---|---|---|---|---|---|---|---|",
                *rows,
                "",
            ]
    else:
        print("weapon: dataset or split missing, skipped")

    # Fire / smoke
    fire = get_detector("fire-smoke")
    md += ["## Fire / smoke", ""]
    if args.dfire:
        imgs = sorted(
            p for p in (Path(args.dfire) / "test/images").iterdir() if p.suffix.lower() in IMG_EXTS
        )[: args.limit]
        print(f"fire D-Fire: {len(imgs)} test images")
        res = box_eval(
            fire, load_items(imgs), cfg["fire_smoke"]["classes"], cfg["fire_smoke"]["confidence"]
        )
        md += [f"D-Fire test split, box level ({len(imgs)} images):", "", *box_table(res), ""]
    test_dir = FIRE_DATA / "img_data/test"
    if test_dir.exists():
        print("fire: local image set")
        r = image_eval(fire, test_dir, {"fire", "smoke"}, args.limit)
        md += [
            "Image level on a different source: the old classifier's test set "
            f"({r['n']} images; `fire` and `smoke` folders are positive, `default` is negative). "
            "An image counts as flagged if any box clears the threshold.",
            "",
            "| Images | Precision | Recall | False-positive rate |",
            "|---|---|---|---|",
            f"| {r['n']} | {pct(r['P'])} | {pct(r['R'])} | {pct(r['FPR'])} |",
            "",
        ]
    pos = [ROOT / p for p in POS_CLIPS if (ROOT / p).exists()]
    if pos:
        md += [
            f"Fire and smoke clips (sampled at {args.clip_fps:g} fps): share of frames flagged.",
            "",
            "| Clip | Minutes | Frames flagged |",
            "|---|---|---|",
        ]
        for p in pos:
            print("fire clip:", p.name)
            r = clip_eval(fire, p, args.clip_fps, cooldown, args.clip_seconds)
            md.append(f"| {p.name} | {r['minutes']:.1f} | {r['alert_frames']:.0%} |")
        md.append("")

    # Accident
    acc_dir = ROOT / "modules/accident_detection/accident_detection_dataset/test"
    if acc_dir.exists():
        print("accident: test set")
        r = image_eval(get_detector("accident"), acc_dir, {"Accident"}, args.limit)
        md += [
            "## Accident (experimental)",
            "",
            f"Still-image CNN on its own Kaggle test split ({r['n']} images). Responses carry "
            "`experimental: true`; it has not been tested on real CCTV video.",
            "",
            "| Images | Precision | Recall | Accuracy |",
            "|---|---|---|---|",
            f"| {r['n']} | {pct(r['P'])} | {pct(r['R'])} | {pct(r['acc'])} |",
            "",
        ]

    # False alerts on negative clips
    rows = []
    for clip, mods in NEG_CLIPS.items():
        p = ROOT / clip
        if not p.exists():
            continue
        for m in mods:
            print(f"negative clip {p.name}: {m}")
            r = clip_eval(get_detector(m), p, args.clip_fps, cooldown, args.clip_seconds)
            rows.append(
                f"| {m} | {p.name} | {r['minutes']:.1f} | {r['alert_frames']:.1%} "
                f"| {r['events']} | {r['per_min']:.2f} |"
            )
    if rows:
        md += [
            "## False alerts on clips with no weapon or fire",
            "",
            f"Frames sampled at {args.clip_fps:g} fps; an alert event is an alert frame at "
            f"least {cooldown} s after the previous event (the CLI's alert cooldown, `alerts.cooldown_seconds`). "
            + (
                f"Weapon frames alert only when {wv[0]} of the last {wv[1]} analysed frames hit "
                "(`weapon.vote`, as in the CLI and Live tab). "
                if (wv := cfg["weapon"].get("vote"))
                else ""
            )
            + "`nofire1` is a home CCTV at night, `nofire2` a kitchen with a lit gas stove, "
            "`test_vid` traffic with crash dust.",
            "",
            "| Module | Clip | Minutes | Frames alerting | Alert events | False alerts / min |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
        ]

    # Latency
    img = cv2.imread(str(ROOT / "tests/fixtures/weapon_gun.jpg"))
    md += [
        "## CPU latency",
        "",
        "Median of 20 warm runs on one image, this machine (Intel i7 laptop, CPU only). "
        "Varies several-fold with machine load (a busy machine measured ~5× slower).",
        "",
        "| Module | Model | ms |",
        "|---|---|---|",
    ]
    for m, key in (("weapon", "weapon"), ("fire-smoke", "fire_smoke"), ("accident", "accident")):
        md.append(f"| {m} | `{cfg[key]['model']}` | {latency(get_detector(m), img):.0f} |")
    md.append("")

    # Kaggle numbers, for reference
    kag = []
    for name in ("weapon_yolo11n", "fire_smoke_yolo11n"):
        f = ROOT / "training/results" / name / "metrics.json"
        if f.exists():
            j = json.loads(f.read_text())
            o = j["test_overall"]
            kag.append(
                f"| {name} | {sum(j['split_images'].values())} | {j['split_images']['test']} "
                f"| {o['precision']:.3f} | {o['recall']:.3f} | {o['mAP50']:.3f} | {o['mAP50-95']:.3f} |"
            )
    if kag:
        md += [
            "## Training-time test scores (Ultralytics, PyTorch, from the Kaggle run)",
            "",
            "For reference only; the sections above are the ones measured here.",
            "",
            "| Model | Images | Test images | P | R | mAP50 | mAP50-95 |",
            "|---|---|---|---|---|---|---|",
            *kag,
            "",
        ]

    Path(args.out).write_bytes("\n".join(md).encode("utf-8"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
