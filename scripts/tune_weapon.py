"""Pick the weapon alert threshold on data the reported metrics never use.

  python -m scripts.tune_weapon            # prints a sweep table and the chosen threshold

Positives: the notebook's validation split (`training/splits/weapon_val.txt`), never used by
`scripts/evaluate.py`. Negatives (no weapon, checked by eye): the fire classifier's train images,
the accident train/val images and fire/smoke clips that evaluate.py doesn't use. The clips behind
the reported false-alert rate (evaluate.py `NEG_CLIPS`) are never read here.

Rule, fixed before looking at results: the threshold with the highest image-level F1, where an
image or frame "alerts" if any gun or heavy-weapon box clears the threshold.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from scripts.evaluate import IMG_EXTS, NEG_CLIPS, load_items, match
from trinetra.config import ROOT, load_config
from trinetra.detectors.yolo_detectors import WeaponDetector

NEG_IMG_DIRS = [
    "modules/fire_smoke_detection/fire_smoke_dataset/img_data/train",
    "modules/accident_detection/accident_detection_dataset/train",
    "modules/accident_detection/accident_detection_dataset/val",
]
TUNE_CLIPS = [
    f"modules/fire_smoke_detection/fire_smoke_dataset/video_data/{n}.mp4"
    for n in (
        "train_videos/fire2",
        "train_videos/newsmoke2",
        "train_videos/smoke5",
        "test_videos/test1",
        "test_videos/test2",
        "test_videos/test3",
    )
]
THRESHOLDS = np.round(np.arange(0.30, 0.851, 0.05), 2)


def best_alert_score(det, img, alerting):
    return max((d.score for d in det.raw(img, conf=0.05) if d.label in alerting), default=0.0)


def clip_frames(path: Path, fps: float):
    cap = cv2.VideoCapture(str(path))
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25) / fps))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield frame
        i += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weapon-data", default=str(ROOT / "weapon-detection-16"))
    ap.add_argument("--split", default=str(ROOT / "training/splits/weapon_val.txt"))
    ap.add_argument("--clip-fps", type=float, default=2.0)
    args = ap.parse_args()

    assert not {str(ROOT / c) for c in NEG_CLIPS} & {str(ROOT / c) for c in TUNE_CLIPS}
    cfg = load_config()["weapon"]
    classes = cfg["classes"]
    alerting = [c for c in classes if c not in cfg.get("experimental_classes", ())]
    det = WeaponDetector()

    # Positives: box rows for P/R, best alerting score per image for image-level metrics
    rel = [r for r in Path(args.split).read_text().split("\n") if r.strip()]
    items = load_items([Path(args.weapon_data) / r for r in rel])
    rows, counts, pos_scores, bg_scores = [], np.zeros(len(classes), int), [], []
    for n, (p, gts) in enumerate(items, 1):
        dets = det.raw(cv2.imread(str(p)), conf=0.001)
        preds = [(classes.index(d.label), d.score, d.box) for d in dets][:300]
        m, c = match(preds, gts, len(classes))
        rows += m
        counts += c
        best = max((d.score for d in dets if d.label in alerting), default=0.0)
        has_weapon = any(classes[k] in alerting for k, _ in gts)
        (pos_scores if has_weapon else bg_scores).append(best)
        if n % 200 == 0:
            print(f"val {n}/{len(items)}")

    # Negatives
    neg_scores = []
    for d in NEG_IMG_DIRS:
        for f in sorted(Path(ROOT / d).rglob("*")):
            if f.suffix.lower() in IMG_EXTS and (img := cv2.imread(str(f))) is not None:
                neg_scores.append(best_alert_score(det, img, alerting))
    n_img = len(neg_scores)
    for c in TUNE_CLIPS:
        if (ROOT / c).exists():
            neg_scores += [
                best_alert_score(det, f, alerting) for f in clip_frames(ROOT / c, args.clip_fps)
            ]
    print(
        f"positives {len(pos_scores)} val images; negatives {len(bg_scores)} val background, "
        f"{n_img} images, {len(neg_scores) - n_img} clip frames"
    )

    pos, neg = np.array(pos_scores), np.array(bg_scores + neg_scores)
    print(
        "\n| conf | "
        + " | ".join(f"{c} P | {c} R" for c in alerting)
        + " | image R | image FPR | image F1 |"
    )
    best = (0.0, None)
    for t in THRESHOLDS:
        cells = []
        for c in alerting:
            k = classes.index(c)
            s = np.array([r[1] for r in rows if r[0] == k])
            tp_flags = np.array([r[2] for r in rows if r[0] == k], bool)
            hit = s >= t
            tp, fp = int(tp_flags[hit].sum()), int((~tp_flags[hit]).sum())
            cells.append(f"{tp / max(1, tp + fp):.3f} | {tp / max(1, counts[k]):.3f}")
        tp, fn, fp = int((pos >= t).sum()), int((pos < t).sum()), int((neg >= t).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        best = max(best, (f1, t))
        print(
            f"| {t:.2f} | "
            + " | ".join(cells)
            + f" | {tp / max(1, tp + fn):.3f} | {fp / max(1, len(neg)):.4f} | {f1:.4f} |"
        )
    print(f"\nchosen threshold (max image-level F1): {best[1]:.2f}")


if __name__ == "__main__":
    main()
