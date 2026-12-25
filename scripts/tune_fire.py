"""Pick the fire/smoke alert threshold on data the reported metrics never use.

  python -m scripts.tune_fire              # prints a sweep table and the chosen threshold

No D-Fire validation set is local, so this tunes on the old fire classifier's *train* folders
(`fire`, `smoke` = positive, `default` = negative) plus the accident train/val images as extra
negatives. `scripts/evaluate.py` reports on that classifier's *test* folders and on other clips,
so neither is read here.

Rule, fixed before looking at results (same as scripts/tune_weapon.py): the threshold with the
highest image-level F1, where an image "alerts" if any fire or smoke box clears the threshold.
"""

from pathlib import Path

import cv2
import numpy as np

from scripts.evaluate import IMG_EXTS
from scripts.tune_weapon import best_alert_score
from trinetra.config import ROOT, load_config
from trinetra.detectors.yolo_detectors import FireSmokeDetector

FIRE_TRAIN = ROOT / "modules/fire_smoke_detection/fire_smoke_dataset/img_data/train"
EXTRA_NEG = [
    ROOT / "modules/accident_detection/accident_detection_dataset/train",
    ROOT / "modules/accident_detection/accident_detection_dataset/val",
]
THRESHOLDS = np.round(np.arange(0.15, 0.701, 0.05), 2)


def scores(det, folders, classes):
    out = []
    for d in folders:
        for f in sorted(Path(d).rglob("*")):
            if f.suffix.lower() in IMG_EXTS and (img := cv2.imread(str(f))) is not None:
                out.append(best_alert_score(det, img, classes))
    return out


def main():
    classes = load_config()["fire_smoke"]["classes"]
    det = FireSmokeDetector()
    pos = np.array(scores(det, [FIRE_TRAIN / "fire", FIRE_TRAIN / "smoke"], classes))
    neg_own = scores(det, [FIRE_TRAIN / "default"], classes)
    neg = np.array(neg_own + scores(det, EXTRA_NEG, classes))
    print(
        f"positives {len(pos)}; negatives {len(neg_own)} default + {len(neg) - len(neg_own)} accident"
    )
    print("\n| conf | image P | image R | FPR (default) | FPR (all neg) | image F1 |")
    best = (0.0, None)
    own = np.array(neg_own)
    for t in THRESHOLDS:
        tp, fn, fp = int((pos >= t).sum()), int((pos < t).sum()), int((neg >= t).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        best = max(best, (f1, t))
        print(
            f"| {t:.2f} | {tp / max(1, tp + fp):.3f} | {tp / max(1, tp + fn):.3f} "
            f"| {(own >= t).mean():.3f} | {fp / max(1, len(neg)):.4f} | {f1:.4f} |"
        )
    print(f"\nchosen threshold (max image-level F1): {best[1]:.2f}")


if __name__ == "__main__":
    main()
