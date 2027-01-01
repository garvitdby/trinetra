"""Fingerprint every local fire/smoke image and clip used for tuning or evaluation.

  python -m scripts.fire_holdout

Writes training/splits/fire_holdout.txt: one 64-bit dHash (hex) per line, no image data. The Kaggle
notebook drops extra training images that nearly match one of these, so our scores stay honest.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.evaluate import FIRE_DATA, IMG_EXTS, NEG_CLIPS, POS_CLIPS
from trinetra.config import ROOT

OUT = ROOT / "training/splits/fire_holdout.txt"


def dhash(bgr: np.ndarray) -> int:
    """Same function as in the notebook (training/build_notebooks.py, F_EXTRA)."""
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(g[:, 1:] > g[:, :-1]).tobytes(), "big")


def clip_hashes(path) -> set[int]:
    """One frame per second."""
    cap = cv2.VideoCapture(str(path))
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) or 25))
    out, i = set(), 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                out.add(dhash(frame))
        i += 1
    cap.release()
    return out


def main():
    images = [f for f in (FIRE_DATA / "img_data").rglob("*") if f.suffix.lower() in IMG_EXTS]
    clips = [ROOT / c for c in (*POS_CLIPS, *NEG_CLIPS)]
    missing = [str(c) for c in clips if not c.exists()]
    if missing or not images:
        raise SystemExit(f"missing evaluation data: {missing or FIRE_DATA / 'img_data'}")
    hashes = {dhash(img) for f in images if (img := cv2.imread(str(f))) is not None}
    n_img = len(hashes)
    with ThreadPoolExecutor(4) as pool:
        for h in pool.map(clip_hashes, clips):
            hashes |= h
    OUT.write_bytes("".join(f"{h:016x}\n" for h in sorted(hashes)).encode())
    print(f"{OUT}: {len(hashes)} hashes ({n_img} from {len(images)} images, {len(clips)} clips)")


if __name__ == "__main__":
    main()
