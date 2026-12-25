"""Builds the Kaggle notebooks in training/ from shared cells. Edit this file, not the .ipynb.

Usage: python training/build_notebooks.py   (tests/test_notebooks.py checks they are in sync)
"""

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
HOLDOUT = " ".join((OUT_DIR / "splits/fire_holdout.txt").read_text().split())


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": s.strip("\n"),
    }


def notebook(cells):
    return {
        "cells": [{**c, "source": c["source"].splitlines(keepends=True)} for c in cells],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP_MD = """
## Kaggle setup (once)
1. **Datasets → New dataset**: upload {upload}. Keep it **private**.
2. **New notebook → File → Import notebook**: pick this `.ipynb`.
3. Right panel:
   - **Add input**: your dataset.
   - **Accelerator**: *GPU T4 x2* (the notebook uses one GPU).
   - **Internet**: on (Session options). It downloads `ultralytics` and the `yolo11n.pt` start weights. Kaggle asks for phone verification once. An imported notebook starts with Internet **off**: the first cell stops with an error if it is still off.
4. **Save Version → Save & Run All (Commit)**. It runs in the background (about {hours} h, under Kaggle's 12 h limit), so you can close the tab.
5. When it finishes, open the version's **Output** tab and download `{name}.zip`. It holds:
   - `{name}.onnx` (FP32) and `{name}_fp16.onnx` (FP16 weights, float32 input and output, so it drops into `trinetra/yolo.py` unchanged)
   - `best.pt`, `last.pt`, `results.csv`, `metrics.json` and the PR-curve and confusion-matrix plots
6. Put the two `.onnx` files in `models/onnx/` and the rest in `training/results/{name}/` (git-ignored). Phase 5 wires the model in and copies the numbers into `docs/metrics.md`.

Training stops itself after the last epoch that fits in `TIME_LIMIT_H` (11 h), leaving time for evaluation and export.
**If a run is killed anyway**, attach the cut-off version's output as an input, set `RESUME` below to its `last.pt` path, and run again.

**If training finished but a later cell failed**, attach that version's output as an input, set `FINISHED_RUN` below to its `runs/{name}` folder, and run again: it skips training (minutes, not hours).
**Local smoke test** (CPU, a minute or two): `TRINETRA_SMOKE=1 TRINETRA_DATA=<dataset folder> TRINETRA_WORK=<scratch folder>`. It uses 1 epoch, a small image size and every 40th image.
"""

INSTALL = """
import os
import socket

if os.environ.get("TRINETRA_SMOKE") != "1":
    try:
        socket.create_connection(("pypi.org", 443), timeout=5).close()
    except OSError as e:
        raise RuntimeError(
            "Kaggle Internet is off: right panel → Session options → Internet → On "
            "(needs a phone-verified account), then Save & Run All again."
        ) from e

%pip install -q "ultralytics==8.3.127" onnx onnxruntime
import ultralytics  # stop here if the install failed

print("ultralytics", ultralytics.__version__)
"""

CONFIG = """
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import yaml

T0 = time.time()  # the time limit counts from here, so downloads and preparation are included
SMOKE = os.environ.get("TRINETRA_SMOKE") == "1"  # tiny CPU run to check the pipeline
INPUT = Path(os.environ.get("TRINETRA_DATA", "/kaggle/input"))
WORK = Path(os.environ.get("TRINETRA_WORK", "/kaggle/working"))
NAME = "{name}"
RESUME = ""  # e.g. "/kaggle/input/<earlier-version-output>/{name}/last.pt"
FINISHED_RUN = ""  # skip training: e.g. "/kaggle/input/<earlier-version-output>/runs/{name}"

EPOCHS = 1 if SMOKE else {epochs}
IMGSZ = 160 if SMOKE else 640  # training size; the ONNX export is always 640
BATCH = 8 if SMOKE else 32
DEVICE = "cpu" if SMOKE else 0
TIME_LIMIT_H = 11.0  # Kaggle kills sessions at 12 h; evaluation and export need about 15 min
EXPORT_SIZE = 640
IMG_EXT = {{".jpg", ".jpeg", ".png", ".bmp", ".webp"}}
START = "yolo11n.pt"  # COCO-pretrained start weights
WORK.mkdir(parents=True, exist_ok=True)


def label_of(img: Path) -> Path:
    # Same rule as ultralytics: the last "images" folder in the path becomes "labels".
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1 : -1], f"{{img.stem}}.txt")


def class_ids(img: Path) -> list[int]:
    lf = label_of(img)
    if not lf.exists():
        return []
    return [int(line.split()[0]) for line in lf.read_text().splitlines() if line.strip()]


def images_in(folder: Path) -> list[Path]:
    # Roboflow layout <root>/train/images, or YOLOv8 layout <root>/images/train
    for d in (folder / "images", folder.parent / "images" / folder.name):
        if d.is_dir():
            return sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXT)
    return []


def bucket(key: str) -> int:
    \"\"\"Stable 0-99 bucket so the split is identical on every run and machine.\"\"\"
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
"""

WRITE_SPLITS = """
SPLITS = WORK / "splits"
SPLITS.mkdir(parents=True, exist_ok=True)
box_counts = {}
for s, items in splits.items():
    if SMOKE:
        items = splits[s] = items[::40]
    (SPLITS / f"{s}.txt").write_text("\\n".join(str(p) for p in items) + "\\n")
    counts = Counter(c for p in items for c in class_ids(p))
    assert set(counts) <= set(range(len(CLASSES))), f"unexpected class ids {set(counts)}"
    empty = sum(not class_ids(p) for p in items)
    box_counts[s] = {c: counts[i] for i, c in enumerate(CLASSES)}
    boxes = "  ".join(f"{c}={n}" for c, n in box_counts[s].items())
    print(f"{s:5} {len(items):6} images ({empty} background)  boxes: {boxes}")

DATA = SPLITS / "data.yaml"
DATA.write_text(
    yaml.safe_dump(
        {
            "path": str(SPLITS),
            "train": "train.txt",
            "val": "val.txt",
            "test": "test.txt",
            "names": dict(enumerate(CLASSES)),
        }
    )
)
"""

LABEL_CHECK = """
# Eyeball check that the class names match the boxes (e.g. smoke vs fire).
import cv2
import numpy as np

tiles = []
labelled = [p for p in splits["train"] if class_ids(p)]
for p in labelled[:: max(1, len(labelled) // 6)][:6]:
    img = cv2.imread(str(p))
    if img is None:
        continue
    img = cv2.resize(img, (320, 320))
    for line in label_of(p).read_text().splitlines():
        c, x, y, w, h = map(float, line.split()[:5])
        x1, y1, x2, y2 = (np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2]) * 320).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(img, CLASSES[int(c)], (x1, max(12, y1 - 3)), 0, 0.5, (0, 255, 255), 1)
    tiles.append(img)
if tiles:
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(WORK / "label_check.jpg"), grid)
    try:
        from IPython.display import Image, display

        display(Image(str(WORK / "label_check.jpg")))
    except ImportError:
        pass
"""

TRAIN = """
from ultralytics import YOLO

run_dir = WORK / "runs" / NAME
weights = run_dir / "weights"
t0 = time.time()
time_stop = {"stopped_early": False}


def stop_before_limit(trainer):
    \"\"\"End training cleanly if one more epoch would pass TIME_LIMIT_H (ultralytics' own
    `time=` argument stretches the epoch count to fill the budget instead).\"\"\"
    elapsed = time.time() - t0
    per_epoch = elapsed / max(1, trainer.epoch + 1 - trainer.start_epoch)
    if not trainer.stop and time.time() - T0 + per_epoch > TIME_LIMIT_H * 3600:
        trainer.stop = time_stop["stopped_early"] = True
        print(f"Time limit: stopping after epoch {trainer.epoch + 1} ({elapsed / 3600:.1f} h)")


if FINISHED_RUN:  # training finished in an earlier version; only evaluate and export
    shutil.copytree(FINISHED_RUN, run_dir, dirs_exist_ok=True)
    time_stop["stopped_early"] = None  # unknown
elif RESUME:  # continue a killed Kaggle run from its saved last.pt
    weights.mkdir(parents=True, exist_ok=True)
    shutil.copy(RESUME, weights / "last.pt")
    if (Path(RESUME).parent / "best.pt").exists():
        shutil.copy(Path(RESUME).parent / "best.pt", weights / "best.pt")
    trainer_model = YOLO(weights / "last.pt")
    trainer_model.add_callback("on_fit_epoch_end", stop_before_limit)
    trainer_model.train(resume=True)
else:
    trainer_model = YOLO(START)
    trainer_model.add_callback("on_fit_epoch_end", stop_before_limit)
    trainer_model.train(
        data=str(DATA),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=4,
        patience=30,
        cos_lr=True,
        close_mosaic=10,
{augment}        seed=0,
        project=str(WORK / "runs"),
        name=NAME,
        exist_ok=True,
        plots=True,
    )
best = weights / "best.pt" if (weights / "best.pt").exists() else weights / "last.pt"
print("trained weights:", best)
"""

EVAL = """
# Held-out test split, standard COCO-style mAP (conf=0.001). Precision and recall are at the
# max-F1 confidence; the alert threshold is picked in Phase 5 (scripts/evaluate.py).
model = YOLO(best)
m = model.val(
    data=str(DATA),
    split="test",
    imgsz=IMGSZ,
    batch=BATCH,
    device=DEVICE,
    conf=0.001,
    iou=0.6,
    plots=True,
    project=str(WORK / "runs"),
    name=f"{NAME}_test",
    exist_ok=True,
)
keys = ["precision", "recall", "mAP50", "mAP50-95"]
overall = {k: round(float(v), 4) for k, v in zip(keys, m.box.mean_results())}
per_class = {}
for j, c in enumerate(m.box.ap_class_index):
    per_class[CLASSES[int(c)]] = {k: round(float(v), 4) for k, v in zip(keys, m.box.class_result(j))}
    per_class[CLASSES[int(c)]]["test_boxes"] = box_counts["test"][CLASSES[int(c)]]

print(f"{'class':14}" + "".join(f"{k:>11}" for k in keys) + f"{'boxes':>8}")
for c, r in {"all": overall, **per_class}.items():
    boxes = r.get("test_boxes", sum(box_counts["test"].values()))
    print(f"{c:14}" + "".join(f"{r[k]:11.3f}" for k in keys) + f"{boxes:8d}")
"""

FIRE_EXTRA = """
# False alarms on scenes with no fire or smoke: the old classifier called black frames "Fire".
background = [p for p in splits["test"] if not class_ids(p)]
# Ultralytics runs a list source as ONE batch (OOM on thousands of images), so feed chunks.
flagged = sum(
    len(r.boxes) > 0
    for i in range(0, len(background), 32)
    for r in model.predict(background[i : i + 32], conf=0.4, imgsz=IMGSZ, device=DEVICE, verbose=False)
)
synthetic = {
    "black": np.zeros((480, 640, 3), np.uint8),
    "grey": np.full((480, 640, 3), 114, np.uint8),
    "white": np.full((480, 640, 3), 255, np.uint8),
}
synthetic_hits = {
    k: len(model.predict(v, conf=0.4, imgsz=IMGSZ, device=DEVICE, verbose=False)[0].boxes)
    for k, v in synthetic.items()
}
extra_metrics = {
    "extra_data": extra_info,
    "background_test_images": len(background),
    "background_flagged_at_conf_0.4": flagged,
    "background_false_alarm_rate": round(flagged / max(1, len(background)), 4),
    "synthetic_frame_detections_at_conf_0.4": synthetic_hits,
}
print(json.dumps(extra_metrics, indent=2))
"""

NO_EXTRA = """
extra_metrics = {}
"""

EXPORT = """
import functools
import inspect

import onnx
import onnxruntime as ort
import torch
from onnxruntime.transformers.float16 import convert_float_to_float16

# torch>=2.9 defaults to the dynamo exporter (needs onnxscript); ultralytics 8.3.127 expects the classic one.
if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    torch.onnx.export = functools.partial(torch.onnx.export, dynamo=False)

OUT = WORK / NAME
OUT.mkdir(exist_ok=True)
onnx_tmp = YOLO(best).export(format="onnx", imgsz=EXPORT_SIZE, opset=17, simplify=False, dynamic=False)
fp32 = OUT / f"{NAME}.onnx"
fp16 = OUT / f"{NAME}_fp16.onnx"
shutil.move(onnx_tmp, fp32)
onnx.save(convert_float_to_float16(onnx.load(fp32), keep_io_types=True), fp16)
for f in (fp32, fp16):
    print(f"{f.name}: {f.stat().st_size / 2**20:.1f} MiB")
"""

PARITY = """
# Same pre/post-processing as trinetra/yolo.py, so this checks the file TriNetra will load.
def letterbox(img, size):
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py : py + nh, px : px + nw] = cv2.resize(img, (nw, nh))
    x = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
    return x


def raw(sess, x):
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].T
    assert out.shape[1] == 4 + len(CLASSES), out.shape
    return out


def count(out, conf=0.4, iou=0.45):
    cls = out[:, 4:].argmax(1)
    score = out[np.arange(len(out)), 4 + cls]
    keep = score >= conf
    b, s, c = out[keep, :4], score[keep], cls[keep]
    xywh = np.c_[b[:, :2] - b[:, 2:] / 2 + c[:, None] * 10000, b[:, 2:]]
    return len(cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), conf, iou))


s32, s16 = (ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]) for f in (fp32, fp16))
sample = [p for p in splits["test"] if class_ids(p)][:20] or splits["test"][:20]
score_diff = box_diff = 0.0
fp16_same = pt_same = 0
for p in sample:
    img = cv2.imread(str(p))
    o32, o16 = raw(s32, letterbox(img, EXPORT_SIZE)), raw(s16, letterbox(img, EXPORT_SIZE))
    score_diff = max(score_diff, float(np.abs(o32[:, 4:] - o16[:, 4:]).max()))
    shown = o32[:, 4:].max(1) >= 0.4  # boxes that would be reported, not low-score noise
    if shown.any():
        box_diff = max(box_diff, float(np.abs(o32[shown, :4] - o16[shown, :4]).max()))
    fp16_same += count(o16) == count(o32)
    # Guide only: PyTorch pads to a multiple of 32, ONNX to a 640 square, so small gaps are normal.
    pt = model.predict(img, conf=0.4, iou=0.45, imgsz=EXPORT_SIZE, device=DEVICE, verbose=False)
    pt_same += count(o32) == len(pt[0].boxes)

n = len(sample)
onnx_parity = {
    "images": n,
    "fp16_vs_fp32_max_score_diff": round(score_diff, 4),
    "fp16_vs_fp32_max_box_diff_px": round(box_diff, 2),
    "fp16_vs_fp32_same_count": f"{fp16_same}/{n}",
    "fp32_vs_pytorch_same_count (guide only)": f"{pt_same}/{n}",
}
print(json.dumps(onnx_parity, indent=2))
if score_diff >= 0.05:  # warn only: an assert here would lose the run's packaged output
    print("WARNING: FP16 scores drift from FP32 by >= 0.05; use the FP32 model")
"""

PACKAGE = """
run_dir = WORK / "runs" / NAME
for f in ["weights/best.pt", "weights/last.pt", "results.csv", "results.png", "args.yaml"]:
    if (run_dir / f).exists():
        shutil.copy(run_dir / f, OUT / Path(f).name)
test_dir = WORK / "runs" / f"{NAME}_test"
for f in test_dir.glob("*.png"):
    shutil.copy(f, OUT / f"test_{f.name}")
if (WORK / "label_check.jpg").exists():
    shutil.copy(WORK / "label_check.jpg", OUT)

epochs_run = max(0, len((run_dir / "results.csv").read_text().strip().splitlines()) - 1)
metrics = {
    "model": NAME,
    "base": "yolo11n.pt (COCO-pretrained)" if START == "yolo11n.pt" else str(START),
    "dataset": DATASET_NOTE,
    "classes": CLASSES,
    "train_imgsz": IMGSZ,
    "export_imgsz": EXPORT_SIZE,
    "epochs_run": epochs_run,
    "stopped_at_time_limit": time_stop["stopped_early"],
    "caveats": CAVEATS,
    "split_images": {s: len(v) for s, v in splits.items()},
    "split_boxes": box_counts,
    "test_overall": overall,
    "test_per_class": per_class,
    **extra_metrics,
    "onnx_parity": onnx_parity,
    "onnx_mib": {f.name: round(f.stat().st_size / 2**20, 2) for f in (fp32, fp16)},
    "smoke_test": SMOKE,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
shutil.make_archive(str(WORK / NAME), "zip", WORK, NAME)
print(json.dumps(metrics, indent=2))
print("download:", WORK / f"{NAME}.zip")
"""

# ---------------------------------------------------------------- weapon
W_SPLIT = """
# Pool every split the Roboflow export has, then re-split 80/10/10 by source image.
# Why: the export has no test split, train holds only 13 knife boxes (valid has 224),
# and Roboflow's augmented copies (name.rf.<hash>.jpg) of one photo must stay in one split.
# Only a data.yaml next to train/images counts: an attached earlier run has its own splits/data.yaml.
# The dataset is picked by its class names, so a stray extra input can't be chosen by mistake.
CLASSES = ["gun", "heavy-weapon", "knife"]
yamls = sorted(
    y
    for y in INPUT.rglob("data.yaml")
    if (y.parent / "train" / "images").is_dir() and list(yaml.safe_load(y.read_text())["names"]) == CLASSES
)
assert yamls, f"No data.yaml with names {CLASSES} next to train/images under {INPUT}: add the weapon dataset as an input"
SRC = yamls[0].parent
DATASET_NOTE = "Roboflow Universe weapon-detection-m7qso v16 (CC BY 4.0), pooled and re-split 80/10/10"
CAVEATS = [
    "Splits group Roboflow augmentations by source filename; near-identical video frames saved "
    "under different names can still cross splits, so test scores may be optimistic.",
    "knife has few boxes (about 186 train / 22 val / 29 test); its numbers are not reliable.",
]


def source_of(img: Path) -> str:
    return img.name.split(".rf.")[0]


pool = [p for d in ("train", "valid", "test", "export") for p in images_in(SRC / d)]
splits = {"train": [], "val": [], "test": []}
for p in pool:
    b = bucket(source_of(p))
    splits["test" if b < 10 else "val" if b < 20 else "train"].append(p)
print("source folder:", SRC)
"""

weapon = notebook(
    [
        md(
            """
# TriNetra: weapon detector (YOLO11n)
Fine-tunes COCO-pretrained YOLO11n on the weapon dataset (`gun`, `heavy-weapon`, `knife`). It replaces `weapon_yolov5s.onnx`, which has recall 0.47 and mAP@0.5 0.53.
The output layout is `(1, 7, 8400)`, which `trinetra/yolo.py` already decodes.
"""
        ),
        md(
            SETUP_MD.format(
                upload="the local `weapon-detection-16/` folder (zip it first; `data.yaml` must be inside)",
                hours="5–7",
                name="weapon_yolo11n",
            )
        ),
        code(INSTALL),
        code(CONFIG.format(name="weapon_yolo11n", epochs=120)),
        code(W_SPLIT),
        code(WRITE_SPLITS),
        code(LABEL_CHECK),
        code(
            TRAIN.replace(
                "{augment}", "        degrees=5.0,\n        mixup=0.1,\n        fliplr=0.5,\n"
            )
        ),
        code(EVAL),
        code(NO_EXTRA),
        code(EXPORT),
        code(PARITY),
        code(PACKAGE),
    ]
)

# ---------------------------------------------------------------- fire / smoke
F_SPLIT = """
# D-Fire ships train/ and test/ (images + YOLO labels; many images have empty labels on purpose).
# The official test split stays the test set; 10% of train is carved off for validation.
# Mirrors with their own data.yaml or a valid/ folder are handled too.
def classes_of(root: Path) -> list[str]:
    yamls = sorted(root.glob("*.yaml"))
    if not yamls:
        return ["smoke", "fire"]  # official D-Fire ids: 0 = smoke, 1 = fire
    names = yaml.safe_load(yamls[0].read_text()).get("names") or []
    return [str(n).lower() for n in (names.values() if isinstance(names, dict) else names)]


# The dataset is picked by its class names, so a stray extra input can't be chosen by mistake.
cands = sorted(
    {p.parent for p in INPUT.rglob("train") if (p / "images").is_dir() and (p / "labels").is_dir()}
    | {p.parent.parent for p in INPUT.rglob("images/train") if (p.parent.parent / "labels" / "train").is_dir()}
)
cands = [c for c in cands if sorted(classes_of(c)) == ["fire", "smoke"]]
if not cands:
    for d in sorted(x for x in INPUT.rglob("*") if x.is_dir() and len(x.relative_to(INPUT).parts) <= 4):
        print(d)
assert cands, f"No fire/smoke dataset (train/images + train/labels) under {INPUT}: folders listed above"
SRC = cands[0]
CLASSES = classes_of(SRC)
val_dir = next((SRC / d for d in ("valid", "val") if images_in(SRC / d)), None)
test_imgs = images_in(SRC / "test")
assert test_imgs, "expected images in test/images"
train_imgs = images_in(SRC / "train")
if val_dir:
    splits = {"train": train_imgs, "val": images_in(val_dir), "test": test_imgs}
    DATASET_NOTE = "D-Fire (github.com/gaiasd/DFireDataset); the mirror's own train/val/test splits"
else:
    splits = {
        "train": [p for p in train_imgs if bucket(p.stem) >= 10],
        "val": [p for p in train_imgs if bucket(p.stem) < 10],
        "test": test_imgs,
    }
    DATASET_NOTE = "D-Fire (github.com/gaiasd/DFireDataset); train split 90/10 into train/val, official test kept"
CAVEATS = [
    "Val is carved from train by filename; consecutive video frames can cross train/val, which "
    "only affects model selection. Test scores use the dataset's own test split.",
]
print("source folder:", SRC, "classes:", CLASSES)

# Start from the current fire/smoke model when an earlier run's output is attached as an input.
earlier = sorted(p for p in INPUT.rglob("best.pt") if "fire_smoke" in str(p))
if earlier:
    START = earlier[0]
print("start weights:", START)
"""

F_EXTRA = """
# More varied scenes, downloaded from Zenodo (about 10.7 GB, checksums verified):
# - UniFSD (zenodo.org/records/24182273): FASDD_CV, CQU and Roboflow NEWFire2 images. Its D-Fire copies are dropped.
# - Indoor Fire Smoke (zenodo.org/records/15826133): homes, offices, warehouses.
# Both label 0 = fire, 1 = smoke; labels are rewritten to the D-Fire order in CLASSES.
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

EXTRA = Path(os.environ.get("TRINETRA_EXTRA", "/kaggle/temp/extra"))  # outside /kaggle/working: not saved
ZIPS = [  # (record, file, md5)
    ("15826133", "Indoor Fire Smoke.zip", "086fbc3b874139276097f4057bc45a3c"),
    ("24182273", "public-optical-v1-part0001-metadata20261109.zip", "ab2f9d05922bf1dadfd2e7ad4ca4bd3d"),
    ("24182273", "public-optical-v1-part0002.zip", "b99fa09912a19a1423c1c4c9558fdf36"),
    ("24182273", "public-optical-v1-part0003.zip", "df0fe41ed3c39dd91497afb9076d7c1f"),
    ("24182273", "public-optical-v1-part0004.zip", "a299e7a33b8d616f0204f11e95e71385"),
    ("24182273", "public-optical-v1-part0005.zip", "b382b14d64f97c3493232888b75268aa"),
    ("24182273", "public-optical-v1-part0006.zip", "6e562425f85e303a0f01f9edede6ae2d"),
    ("24182273", "public-optical-v1-part0007.zip", "8bd48f1aca8c452b5c6c3eef1d11b8ea"),
    ("24182273", "public-optical-v1-part0008.zip", "fe117431b7a98da9dab6cef151863e40"),
]
FASDD_NEG_KEEP = 34  # % of FASDD's empty images kept: many are product photos, unlike CCTV
MAX_BITS = 6  # a dHash this close to a test image counts as the same picture
REMAP = {0: CLASSES.index("fire"), 1: CLASSES.index("smoke")}
# dHashes of TriNetra's own evaluation and tuning images and clips (scripts/fire_holdout.py)
HOLDOUT = [int(h, 16) for h in "__HOLDOUT__".split()]


def fetch(item):
    record, name, md5 = item
    out = EXTRA / name
    url = f"https://zenodo.org/api/records/{record}/files/{name.replace(' ', '%20')}/content"
    for attempt in range(4):
        try:
            digest = hashlib.md5()
            with urllib.request.urlopen(url, timeout=60) as r, open(out, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() == md5:
                return out
            print(name, "checksum mismatch, retrying")
        except OSError as e:
            print(name, "download failed, retrying:", e)
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"could not download {name} from Zenodo")


def dhash(bgr) -> int:
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(g[:, 1:] > g[:, :-1]).tobytes(), "big")


def stem_of(name: str) -> str:
    return re.sub(r"(_(jpe?g|png))+$", "", Path(name).stem.split(".rf.")[0])


def remap(text: str) -> str:
    rows = [line.split() for line in text.splitlines() if line.strip()]
    return "".join(" ".join([str(REMAP[int(r[0])]), *r[1:5]]) + "\\n" for r in rows)


def unpack(zip_path: Path, labels: dict) -> list:
    \"\"\"Shrink to 640 px, rewrite labels, return (image path, dHash, dHash of the mirror image).\"\"\"
    done = []
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            base = Path(n).name
            if Path(n).suffix.lower() not in IMG_EXT or n.startswith("__MACOSX") or base.startswith("D-Fire__"):
                continue
            text = labels.get(Path(n).stem)
            if text is None:  # no label file: unknown, not background
                continue
            if not text.strip() and base.startswith("FASDD") and bucket("neg" + base) >= FASDD_NEG_KEEP:
                continue
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            scale = 640 / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            out = EXTRA / "images" / f"{Path(n).stem}.jpg"
            cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            label_of(out).write_text(remap(text))
            done.append((out, dhash(img), dhash(img[:, ::-1])))
    return done


for d in ("images", "labels"):
    (EXTRA / d).mkdir(parents=True, exist_ok=True)
if SMOKE:
    zips = sorted(EXTRA.glob("*.zip"))
elif FINISHED_RUN:  # evaluation and export only need the D-Fire test split
    zips = []
else:
    with ThreadPoolExecutor(3) as pool:
        zips = list(pool.map(fetch, ZIPS))
print(f"{len(zips)} zips ready after {(time.time() - T0) / 60:.0f} min")

labels = {}  # an image and its label can sit in different zips
for zp in zips:
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            if "/labels/" in n and n.endswith(".txt") and not n.startswith("__MACOSX"):
                labels[Path(n).stem] = z.read(n).decode()
with ThreadPoolExecutor(4) as pool:  # cv2 releases the GIL
    extra = [row for rows in pool.map(lambda zp: unpack(zp, labels), zips) for row in rows]
if not SMOKE:
    for zp in zips:
        zp.unlink()

# Drop anything that nearly matches a test image, D-Fire's test split included.
with ThreadPoolExecutor(4) as pool:
    test_hashes = [h for h in pool.map(lambda p: dhash(cv2.imread(str(p))), splits["test"])]
held = np.array(sorted(set(HOLDOUT) | set(test_hashes)), np.uint64)
POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def near(hashes) -> np.ndarray:
    out = np.zeros(len(hashes), bool)
    a = np.array(hashes, np.uint64)
    for i in range(0, len(a), 1024):
        x = (a[i : i + 1024, None] ^ held[None]).view(np.uint8).reshape(-1, len(held), 8)
        out[i : i + 1024] = POP[x].sum(2).min(1) <= MAX_BITS
    return out


def sequence(p: Path):
    \"\"\"(video or series name, frame number, is a video)\"\"\"
    m = re.match(r"(.*?)(\\d+)$", re.sub(r"[-_]+$", "", stem_of(p.name)))
    key, num = (m[1], int(m[2])) if m else (stem_of(p.name), 0)
    key = re.sub(r"__(train|val|test|all)__", "__", key)
    return key, num, bool(re.search(r"mp4|video|frames_|frame\\d*$", key, re.I))


hit = near([h for _, h, _ in extra]) | near([m for _, _, m in extra])
hits = {}
for (p, _, _), h in zip(extra, hit):
    if h:
        key, num, _ = sequence(p)
        hits.setdefault(key, set()).add(num)


def leaks(p: Path) -> bool:  # the whole video, or a neighbour within 30 in a numbered series
    key, num, video = sequence(p)
    return key in hits and (video or any(abs(num - n) <= 30 for n in hits[key]))


kept = [p for (p, _, _), h in zip(extra, hit) if not h and not leaks(p)]
extra_val = [p for p in kept if bucket(sequence(p)[0] + str(sequence(p)[1] // 100)) < 5]
in_val = set(extra_val)
splits["train"] = splits["train"] + [p for p in kept if p not in in_val]
splits["val"] = splits["val"] + extra_val
extra_info = {
    "extra_images": len(extra),
    "near_test_images": int(hit.sum()),
    "dropped_with_their_video_or_series": len(extra) - len(kept) - int(hit.sum()),
    "extra_kept": len(kept),
    "extra_in_val": len(extra_val),
    "extra_by_source": dict(Counter(p.name.split("__")[0] if "__" in p.name else "Indoor" for p in kept)),
}
print(json.dumps(extra_info, indent=2))
assert kept or FINISHED_RUN, "no extra images left"
DATASET_NOTE += (
    "; plus UniFSD (zenodo 24182273: FASDD_CV CC BY-SA 4.0, CQU CC BY 4.0, Roboflow NEWFire2 CC BY 4.0) "
    "and Indoor Fire Smoke (zenodo 15826133, CC BY 4.0)"
)
CAVEATS.append(
    f"Extra images within {MAX_BITS} dHash bits of a D-Fire test or TriNetra evaluation image were dropped, "
    "with their video; heavily cropped or rotated copies can still slip through."
)
print(f"preparation done after {(time.time() - T0) / 60:.0f} min")
"""

fire = notebook(
    [
        md(
            """
# TriNetra: fire and smoke detector (YOLO11n, second training)
The first model learned only from D-Fire and misses more than half of the fire and smoke images from other sources (recall 0.437, `docs/metrics.md`). This run continues from it with more varied scenes: indoor, CCTV and night.
D-Fire has over 21,000 images, and thousands of them contain no fire or smoke. Those background images teach the model what not to flag.
The output layout is `(1, 6, 8400)`, which `trinetra/yolo.py` already decodes. The class order comes from the dataset; check `metrics.json` → `classes`.

**Extra data** (the notebook downloads it, nothing to upload): [UniFSD](https://zenodo.org/records/24182273) and [Indoor Fire Smoke](https://zenodo.org/records/15826133). Images that nearly match a test image are dropped.

**Dataset licences:** UniFSD's FASDD_CV part is CC BY-SA 4.0 (Wang et al., doi.org/10.57760/sciencedb.j00104.00103), its CQU part CC BY 4.0 (Partheepan, doi.org/10.25946/28747046.v1) and its NEWFire2 part CC BY 4.0 (Roboflow Universe). Indoor Fire Smoke is CC BY 4.0 (Putra). D-Fire is CC0 1.0 (official LICENSE, github.com/gaiasd/DFireDataset); its `PublicDataset*` images keep their original providers' terms. Cite Venâncio et al. 2022.
"""
        ),
        md(
            SETUP_MD.format(
                upload="D-Fire from the official repo's download link, as the zip (it unpacks to `train/` and `test/`, each with `images/` and `labels/`), or use the public Kaggle copy `sayedgamal99/smoke-fire-detection-yolo`. Also add the output of the first fire/smoke notebook: training continues from its `best.pt` (without it, from COCO weights)",
                hours="9–11",
                name="fire_smoke_yolo11n_v2",
            )
        ),
        code(INSTALL),
        code(CONFIG.format(name="fire_smoke_yolo11n_v2", epochs=35)),
        code(F_SPLIT),
        code(F_EXTRA.replace("__HOLDOUT__", HOLDOUT)),
        code(WRITE_SPLITS),
        code(LABEL_CHECK),
        code(
            TRAIN.replace(
                "{augment}",
                "        degrees=0.0,\n        mixup=0.1,\n        fliplr=0.5,\n        hsv_h=0.01,\n",
            )
        ),
        code(EVAL),
        code(FIRE_EXTRA),
        code(EXPORT),
        code(PARITY),
        code(PACKAGE),
    ]
)

NOTEBOOKS = {"weapon_yolo11n.ipynb": weapon, "fire_smoke_yolo11n.ipynb": fire}

if __name__ == "__main__":
    for name, nb in NOTEBOOKS.items():
        text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
        (OUT_DIR / name).write_text(text, encoding="utf-8", newline="\n")
        print("wrote", OUT_DIR / name)
