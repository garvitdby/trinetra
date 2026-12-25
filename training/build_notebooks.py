"""Builds the Kaggle notebooks in training/ from shared cells. Edit this file, not the .ipynb.

Usage: python training/build_notebooks.py   (tests/test_notebooks.py checks they are in sync)
"""

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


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
    if not trainer.stop and elapsed + per_epoch > TIME_LIMIT_H * 3600:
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
    trainer_model = YOLO("yolo11n.pt")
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
    "base": "yolo11n.pt (COCO-pretrained)",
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
"""

fire = notebook(
    [
        md(
            """
# TriNetra: fire and smoke detector (YOLO11n on D-Fire)
Replaces the whole-frame VGG16 classifier (`fire_smoke_vgg16.onnx`), which labels black frames "Fire" and some CCTV scenes "Smoke", with a box detector.
D-Fire has over 21,000 images, and thousands of them contain no fire or smoke. Those background images teach the model what not to flag.
The output layout is `(1, 6, 8400)`, which `trinetra/yolo.py` already decodes. The class order comes from the dataset; check `metrics.json` → `classes`.

**Dataset licence:** D-Fire is CC0 1.0 (official LICENSE, github.com/gaiasd/DFireDataset); its `PublicDataset*` images keep their original providers' terms. Cite Venâncio et al. 2022.
"""
        ),
        md(
            SETUP_MD.format(
                upload="D-Fire from the official repo's download link, as the zip (it unpacks to `train/` and `test/`, each with `images/` and `labels/`)",
                hours="6–8",
                name="fire_smoke_yolo11n",
            )
        ),
        code(INSTALL),
        code(CONFIG.format(name="fire_smoke_yolo11n", epochs=100)),
        code(F_SPLIT),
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
