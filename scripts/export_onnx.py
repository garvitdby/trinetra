"""Export models that are not trained in training/*.ipynb to ONNX (needs requirements-dev.txt).

Usage: python scripts/export_onnx.py [accident|coco|weapon-legacy ...]   (default: accident coco)

weapon-legacy is the old YOLOv5s, kept only for the old-vs-new comparison in evaluate.py.
The YOLO11n weapon and fire/smoke models come from training/ or scripts/fetch_models.py.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "onnx"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def export_weapon_legacy():
    weights = ROOT / "models/yolov5/runs/train/weapon_detector4/weights/best.pt"
    subprocess.run(
        [
            sys.executable,
            "export.py",
            "--weights",
            str(weights),
            "--include",
            "onnx",
            "--imgsz",
            "640",
            "--opset",
            "17",
            "--simplify",
        ],
        cwd=ROOT / "models/yolov5",
        check=True,
    )
    shutil.move(str(weights.with_suffix(".onnx")), OUT / "weapon_yolov5s.onnx")


def export_accident():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tf2onnx.convert",
            "--opset",
            "17",
            "--tflite",
            str(ROOT / "modules/accident_detection/tf_lite_model.tflite"),
            "--output",
            str(OUT / "accident_cnn.onnx"),
        ],
        check=True,
    )


def export_coco():
    """COCO-pretrained YOLO11n for Guarded Object (ultralytics is dev-only, AGPL-3.0)."""
    from ultralytics import YOLO

    weights = ROOT / "models" / "yolo11n.pt"
    model = YOLO(str(weights) if weights.exists() else "yolo11n.pt")
    path = model.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False)
    shutil.move(path, OUT / "yolo11n_coco.onnx")
    if not weights.exists() and Path("yolo11n.pt").exists():
        shutil.move("yolo11n.pt", weights)


EXPORTS = {
    "accident": export_accident,
    "coco": export_coco,
    "weapon-legacy": export_weapon_legacy,
}
DEFAULT = ("accident", "coco")

if __name__ == "__main__":
    for name in sys.argv[1:] or DEFAULT:
        print(f"== exporting {name}")
        EXPORTS[name]()
    print("ONNX models in", OUT)
