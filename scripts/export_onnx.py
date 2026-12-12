"""One-time export of the legacy models to ONNX (needs requirements-dev.txt).

Usage: python scripts/export_onnx.py [weapon|fire|accident|coco ...]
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


def export_weapon():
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


def export_fire():
    import tensorflow as tf
    import tf2onnx

    model = tf.keras.models.load_model(
        ROOT / "modules/fire_smoke_detection/fire_smoke_detector_model.h5", compile=False
    )
    spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input"),)
    fn = tf.function(lambda x: model(x, training=False))
    tf2onnx.convert.from_function(
        fn, input_signature=spec, opset=17, output_path=str(OUT / "fire_smoke_vgg16.onnx")
    )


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
    "weapon": export_weapon,
    "fire": export_fire,
    "accident": export_accident,
    "coco": export_coco,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or EXPORTS:
        print(f"== exporting {name}")
        EXPORTS[name]()
    print("ONNX models in", OUT)
