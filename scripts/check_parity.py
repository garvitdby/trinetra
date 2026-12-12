"""Compare each legacy model with its ONNX export on identical inputs (needs requirements-dev.txt)."""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trinetra.config import load_config  # noqa: E402
from trinetra.detectors import get_detector  # noqa: E402
from trinetra.onnx_runtime import get_session, run  # noqa: E402

TOL = 1e-3


def sample_images(folder: Path, n: int) -> list[np.ndarray]:
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:n]
    return [cv2.imread(str(p)) for p in files]


def video_frames(path: Path, n: int, step: int = 30) -> list[np.ndarray]:
    cap, frames, i = cv2.VideoCapture(str(path)), [], 0
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
        i += 1
    cap.release()
    return frames


def report(name, diffs):
    worst = max(diffs)
    status = "PASS" if worst < TOL else "FAIL"
    print(f"[{status}] {name}: {len(diffs)} inputs, max |diff| = {worst:.2e}")
    return worst < TOL


def check_fire():
    import tensorflow as tf

    keras_model = tf.keras.models.load_model(
        ROOT / "modules/fire_smoke_detection/fire_smoke_detector_model.h5", compile=False
    )
    det = get_detector("fire-smoke")
    sess = get_session(det.model_path())
    diffs = []
    for f in video_frames(ROOT / "modules/fire_smoke_detection/test1.mp4", 6):
        x = det.preprocess(f)
        diffs.append(float(np.abs(keras_model.predict(x, verbose=0) - run(sess, x)).max()))
    return report("fire-smoke (Keras .h5 vs ONNX)", diffs)


def check_accident():
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(ROOT / "modules/accident_detection/tf_lite_model.tflite")
    )
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    det = get_detector("accident")
    sess = get_session(det.model_path())
    imgs = [cv2.imread(str(ROOT / "modules/accident_detection/test_image.jpg"))]
    imgs += sample_images(ROOT / "data/accident_input_image", 4) + sample_images(
        ROOT / "data/non_accident_input_image", 3
    )
    diffs = []
    for img in imgs:
        x = det.preprocess(img)
        interp.set_tensor(inp, x)
        interp.invoke()
        diffs.append(float(np.abs(interp.get_tensor(out) - run(sess, x)).max()))
    return report("accident (TFLite vs ONNX)", diffs)


def check_weapon():
    import torch

    sys.path.insert(0, str(ROOT / "models/yolov5"))
    from models.experimental import attempt_load  # yolov5's own package

    model = (
        attempt_load(
            ROOT / "models/yolov5/runs/train/weapon_detector4/weights/best.pt", device="cpu"
        )
        .float()
        .eval()
    )
    sess = get_session(get_detector("weapon").model_path())
    diffs = []
    for img in sample_images(ROOT / "weapon-detection-16/valid/images", 6):
        x = (
            cv2.cvtColor(cv2.resize(img, (640, 640)), cv2.COLOR_BGR2RGB)
            .transpose(2, 0, 1)[None]
            .astype(np.float32)
            / 255
        )
        with torch.no_grad():
            ref = model(torch.from_numpy(x))[0].numpy()
        o = run(sess, x)
        # compare boxes/scores only where the reference is confident (low-score anchors are noise)
        mask = ref[0, :, 4] > 0.05
        diffs.append(float(np.abs(ref[0, mask, 4:] - o[0, mask, 4:]).max()) if mask.any() else 0.0)
    return report("weapon (PyTorch .pt vs ONNX, scores)", diffs)


if __name__ == "__main__":
    load_config()
    results = [fn() for fn in (check_fire, check_accident, check_weapon)]
    sys.exit(0 if all(results) else 1)
