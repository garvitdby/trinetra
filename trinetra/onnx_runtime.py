from functools import cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@cache
def get_session(path: str) -> ort.InferenceSession:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Run scripts/fetch_models.py (or scripts/export_onnx.py) first."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def run(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return session.run(None, {session.get_inputs()[0].name: x})[0]


def letterbox(img: np.ndarray, size: int, color=(114, 114, 114)):
    """Resize keeping aspect ratio and pad to a square. Returns image, scale, (pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


def nms(boxes_xyxy: np.ndarray, scores: np.ndarray, score_thr: float, iou_thr: float) -> list[int]:
    if len(boxes_xyxy) == 0:
        return []
    xywh = boxes_xyxy.copy()
    xywh[:, 2:] -= xywh[:, :2]
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_thr, iou_thr)
    return [int(i) for i in np.array(idx).flatten()]


def softmax_if_needed(x: np.ndarray) -> np.ndarray:
    if np.all(x >= 0) and abs(float(x.sum()) - 1.0) < 1e-3:
        return x
    e = np.exp(x - x.max())
    return e / e.sum()
