"""Shared YOLO pre/post-processing for ONNX exports (YOLOv5 and YOLOv8/11 layouts)."""

import cv2
import numpy as np

from trinetra.onnx_runtime import letterbox, nms


def preprocess(bgr: np.ndarray, size: int):
    """Letterbox to a square RGB NCHW float tensor. Returns tensor, scale, (pad_x, pad_y)."""
    img, scale, pad = letterbox(bgr, size)
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return x, scale, pad


def decode(
    out: np.ndarray,
    n_cls: int,
    conf: float,
    iou: float,
    scale: float,
    pad: tuple[int, int],
    shape: tuple[int, ...],
    keep_ids: set[int] | None = None,
) -> list[tuple[int, float, tuple[int, int, int, int]]]:
    """Decode one image's raw output into (class_id, score, xyxy box) in original pixels.

    Accepts YOLOv8/11 output (4+C, N) and YOLOv5 output (N, 5+C) with objectness.
    """
    if out.shape[0] == 4 + n_cls:  # YOLOv8/11 layout
        out = out.T
        cls_scores = out[:, 4:]
    else:  # YOLOv5 layout
        cls_scores = out[:, 5:] * out[:, 4:5]
    cls_ids = cls_scores.argmax(1)
    scores = cls_scores[np.arange(len(out)), cls_ids]

    keep = scores >= conf
    if keep_ids is not None:
        keep &= np.isin(cls_ids, list(keep_ids))
    cxcywh, scores, cls_ids = out[keep, :4], scores[keep], cls_ids[keep]
    boxes = np.empty_like(cxcywh)
    boxes[:, :2] = cxcywh[:, :2] - cxcywh[:, 2:] / 2
    boxes[:, 2:] = cxcywh[:, :2] + cxcywh[:, 2:] / 2
    px, py = pad
    boxes = (boxes - [px, py, px, py]) / scale
    h, w = shape[:2]
    boxes = boxes.clip(0, [w, h, w, h])
    offset = cls_ids[:, None].astype(boxes.dtype) * (max(h, w) + 1)  # per-class NMS
    return [
        (int(cls_ids[i]), round(float(scores[i]), 4), tuple(int(v) for v in boxes[i]))
        for i in nms(boxes + offset, scores, conf, iou)
    ]
