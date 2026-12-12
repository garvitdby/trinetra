import cv2
import numpy as np

from trinetra.detectors.base import Detector
from trinetra.onnx_runtime import get_session, letterbox, nms, run
from trinetra.schemas import Detection, Prediction


class WeaponDetector(Detector):
    """YOLO weapon detector (gun / heavy-weapon / knife).

    Handles both YOLOv5 output (1, N, 5+C) with objectness and YOLOv8/11 output (1, 4+C, N).
    """

    name = "weapon"
    config_key = "weapon"

    def _predict(self, bgr: np.ndarray) -> Prediction:
        size = self.cfg["input_size"]
        img, scale, (px, py) = letterbox(bgr, size)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = run(get_session(self.model_path()), x)[0]

        n_cls = len(self.cfg["classes"])
        if out.shape[0] == 4 + n_cls:  # YOLOv8/11 layout
            out = out.T
            cls_scores = out[:, 4:]
        else:  # YOLOv5 layout
            cls_scores = out[:, 5:] * out[:, 4:5]
        cls_ids = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(out)), cls_ids]

        keep = scores >= self.cfg["confidence"]
        cxcywh, scores, cls_ids = out[keep, :4], scores[keep], cls_ids[keep]
        boxes = np.empty_like(cxcywh)
        boxes[:, :2] = cxcywh[:, :2] - cxcywh[:, 2:] / 2
        boxes[:, 2:] = cxcywh[:, :2] + cxcywh[:, 2:] / 2
        boxes = (boxes - [px, py, px, py]) / scale
        h, w = bgr.shape[:2]
        boxes = boxes.clip(0, [w, h, w, h])

        detections = [
            Detection(
                self.cfg["classes"][int(cls_ids[i])],
                round(float(scores[i]), 4),
                tuple(int(v) for v in boxes[i]),
            )
            for i in nms(boxes, scores, self.cfg["confidence"], self.cfg["iou"])
        ]
        return Prediction(module=self.name, detections=detections, alert=bool(detections))
