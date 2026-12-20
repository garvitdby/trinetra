import numpy as np

from trinetra import yolo
from trinetra.detectors.base import Detector
from trinetra.onnx_runtime import get_session, run
from trinetra.schemas import Detection, Prediction


class YoloDetector(Detector):
    """YOLO box detector (YOLOv5 or YOLOv8/11 ONNX export).

    Config keys: classes, input_size, confidence, iou, and optionally
    experimental_classes (reported and tagged, but never raise an alert).
    """

    def raw(self, bgr: np.ndarray, conf: float | None = None) -> list[Detection]:
        """All detections above `conf` (default: the configured confidence)."""
        x, scale, pad = yolo.preprocess(bgr, self.cfg["input_size"])
        out = run(get_session(self.model_path()), x)[0]
        classes = self.cfg["classes"]
        weak = set(self.cfg.get("experimental_classes", ()))
        conf = self.cfg["confidence"] if conf is None else conf
        return [
            Detection(classes[c], s, box, experimental=classes[c] in weak)
            for c, s, box in yolo.decode(
                out, len(classes), conf, self.cfg["iou"], scale, pad, bgr.shape
            )
        ]

    def _predict(self, bgr: np.ndarray) -> Prediction:
        detections = self.raw(bgr)
        alert = any(not d.experimental for d in detections)
        return Prediction(module=self.name, detections=detections, alert=alert)


class WeaponDetector(YoloDetector):
    """gun / heavy-weapon / knife (knife is experimental: too few training boxes)."""

    name = "weapon"
    config_key = "weapon"


class FireSmokeDetector(YoloDetector):
    """smoke / fire boxes, YOLO11n trained on D-Fire."""

    name = "fire-smoke"
    config_key = "fire_smoke"
