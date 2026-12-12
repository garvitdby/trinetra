import numpy as np

from trinetra import yolo
from trinetra.detectors.base import Detector
from trinetra.onnx_runtime import get_session, run
from trinetra.schemas import Detection, Prediction


class WeaponDetector(Detector):
    """YOLO weapon detector (gun / heavy-weapon / knife). YOLOv5 or YOLOv8/11 export."""

    name = "weapon"
    config_key = "weapon"

    def _predict(self, bgr: np.ndarray) -> Prediction:
        x, scale, pad = yolo.preprocess(bgr, self.cfg["input_size"])
        out = run(get_session(self.model_path()), x)[0]
        classes = self.cfg["classes"]
        detections = [
            Detection(classes[c], s, box)
            for c, s, box in yolo.decode(
                out, len(classes), self.cfg["confidence"], self.cfg["iou"], scale, pad, bgr.shape
            )
        ]
        return Prediction(module=self.name, detections=detections, alert=bool(detections))
