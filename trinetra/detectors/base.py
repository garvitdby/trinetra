import time
from abc import ABC, abstractmethod

import numpy as np

from trinetra.config import load_config, models_dir
from trinetra.onnx_runtime import get_session, run, softmax_if_needed
from trinetra.schemas import Prediction


class Detector(ABC):
    name: str
    config_key: str

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg if cfg is not None else load_config()[self.config_key]

    def model_path(self, key: str = "model") -> str:
        return str(models_dir() / self.cfg[key])

    def predict(self, bgr: np.ndarray) -> Prediction:
        """Run on one BGR image (OpenCV convention)."""
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("Expected a BGR image with shape (H, W, 3)")
        t0 = time.perf_counter()
        pred = self._predict(bgr)
        pred.experimental = bool(self.cfg.get("experimental", False))
        pred.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return pred

    @abstractmethod
    def _predict(self, bgr: np.ndarray) -> Prediction: ...


class ImageClassifier(Detector):
    """Softmax classifier over the whole frame."""

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _predict(self, bgr: np.ndarray) -> Prediction:
        probs = softmax_if_needed(run(get_session(self.model_path()), self.preprocess(bgr))[0])
        classes = self.cfg["classes"]
        top = int(np.argmax(probs))
        label, score = classes[top], float(probs[top])
        return Prediction(
            module=self.name,
            label=label,
            scores={c: round(float(p), 4) for c, p in zip(classes, probs, strict=False)},
            alert=label in self.cfg["alert_classes"] and score >= self.cfg["confidence"],
        )
