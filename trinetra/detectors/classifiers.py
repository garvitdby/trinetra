import cv2
import numpy as np

from trinetra.detectors.base import ImageClassifier


class AccidentClassifier(ImageClassifier):
    """CNN classifier: Accident / Non Accident. Expects RGB float 0-255 (rescaling is inside the model)."""

    name = "accident"
    config_key = "accident"

    def preprocess(self, bgr):
        s = self.cfg["input_size"]
        rgb = cv2.cvtColor(
            cv2.resize(bgr, (s, s), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
        )
        return rgb.astype(np.float32)[None]
