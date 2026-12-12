import cv2
import numpy as np

from trinetra.detectors.base import ImageClassifier

# Keras "caffe" preprocessing: BGR channel order, ImageNet mean subtracted, no scaling.
CAFFE_MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)


class FireSmokeClassifier(ImageClassifier):
    """VGG16 classifier: Fire / Neutral / Smoke.

    Trained with Keras loaders (RGB) + preprocess_input, i.e. the net expects BGR minus the
    ImageNet mean. OpenCV frames are already BGR, so no channel flip (the legacy code flipped).
    """

    name = "fire-smoke"
    config_key = "fire_smoke"

    def preprocess(self, bgr):
        s = self.cfg["input_size"]
        x = cv2.resize(bgr, (s, s), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        return (x - CAFFE_MEAN_BGR)[None]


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
