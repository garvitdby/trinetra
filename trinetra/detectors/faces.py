"""Face recognition with OpenCV Zoo YuNet (detection) + SFace (embedding). Local-only module.

Gallery: one photo per person in data/known_faces, named `First_Last.jpg` or `First_Last_<unix-ts>.jpg`.
"""

import re
from functools import cached_property

import cv2
import numpy as np

from trinetra.config import resolve
from trinetra.detectors.base import Detector
from trinetra.schemas import Detection, Prediction

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class FaceRecognizer(Detector):
    name = "faces"
    config_key = "faces"

    @cached_property
    def _detector(self):
        return cv2.FaceDetectorYN.create(self.model_path("detector"), "", (320, 320), 0.8, 0.3, 50)

    @cached_property
    def _recognizer(self):
        return cv2.FaceRecognizerSF.create(self.model_path("recognizer"), "")

    def _faces(self, bgr):
        h, w = bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(bgr)
        return [] if faces is None else faces

    def _embed(self, bgr, face) -> np.ndarray:
        return self._recognizer.feature(self._recognizer.alignCrop(bgr, face))

    @cached_property
    def gallery(self) -> dict[str, np.ndarray]:
        out = {}
        for path in sorted(resolve(self.cfg["gallery_dir"]).glob("*")):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(path))
            faces = self._faces(img) if img is not None else []
            if len(faces):
                out[re.sub(r"_\d{9,}$", "", path.stem).replace("_", " ")] = self._embed(
                    img, faces[0]
                )
        return out

    def _predict(self, bgr):
        detections = []
        for face in self._faces(bgr):
            emb = self._embed(bgr, face)
            name, best = "Unknown", 0.0
            for person, ref in self.gallery.items():
                score = self._recognizer.match(emb, ref, cv2.FaceRecognizerSF_FR_COSINE)
                if score > best:
                    name, best = person, score
            if best < self.cfg["match_threshold"]:
                name = "Unknown"
            x, y, w, h = face[:4]
            detections.append(
                Detection(name, round(float(best), 4), (int(x), int(y), int(x + w), int(y + h)))
            )
        unknown = any(d.label == "Unknown" for d in detections)
        return Prediction(module=self.name, detections=detections, alert=unknown)
