from functools import cache

from trinetra.config import faces_enabled
from trinetra.detectors.base import Detector
from trinetra.detectors.classifiers import AccidentClassifier, FireSmokeClassifier
from trinetra.detectors.weapon import WeaponDetector

PUBLIC = {cls.name: cls for cls in (WeaponDetector, FireSmokeClassifier, AccidentClassifier)}


def available() -> list[str]:
    return list(PUBLIC) + (["faces"] if faces_enabled() else [])


@cache
def get_detector(name: str) -> Detector:
    if name == "faces" and faces_enabled():
        from trinetra.detectors.faces import FaceRecognizer

        return FaceRecognizer()
    if name not in PUBLIC:
        raise KeyError(f"Unknown or disabled module '{name}'. Available: {available()}")
    return PUBLIC[name]()
