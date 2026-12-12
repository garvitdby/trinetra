import cv2
import numpy as np

from trinetra.schemas import Prediction

ALERT = (0, 0, 255)
OK = (0, 200, 0)


def draw(bgr: np.ndarray, pred: Prediction) -> np.ndarray:
    """Return a copy of the image with boxes or the classifier verdict drawn on it."""
    img = bgr.copy()
    for d in pred.detections:
        color = ALERT if pred.alert else OK
        x1, y1, x2, y2 = d.box
        text = f"{d.label} {d.score:.2f}" + (f" #{d.track_id}" if d.track_id is not None else "")
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = max(y1, th + 6)
        cv2.rectangle(img, (x1, y - th - 6), (x1 + tw + 4, y), color, -1)
        cv2.putText(img, text, (x1 + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if pred.label is not None:
        text = f"{pred.label} {pred.scores.get(pred.label, 0):.2f}"
        cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(
            img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ALERT if pred.alert else OK, 2
        )
    return img
