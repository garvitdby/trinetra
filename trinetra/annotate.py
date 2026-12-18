import cv2
import numpy as np

from trinetra.schemas import Prediction

ALERT = (0, 0, 255)
OK = (0, 200, 0)


def draw(bgr: np.ndarray, pred: Prediction) -> np.ndarray:
    """Return a copy of the image with boxes or the classifier verdict drawn on it."""
    img = bgr.copy()
    for d in pred.detections:
        color = ALERT if pred.alert and not d.experimental else OK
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


ZONE = (255, 200, 0)
RESTRICTED = (0, 140, 255)


def draw_zones(bgr: np.ndarray, zones, active: set[str] = frozenset()) -> np.ndarray:
    """Draw zone outlines in place; zones named in `active` are drawn red."""
    for z in zones:
        color = ALERT if z.name in active else RESTRICTED if z.restricted else ZONE
        pts = np.round(np.array(z.points)).astype(np.int32)
        cv2.polylines(bgr, [pts], True, color, 2)
        tag = (
            z.name + (" [R]" if z.restricted else "") + (f" {','.join(z.guard)}" if z.guard else "")
        )
        x, y = pts[:, 0].min(), max(16, pts[:, 1].min() - 6)
        cv2.putText(bgr, tag, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return bgr


def draw_banner(bgr: np.ndarray, lines: list[str]) -> np.ndarray:
    """Red event banner across the top, in place."""
    if not lines:
        return bgr
    h = 28 * len(lines) + 8
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], h), ALERT, -1)
    for i, text in enumerate(lines):
        cv2.putText(bgr, text, (10, 26 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return bgr
