import json
import time
from pathlib import Path

import cv2
import numpy as np

from trinetra.schemas import Prediction


class AlertSink:
    """Saves an annotated snapshot + JSON sidecar per alert, at most one per module per cooldown."""

    def __init__(self, output_dir: Path, cooldown_s: float = 10.0):
        self.dir = Path(output_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_s = cooldown_s
        self._last: dict[str, float] = {}
        self._seq = 0

    def maybe_save(
        self, pred: Prediction, annotated: np.ndarray, now: float | None = None
    ) -> Path | None:
        now = time.time() if now is None else now
        if not pred.alert or now - self._last.get(pred.module, -1e9) < self.cooldown_s:
            return None
        self._last[pred.module] = now
        stem = self.dir / f"{pred.module}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}"
        cv2.imwrite(str(stem.with_suffix(".jpg")), annotated)
        stem.with_suffix(".json").write_text(json.dumps(pred.to_dict(), indent=2))
        return stem.with_suffix(".jpg")

    def save_event(self, event, annotated: np.ndarray, extra: dict | None = None) -> Path:
        """One snapshot + JSON per rules event. The rules engine already applies its cooldown."""
        self._seq += 1
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(event.ts))
        stem = self.dir / f"{event.type}_{_safe(event.zone)}_{stamp}_{self._seq:04d}"
        cv2.imwrite(str(stem.with_suffix(".jpg")), annotated)
        stem.with_suffix(".json").write_text(
            json.dumps({**event.to_dict(), **(extra or {})}, indent=2)
        )
        return stem.with_suffix(".jpg")


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
