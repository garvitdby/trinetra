import json
import time
from pathlib import Path

import cv2
import numpy as np

from trinetra.schemas import Prediction


class AlertSink:
    """Writes an annotated snapshot + JSON sidecar per alert. Cooldowns live in Dispatcher."""

    def __init__(self, output_dir: Path):
        self.dir = Path(output_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._seq = 0

    def save(self, name: str, data: dict, image: np.ndarray | bytes, now: float) -> Path:
        """Write one snapshot (a frame, or JPEG bytes already encoded) + its JSON sidecar."""
        self._seq += 1
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        stem = self.dir / f"{_safe(name)}_{stamp}_{self._seq:04d}"
        jpg = stem.with_suffix(".jpg")
        if isinstance(image, bytes):
            jpg.write_bytes(image)
        else:
            cv2.imwrite(str(jpg), image)
        stem.with_suffix(".json").write_text(json.dumps(data, indent=2))
        return jpg

    def save_event(self, event, image: np.ndarray | bytes, extra: dict | None = None) -> Path:
        """One snapshot + JSON per rules event. The rules engine already applies its cooldown."""
        data = {**event.to_dict(), **(extra or {})}
        return self.save(f"{event.type}_{event.zone}", data, image, event.ts)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def detector_text(pred: Prediction) -> str:
    """One line for a detector alert, e.g. 'WEAPON gun 0.82'."""
    hits = [d for d in pred.detections if not d.experimental]
    if hits:
        best = max(hits, key=lambda d: d.score)
        what = f"{best.label} {best.score:.2f}" + (f" (+{len(hits) - 1})" if len(hits) > 1 else "")
    elif pred.label:
        what = f"{pred.label} {pred.scores.get(pred.label, 0):.2f}"
    else:
        what = "alert"
    return f"{pred.module.upper()} {what}"


def jpeg_bytes(img: np.ndarray, max_px: int | None = None, quality: int = 85) -> bytes:
    """Encode a frame as JPEG, shrunk so its long side is at most max_px (None: full size)."""
    h, w = img.shape[:2]
    if max_px and max(h, w) > max_px:
        s = max_px / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


class Dispatcher:
    """One place an alert goes: snapshot (sink), event log, phone notification. Each is optional.

    Detector alerts: one snapshot/log row per module per cooldown_s, and one push per module per
    notify_cooldown_s (longer, so false alerts can't flood the phone). Rules events already carry
    their own cooldown, so every one is passed on.
    """

    def __init__(
        self,
        sink: AlertSink | None = None,
        log=None,
        notifier=None,
        cooldown_s: float = 10.0,
        notify_cooldown_s: float = 60.0,
        max_px: int = 1280,
        source: str | None = None,
    ):
        self.sink, self.log, self.notifier = sink, log, notifier
        self.cooldown_s = cooldown_s
        self.notify_cooldown_s = notify_cooldown_s
        self.max_px = max_px
        self.source = source
        self._last: dict[str, float] = {}
        self._last_push: dict[str, float] = {}

    @property
    def active(self) -> bool:
        return bool(self.sink or self.log or self.notifier)

    def detector(self, pred: Prediction, annotated: np.ndarray, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        if not pred.alert or now - self._last.get(pred.module, -1e9) < self.cooldown_s:
            return False
        self._last[pred.module] = now
        push = bool(self.notifier) and (
            now - self._last_push.get(pred.module, -1e9) >= self.notify_cooldown_s
        )
        if push:
            self._last_push[pred.module] = now
        if not (self.sink or self.log or push):
            return True
        data = pred.to_dict()
        full = jpeg_bytes(annotated, quality=95) if self.sink else None
        snap = self.sink.save(pred.module, data, full or annotated, now) if self.sink else None
        if self.log:
            self.log.add(now, "detector", pred.module, None, data, snap, self.source)
        if push:
            self._send(f"{detector_text(pred)} - {_clock(now)}", annotated, full)
        return True

    def rule(self, event, annotated: np.ndarray, extra: dict | None = None) -> None:
        full = jpeg_bytes(annotated, quality=95) if self.sink else None
        snap = self.sink.save_event(event, full or annotated, extra) if self.sink else None
        if self.log:
            detail = {"track_ids": event.track_ids, **(extra or {})}
            self.log.add(event.ts, "rule", event.type, event.zone, detail, snap, self.source)
        if self.notifier:
            ids = f" #{','.join(map(str, event.track_ids))}" if event.track_ids else ""
            text = f"{event.type.upper()} in {event.zone}{ids} - {_clock(event.ts)}"
            self._send(text, annotated, full)

    def _send(self, text: str, annotated: np.ndarray, full: bytes | None) -> None:
        """Reuse the saved JPEG when it is already small enough; encode once otherwise."""
        small = full if full and max(annotated.shape[:2]) <= self.max_px else None
        self.notifier.send(text, small or jpeg_bytes(annotated, self.max_px) or None)


def _clock(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
