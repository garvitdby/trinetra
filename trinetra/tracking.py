"""Multi-object tracking for video (local CLI). Requires `supervision` (requirements-local.txt)."""

import numpy as np

from trinetra.schemas import Detection


class Tracker:
    def __init__(self, fps: int = 25):
        import supervision as sv

        self._sv = sv
        self._tracker = sv.ByteTrack(frame_rate=fps)

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Assign persistent track ids. Label and experimental flag travel with each box as its
        class id, so they can't get misaligned."""
        if not detections:
            self._tracker.update_with_detections(self._sv.Detections.empty())
            return []
        kinds = sorted({(d.label, d.experimental) for d in detections})
        sv_dets = self._sv.Detections(
            xyxy=np.array([d.box for d in detections], dtype=np.float32),
            confidence=np.array([d.score for d in detections], dtype=np.float32),
            class_id=np.array([kinds.index((d.label, d.experimental)) for d in detections]),
        )
        tracked = self._tracker.update_with_detections(sv_dets)
        out = []
        for box, s, c, t in zip(
            tracked.xyxy, tracked.confidence, tracked.class_id, tracked.tracker_id, strict=False
        ):
            label, experimental = kinds[int(c)]
            out.append(
                Detection(
                    label, round(float(s), 4), tuple(int(v) for v in box), int(t), experimental
                )
            )
        return out
