"""Guarded Object rules: turn tracked detections into a few meaningful events per zone.

Events (each fires once per zone, then rearms after `cooldown_s`):
  interaction  a person touches the guarded object (or the zone) for >= interaction_s
  removed      fewer guarded objects than the zone learned (after seeing them >= seen_s in total,
               with no gap >= missing_s), for >= missing_s while their last spot is not hidden
               behind a person. Another object label on the same spot counts as still there.
  loitering    the same person track stays in the zone for >= loiter_s
  intrusion    a person enters a `restricted` zone
  changed      zone-change mode: the zone looks different after a person touched it
"""

from collections import deque
from dataclasses import asdict, dataclass, field, fields

import cv2
import numpy as np

from trinetra.schemas import Detection
from trinetra.zones import Zone, box_intersection_ratio, center, clip_to_box, polygon_area


@dataclass
class Event:
    type: str
    zone: str
    track_ids: list[int]
    ts: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RuleConfig:
    interaction_s: float = 1.0
    missing_s: float = 3.0
    seen_s: float = 2.0
    loiter_s: float = 30.0
    cooldown_s: float = 30.0
    vote_n: int = 3  # debounce: condition holds when true in >= vote_n
    vote_m: int = 5  # ... of the last vote_m frames
    person_overlap: float = 0.3  # fraction of a person box inside the zone to count as "in zone"
    touch_overlap: float = 0.1  # fraction of the object (or zone) covered by a person box
    track_grace_s: float = 2.0  # forget a loitering track unseen for this long
    touch_memory_s: float = 10.0  # blame the last toucher only if they touched this recently
    occlude_overlap: float = 0.5  # a missing object's last box this covered by a person = hidden
    change_pixel: int = 25  # zone-change mode: grey-level difference per pixel
    change_ratio: float = 0.15  # ... fraction of zone pixels that must differ

    @classmethod
    def from_dict(cls, d: dict | None) -> "RuleConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


class Vote:
    """N-of-M frame vote to debounce a flickering condition."""

    def __init__(self, n: int, m: int):
        self.n, self.hist = n, deque(maxlen=m)

    def update(self, value: bool) -> bool:
        self.hist.append(bool(value))
        return sum(self.hist) >= self.n


@dataclass
class _ZoneState:
    zone: Zone
    votes: dict[str, Vote]
    since: dict[str, float] = field(default_factory=dict)
    last_fired: dict[str, float] = field(default_factory=dict)
    armed: bool = False  # guarded object seen long enough to be "owned" by the zone
    counts: deque = field(default_factory=deque)  # guarded objects per frame, last vote_m frames
    expected: int = 0  # how many guarded objects the zone holds
    last_boxes: list = field(default_factory=list)  # where they were when all were seen
    loiter: dict[int, list[float]] = field(default_factory=dict)  # track -> [first, last]
    last_touchers: list[int] = field(default_factory=list)
    last_touch_ts: float = -1e18
    ref: np.ndarray | None = None  # zone-change reference (float32 grey)
    touched: bool = False


class GuardedObjectRules:
    def __init__(self, zones: list[Zone], cfg: RuleConfig | None = None):
        self.cfg = cfg or RuleConfig()
        self.states = [
            _ZoneState(
                z,
                {k: Vote(self.cfg.vote_n, self.cfg.vote_m) for k in ("touch", "in")},
                counts=deque(maxlen=self.cfg.vote_m),
            )
            for z in zones
        ]

    def update(
        self, detections: list[Detection], ts: float, frame: np.ndarray | None = None
    ) -> list[Event]:
        """Feed one frame's (tracked) detections, in pixel coordinates. Returns new events."""
        persons = [d for d in detections if d.label == "person"]
        events = []
        for st in self.states:
            events += self._update_zone(st, persons, detections, ts, frame)
        return events

    # -- per zone -------------------------------------------------------------------------------

    def _update_zone(self, st, persons, detections, ts, frame) -> list[Event]:
        z, cfg, events = st.zone, self.cfg, []
        objects = [d for d in detections if d.label in z.guard and z.contains(center(d.box))]
        objects += self._relabelled(st, detections, objects)
        inside = [p for p in persons if self._in_zone(z, p)]
        touching = self._touching(z, persons, objects)
        if touching:
            st.last_touchers, st.last_touch_ts = _ids(touching), ts

        # intrusion
        if z.restricted and st.votes["in"].update(bool(inside)):
            events += self._fire(st, "intrusion", _ids(inside), ts)

        # interaction (only where something is guarded)
        if z.guard or z.mode == "change":
            touch_active = st.votes["touch"].update(bool(touching))
            if touch_active:
                start = st.since.setdefault("touch", ts)
                if ts - start >= cfg.interaction_s:
                    events += self._fire(st, "interaction", _ids(touching), ts)
            else:
                st.since.pop("touch", None)
            if z.mode == "change" and frame is not None:
                near = any(polygon_area(clip_to_box(z.points, p.box)) > 0 for p in persons)
                events += self._zone_change(st, touch_active, near, frame, ts)

        # removed
        if z.guard and z.mode == "object":
            st.counts.append(len(objects))
            stable = self._stable_count(st.counts)
            if not st.armed:
                st.expected = stable
            if stable and stable >= st.expected:
                st.since.pop("missing", None)
                if len(objects) >= st.expected:
                    st.last_boxes = [o.box for o in objects]
                gap = st.since.pop("gap", None)
                if gap is not None and "seen" in st.since:
                    st.since["seen"] += ts - gap  # a short detection gap pauses the count
                seen = st.since.setdefault("seen", ts)
                st.armed = st.armed or ts - seen >= cfg.seen_s
                if st.armed and stable > st.expected:  # another object put down: learn it
                    if ts - st.since.setdefault("more", ts) >= cfg.seen_s:
                        st.expected = stable
                else:
                    st.since.pop("more", None)
            else:
                st.since.pop("more", None)
                if not st.armed and ts - st.since.setdefault("gap", ts) >= cfg.missing_s:
                    st.since.pop("seen", None)  # gone too long: start over
                    st.last_boxes = []
                if st.armed and self._hidden(st, persons, objects):
                    st.since.pop("missing", None)  # behind a person: can't tell yet
                elif st.armed:
                    missing = st.since.setdefault("missing", ts)
                    if ts - missing >= cfg.missing_s:
                        fired = self._fire(st, "removed", self._blame(st, ts), ts)
                        if fired:
                            st.armed = False
                            st.since.pop("missing", None)
                            st.since.pop("seen", None)
                            st.last_boxes = []
                        events += fired

        # loitering
        for p in inside:
            if p.track_id is not None:
                st.loiter.setdefault(p.track_id, [ts, ts])[1] = ts
        st.loiter = {t: v for t, v in st.loiter.items() if ts - v[1] <= cfg.track_grace_s}
        loiterers = sorted(t for t, (first, _) in st.loiter.items() if ts - first >= cfg.loiter_s)
        if loiterers:
            events += self._fire(st, "loitering", loiterers, ts)
        return events

    def _in_zone(self, z: Zone, p: Detection) -> bool:
        x1, _, x2, y2 = p.box
        return z.contains(((x1 + x2) / 2, y2)) or z.overlap(p.box) >= self.cfg.person_overlap

    def _touching(self, z: Zone, persons, objects) -> list[Detection]:
        thr = self.cfg.touch_overlap
        if objects:
            return [
                p
                for p in persons
                if any(box_intersection_ratio(o.box, p.box) >= thr for o in objects)
            ]
        if not (z.guard or z.mode == "change"):
            return []
        zone_area = polygon_area(z.points)
        return [p for p in persons if polygon_area(clip_to_box(z.points, p.box)) / zone_area >= thr]

    def _stable_count(self, counts) -> int:
        """Largest k seen in >= vote_n of the recent frames (N-of-M vote on the count)."""
        n = self.cfg.vote_n
        return max(
            (k for k in range(1, max(counts) + 1) if sum(c >= k for c in counts) >= n), default=0
        )

    def _relabelled(self, st: _ZoneState, detections, objects) -> list[Detection]:
        """Stand-ins for guarded objects the detector now calls something else (laptop -> book)."""
        others = [d for d in detections if d.label != "person" and d.label not in st.zone.guard]
        out = []
        for b in st.last_boxes:
            if not any(_same_spot(b, o.box) for o in objects):
                out += [d for d in others if _same_spot(b, d.box) and d not in out][:1]
        return out

    def _hidden(self, st: _ZoneState, persons, objects) -> bool:
        """A person covers the last spot of an object that is not detected now."""
        gone = [
            b
            for b in st.last_boxes
            if not any(box_intersection_ratio(b, o.box) >= 0.5 for o in objects)
        ]
        thr = self.cfg.occlude_overlap
        return any(box_intersection_ratio(b, p.box) >= thr for b in gone for p in persons)

    def _blame(self, st: _ZoneState, ts: float) -> list[int]:
        """Recent touchers, then forget them so a later event can't blame them again."""
        ids = st.last_touchers if ts - st.last_touch_ts <= self.cfg.touch_memory_s else []
        st.last_touchers = []
        return ids

    def _fire(self, st: _ZoneState, kind: str, ids: list[int], ts: float) -> list[Event]:
        if ts - st.last_fired.get(kind, -1e18) < self.cfg.cooldown_s:
            return []
        st.last_fired[kind] = ts
        return [Event(kind, st.zone.name, list(ids), ts)]

    def _zone_change(self, st: _ZoneState, touch_active: bool, near: bool, frame, ts):
        """Small/unknown objects: compare the zone with a reference once the person leaves.

        `near` is True when any person box overlaps the zone this frame (no debounce), so the
        reference is never learned or updated with a person in it.
        """
        grey, mask = _zone_grey(st.zone, frame)
        if grey is None:
            return []
        if st.ref is None or st.ref.shape != grey.shape:
            if not near:
                st.ref = grey.astype(np.float32)
            return []
        if touch_active:
            st.touched = True
            return []
        events = []
        if st.touched:
            diff = cv2.absdiff(grey, cv2.convertScaleAbs(st.ref)) > self.cfg.change_pixel
            if (diff & mask).sum() / max(1, mask.sum()) >= self.cfg.change_ratio:
                events = self._fire(st, "changed", self._blame(st, ts), ts)
            st.touched = False
            st.ref = grey.astype(np.float32)
        elif not near:
            cv2.accumulateWeighted(grey, st.ref, 0.02)  # follow slow lighting changes
        return events


def _same_spot(a, b) -> bool:
    return box_intersection_ratio(a, b) >= 0.5 and box_intersection_ratio(b, a) >= 0.5


def _ids(dets: list[Detection]) -> list[int]:
    return sorted(d.track_id for d in dets if d.track_id is not None)


def _zone_grey(zone: Zone, frame: np.ndarray):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = zone.bbox()
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None, None
    grey = cv2.GaussianBlur(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    mask = np.zeros(grey.shape, np.uint8)
    pts = np.round(np.array(zone.points) - [x1, y1]).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return grey, mask.astype(bool)
