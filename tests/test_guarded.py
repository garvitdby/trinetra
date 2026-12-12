import numpy as np
import pytest

from tests.conftest import model_present
from trinetra.alerts import AlertSink
from trinetra.rules.guarded_object import Event, GuardedObjectRules, RuleConfig
from trinetra.schemas import Detection
from trinetra.zones import (
    Zone,
    box_intersection_ratio,
    box_overlap_ratio,
    box_zone,
    load_zones,
    point_in_polygon,
)

FPS = 10
DT = 1 / FPS
SQUARE = ((0, 0), (10, 0), (10, 10), (0, 10))
DESK = box_zone("desk", (100, 100, 300, 300), guard=("laptop",))
LAPTOP = Detection("laptop", 0.9, (150, 150, 250, 250), 1)
HAND = Detection("person", 0.9, (200, 50, 400, 400), 7)  # overlaps the laptop
FAR = Detection("person", 0.9, (500, 0, 600, 300), 8)


def run(rules, frames: list[list[Detection]], start: float = 0.0, frame=None):
    """Feed one detection list per frame at FPS; return (time, event) pairs."""
    out = []
    for i, dets in enumerate(frames):
        ts = start + i * DT
        out += [(round(ts, 2), e) for e in rules.update(dets, ts, frame)]
    return out


def types(events):
    return [e.type for _, e in events]


# -- zones ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pt,inside",
    [
        ((5, 5), True),
        ((0, 0), True),  # vertex
        ((10, 5), True),  # edge
        ((5, 10), True),  # bottom edge
        ((10.01, 5), False),
        ((-1, 5), False),
        ((5, 11), False),
    ],
)
def test_point_in_square(pt, inside):
    assert point_in_polygon(pt, SQUARE) is inside


def test_point_in_concave_polygon():
    u_shape = ((0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3))
    assert point_in_polygon((0.5, 2), u_shape)
    assert not point_in_polygon((1.5, 2), u_shape)  # the notch
    assert point_in_polygon((1.5, 1), u_shape)  # notch floor edge


def test_box_overlap_ratio():
    assert box_overlap_ratio((0, 0, 10, 10), SQUARE) == pytest.approx(1.0)
    assert box_overlap_ratio((5, 5, 15, 15), SQUARE) == pytest.approx(0.25)
    assert box_overlap_ratio((20, 20, 30, 30), SQUARE) == 0
    tri = ((0, 0), (10, 0), (0, 10))
    assert box_overlap_ratio((0, 0, 10, 10), tri) == pytest.approx(0.5)
    assert box_intersection_ratio((0, 0, 10, 10), (5, 0, 20, 10)) == pytest.approx(0.5)


def test_zone_normalised_and_yaml(tmp_path):
    z = box_zone("a", (0.5, 0.5, 1.0, 1.0)).to_pixels(640, 480)
    assert z.points[0] == (320, 240) and z.contains((639, 479))
    f = tmp_path / "zones.yaml"
    f.write_text(
        "zones:\n"
        "  - {name: desk, box: [10, 10, 50, 50], guard: laptop}\n"
        "  - {name: door, points: [[0,0],[5,0],[5,5]], restricted: true}\n"
    )
    desk, door = load_zones(f)
    assert desk.guard == ("laptop",) and not desk.normalised
    assert door.restricted and len(door.points) == 3
    with pytest.raises(ValueError):
        Zone("bad", ((0, 0), (1, 1)))
    with pytest.raises(ValueError, match="zero area"):
        box_zone("flat", (0.4, 0.5, 0.4, 0.9))


# -- rules ------------------------------------------------------------------------------------


def test_interaction_needs_one_second():
    rules = GuardedObjectRules([DESK])
    assert run(rules, [[LAPTOP, HAND]] * 5) == []  # 0.5 s
    rules = GuardedObjectRules([DESK])
    events = run(rules, [[LAPTOP, HAND]] * 15)  # 1.5 s
    assert types(events) == ["interaction"]
    t, e = events[0]
    assert 1.0 <= t <= 1.3 and e.zone == "desk" and e.track_ids == [7]


def test_far_person_is_not_interaction():
    assert run(GuardedObjectRules([DESK]), [[LAPTOP, FAR]] * 30) == []


def test_flicker_is_debounced():
    # person overlaps on 1 frame in 3: never a 3-of-5 vote
    frames = [[LAPTOP, HAND] if i % 3 == 0 else [LAPTOP] for i in range(40)]
    assert run(GuardedObjectRules([DESK]), frames) == []


def test_removed_after_missing():
    rules = GuardedObjectRules([DESK])
    events = run(rules, [[LAPTOP]] * 30 + [[]] * 40)  # seen 3 s, then gone 4 s
    assert types(events) == ["removed"]
    t, _ = events[0]
    assert 3.0 + 3.0 <= t <= 3.0 + 3.5


def test_removed_needs_object_seen_first():
    rules = GuardedObjectRules([DESK])
    assert run(rules, [[LAPTOP]] * 10 + [[]] * 50) == []  # seen only 1 s


def test_removed_reports_who_touched_it():
    rules = GuardedObjectRules([DESK], RuleConfig(interaction_s=99))
    events = run(rules, [[LAPTOP]] * 25 + [[LAPTOP, HAND]] * 5 + [[FAR]] * 40)
    assert types(events) == ["removed"] and events[0][1].track_ids == [7]


def test_removed_forgets_old_toucher():
    rules = GuardedObjectRules([DESK], RuleConfig(interaction_s=99, touch_memory_s=10))
    # touched, then untouched for 60 s, then the laptop disappears
    events = run(rules, [[LAPTOP, HAND]] * 5 + [[LAPTOP]] * 600 + [[]] * 40)
    assert types(events) == ["removed"] and events[0][1].track_ids == []


def test_cooldown_suppresses_duplicates():
    rules = GuardedObjectRules([DESK], RuleConfig(cooldown_s=5))
    events = run(rules, [[LAPTOP, HAND]] * 80)  # 8 s of touching
    assert types(events) == ["interaction", "interaction"]
    assert events[1][0] - events[0][0] >= 5


def test_loitering():
    lobby = box_zone("lobby", (0, 0, 1000, 1000))
    rules = GuardedObjectRules([lobby], RuleConfig(loiter_s=3, cooldown_s=60))
    events = run(rules, [[FAR]] * 50)
    assert types(events) == ["loitering"] and events[0][1].track_ids == [8]
    assert events[0][0] >= 3.0
    # a different track id each frame never loiters
    rules = GuardedObjectRules([lobby], RuleConfig(loiter_s=3))
    frames = [[Detection("person", 0.9, FAR.box, 100 + i)] for i in range(50)]
    assert run(rules, frames) == []


def test_intrusion_only_in_restricted_zone():
    door = box_zone("door", (450, 0, 700, 400), restricted=True)
    open_area = box_zone("hall", (450, 0, 700, 400))
    rules = GuardedObjectRules([door, open_area])
    events = run(rules, [[]] * 5 + [[FAR]] * 5)
    assert types(events) == ["intrusion"] and events[0][1].zone == "door"


def test_zone_change_mode():
    shelf = box_zone("shelf", (0, 0, 100, 100), mode="change")
    rules = GuardedObjectRules([shelf], RuleConfig(interaction_s=99))
    frame = np.full((200, 200, 3), 50, np.uint8)
    hand = Detection("person", 0.9, (0, 0, 120, 120), 3)
    assert run(rules, [[]] * 5, frame=frame) == []  # learns the reference
    assert run(rules, [[hand]] * 10, start=1, frame=frame) == []
    after = frame.copy()
    after[20:80, 20:80] = 200  # something placed/removed: 36% of the zone
    events = run(rules, [[]] * 5, start=2, frame=after)
    assert types(events) == ["changed"] and events[0][1].track_ids == [3]
    # a person already in the zone at start must not become part of the reference
    rules = GuardedObjectRules([shelf], RuleConfig(interaction_s=99))
    with_hand = frame.copy()
    with_hand[:100, :100] = 220
    assert run(rules, [[hand]] * 10, frame=with_hand) == []
    assert run(rules, [[]] * 5, start=1, frame=frame) == []  # nothing moved
    # untouched: the same change without a person never fires
    rules = GuardedObjectRules([shelf])
    run(rules, [[]] * 5, frame=frame)
    assert run(rules, [[]] * 20, start=1, frame=after) == []


def test_one_snapshot_per_event(tmp_path):
    sink = AlertSink(tmp_path)
    img = np.zeros((20, 20, 3), np.uint8)
    for e in (Event("removed", "desk", [7], 100.0), Event("removed", "desk", [7], 100.2)):
        sink.save_event(e, img)
    assert len(list(tmp_path.glob("*.jpg"))) == 2 and len(list(tmp_path.glob("*.json"))) == 2


@pytest.mark.skipif(not model_present("coco"), reason="run scripts/export_onnx.py coco")
def test_coco_detector_finds_person(gun_img):
    from trinetra.detectors.coco import CocoDetector

    pred = CocoDetector().predict(gun_img)
    people = [d for d in pred.detections if d.label == "person"]
    assert people and people[0].score > 0.5
    assert {d.label for d in pred.detections} <= set(CocoDetector().cfg["keep"])
