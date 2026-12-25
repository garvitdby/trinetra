"""Write tests/vectors/*.json: shared test cases for the Python code and its TypeScript port.

  python -m scripts.gen_vectors

The inputs are defined here and the expected values come from the Python code (and OpenCV for
NMS). tests/test_vectors.py fails if the files are stale; web/test/*.test.ts replays them against
the TS port. After changing the rules on purpose, rerun this, then port the change to web/src.
"""

import json

import cv2
import numpy as np

from scripts.fetch_models import ROOT
from trinetra.onnx_runtime import letterbox
from trinetra.rules.guarded_object import GuardedObjectRules, RuleConfig
from trinetra.schemas import Detection
from trinetra.yolo import decode
from trinetra.zones import box_intersection_ratio, box_overlap_ratio, parse_zone, point_in_polygon

OUT = ROOT / "tests" / "vectors"

# -- Guarded Object ---------------------------------------------------------------------------
LAPTOP = ["laptop", 0.9, [150, 150, 250, 250], 1]
HAND = ["person", 0.9, [200, 50, 400, 400], 7]  # overlaps the laptop
FAR = ["person", 0.9, [500, 0, 600, 300], 8]
DESK = {"name": "desk", "box": [100, 100, 300, 300], "guard": ["laptop"]}
LOBBY = {"name": "lobby", "box": [0, 0, 1000, 1000]}
BAG = ["backpack", 0.8, [20, 20, 80, 80], 3]
COVER = ["person", 0.9, [120, 120, 280, 400], 9]  # stands in front of the laptop, hiding it
REMOTE = ["remote", 0.5, [155, 150, 255, 245], 4]  # the same laptop, mislabelled
LAPTOP_A = ["laptop", 0.9, [110, 110, 190, 190], 1]
LAPTOP_B = ["laptop", 0.9, [210, 210, 290, 290], 2]


def seg(n: int, *dets) -> dict:
    """`n` frames with the same detections ([label, score, box, track_id])."""
    return {"repeat": n, "dets": list(dets)}


def scenarios() -> list[dict]:
    return [
        {"name": "interaction_under_1s", "zones": [DESK], "frames": [seg(5, LAPTOP, HAND)]},
        {"name": "interaction_after_1s", "zones": [DESK], "frames": [seg(15, LAPTOP, HAND)]},
        {"name": "far_person_no_interaction", "zones": [DESK], "frames": [seg(30, LAPTOP, FAR)]},
        {
            "name": "flicker_debounced",  # touching on 1 frame in 3: never a 3-of-5 vote
            "zones": [DESK],
            "frames": [seg(1, LAPTOP, HAND) if i % 3 == 0 else seg(1, LAPTOP) for i in range(40)],
        },
        {"name": "removed_after_missing", "zones": [DESK], "frames": [seg(30, LAPTOP), seg(40)]},
        {"name": "removed_needs_seen_first", "zones": [DESK], "frames": [seg(10, LAPTOP), seg(50)]},
        {
            "name": "removed_blames_toucher",
            "config": {"interaction_s": 99},
            "zones": [DESK],
            "frames": [seg(25, LAPTOP), seg(5, LAPTOP, HAND), seg(40, FAR)],
        },
        {
            "name": "removed_forgets_old_toucher",
            "config": {"interaction_s": 99, "touch_memory_s": 10},
            "zones": [DESK],
            "frames": [seg(5, LAPTOP, HAND), seg(600, LAPTOP), seg(40)],
        },
        {
            "name": "hidden_behind_person_not_removed",  # person hides it for 5 s, then steps away
            "config": {"interaction_s": 99},
            "zones": [DESK],
            "frames": [seg(30, LAPTOP), seg(50, COVER), seg(30, LAPTOP)],
        },
        {
            "name": "removed_once_spot_is_visible",  # taken while hidden: fires 3 s after they leave
            "config": {"interaction_s": 99},
            "zones": [DESK],
            "frames": [seg(30, LAPTOP), seg(20, COVER), seg(40)],
        },
        {
            "name": "one_of_two_removed",
            "zones": [DESK],
            "frames": [seg(30, LAPTOP_A, LAPTOP_B), seg(40, LAPTOP_A)],
        },
        {
            "name": "object_added_later_then_removed",  # the zone learns the second laptop after 2 s
            "zones": [DESK],
            "frames": [seg(30, LAPTOP_A), seg(30, LAPTOP_A, LAPTOP_B), seg(40, LAPTOP_A)],
        },
        {
            "name": "brief_extra_detection_not_learned",  # a 1 s false second box is never expected
            "zones": [DESK],
            "frames": [seg(30, LAPTOP_A), seg(10, LAPTOP_A, LAPTOP_B), seg(40, LAPTOP_A)],
        },
        {
            "name": "removed_after_flickering_detection",  # phone demo: 1.5 s, 2 s gap, 1.6 s, taken
            "zones": [DESK],
            "frames": [seg(15, LAPTOP), seg(20), seg(8, LAPTOP), seg(8, REMOTE), seg(50)],
        },
        {
            "name": "long_gap_restarts_seen_count",
            "zones": [DESK],
            "frames": [seg(15, LAPTOP), seg(40), seg(15, LAPTOP), seg(50)],
        },
        {
            "name": "relabelled_object_not_removed",  # still there, only the label changed
            "zones": [DESK],
            "frames": [seg(30, LAPTOP), seg(60, REMOTE), seg(20, LAPTOP)],
        },
        {
            "name": "removed_leaves_other_object_elsewhere",
            "zones": [DESK],
            "frames": [seg(30, LAPTOP, BAG), seg(40, BAG)],
        },
        {
            "name": "cooldown_suppresses_duplicates",
            "config": {"cooldown_s": 5},
            "zones": [DESK],
            "frames": [seg(80, LAPTOP, HAND)],
        },
        {
            "name": "loitering",
            "config": {"loiter_s": 3, "cooldown_s": 60},
            "zones": [LOBBY],
            "frames": [seg(50, FAR)],
        },
        {
            "name": "new_track_each_frame_never_loiters",
            "config": {"loiter_s": 3},
            "zones": [LOBBY],
            "frames": [seg(1, ["person", 0.9, FAR[2], 100 + i]) for i in range(50)],
        },
        {
            "name": "intrusion_only_in_restricted_zone",
            "zones": [
                {"name": "door", "box": [450, 0, 700, 400], "restricted": True},
                {"name": "hall", "box": [450, 0, 700, 400]},
            ],
            "frames": [seg(5), seg(5, FAR)],
        },
        {
            "name": "polygon_zone_and_untracked_person",
            "config": {"loiter_s": 1},
            "zones": [
                {
                    "name": "tri",
                    "points": [[0, 0], [400, 0], [0, 400]],
                    "restricted": True,
                    "guard": ["backpack"],
                }
            ],
            "frames": [
                seg(25, BAG),
                seg(15, BAG, ["person", 0.7, [0, 0, 120, 200], None]),
                seg(40),
            ],
        },
    ]


def replay(sc: dict) -> list[dict]:
    """Run one scenario through GuardedObjectRules at sc["fps"]; return its events."""
    rules = GuardedObjectRules(
        [parse_zone(z) for z in sc["zones"]], RuleConfig.from_dict(sc["config"])
    )
    i, out = 0, []
    for s in sc["frames"]:
        dets = [Detection(label, score, tuple(box), tid) for label, score, box, tid in s["dets"]]
        for _ in range(s["repeat"]):
            for e in rules.update(dets, i * (1 / sc["fps"])):
                out.append({"frame": i, "type": e.type, "zone": e.zone, "track_ids": e.track_ids})
            i += 1
    return out


def guarded_object() -> dict:
    out = []
    for sc in scenarios():
        sc = {"name": sc["name"], "fps": 10, "config": sc.get("config", {}), **sc}
        sc["expected"] = replay(sc)
        out.append(sc)
    return {"scenarios": out}


# -- geometry ---------------------------------------------------------------------------------
SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]
U_SHAPE = [[0, 0], [3, 0], [3, 3], [2, 3], [2, 1], [1, 1], [1, 3], [0, 3]]
TRI = [[0, 0], [10, 0], [0, 10]]


def _poly(p):
    return [tuple(v) for v in p]


def geometry() -> dict:
    points = (
        (SQUARE, [[5, 5], [0, 0], [10, 5], [5, 10], [10.01, 5], [-1, 5], [5, 11]]),
        (U_SHAPE, [[0.5, 2], [1.5, 2], [1.5, 1], [2.5, 2.5], [1.5, 0.5]]),
        (TRI, [[4, 4], [5, 5], [6, 6], [0, 10]]),
    )
    overlaps = (
        ([0, 0, 10, 10], SQUARE),
        ([5, 5, 15, 15], SQUARE),
        ([20, 20, 30, 30], SQUARE),
        ([0, 0, 10, 10], TRI),
        ([0, 0, 3, 3], U_SHAPE),
        ([5, 5, 5, 9], SQUARE),  # zero-area box
    )
    boxes = (
        ([0, 0, 10, 10], [5, 0, 20, 10]),
        ([0, 0, 10, 10], [0, 0, 10, 10]),
        ([0, 0, 10, 10], [10, 0, 20, 10]),  # touching edges only
        ([0, 0, 10, 10], [2, 2, 4, 4]),
    )
    return {
        "point_in_polygon": [
            {"point": pt, "poly": poly, "inside": point_in_polygon(tuple(pt), _poly(poly))}
            for poly, pts in points
            for pt in pts
        ],
        "box_overlap_ratio": [
            {"box": b, "poly": poly, "ratio": box_overlap_ratio(tuple(b), _poly(poly))}
            for b, poly in overlaps
        ],
        "box_intersection_ratio": [
            {"a": a, "b": b, "ratio": box_intersection_ratio(tuple(a), tuple(b))} for a, b in boxes
        ],
    }


# -- letterbox, decode, NMS -------------------------------------------------------------------
ANCHORS = [  # cx, cy, w, h, class, score
    (320, 320, 100, 100, 0, 0.90),
    (325, 322, 100, 100, 0, 0.80),  # overlaps the first, same class: suppressed
    (325, 322, 100, 100, 1, 0.70),  # same place, other class: kept (per-class NMS)
    (100, 100, 40, 40, 2, 0.55),
    (102, 101, 60, 30, 2, 0.55),  # same score, same class, IoU ~0.55: suppressed
    (600, 300, 120, 80, 1, 0.39),  # below conf
    (630, 100, 80, 80, 0, 0.60),  # crosses the right edge: clipped
    (40, 300, 80, 80, 2, 0.40),  # exactly conf: dropped (cv2 keeps score > thr)
    (400, 500, 50, 50, 1, 0.45),
    (420, 500, 50, 50, 1, 0.44),  # IoU ~0.43 with previous: kept at iou 0.45
    (200, 600, 30, 30, 0, 0.95),  # below the image after unpadding: zero height
    (200, 600, 30, 30, 0, 0.95),  # exact duplicate, same score
]
NMS_CASES = (  # boxes (xyxy), scores, score_thr, iou_thr
    ([[0, 0, 10, 10], [4.6, 0, 14.6, 10]], [0.9, 0.8], 0.0, 0.4),  # float boxes, IoU 0.37
    ([[0, 0, 10, 10]], [0.4], 0.4, 0.4),  # score == thr: dropped
    ([[0, 0, 10, 0], [100, 100, 110, 100]], [0.9, 0.8], 0.0, 0.4),  # two empty boxes collide
    ([[0, 0, 10, 0], [0, 0, 10, 10]], [0.9, 0.8], 0.0, 0.4),
    ([[0, 0, 10, 10], [50, 50, 60, 60], [100, 0, 105, 5]], [0.5, 0.5, 0.6], 0.0, 0.4),  # ties
    ([[0, 0, 10, 10], [0, 0, 10, 5]], [0.9, 0.8], 0.0, 0.5),  # IoU == thr: kept
)


def yolo_decode() -> dict:
    sizes = ((640, 480), (1280, 720), (480, 640), (1920, 1080), (333, 777), (641, 481), (100, 100))
    lb = []
    for w, h in sizes:
        _, scale, pad = letterbox(np.zeros((h, w, 3), np.uint8), 640)
        lb.append({"width": w, "height": h, "size": 640, "scale": scale, "pad": list(pad)})

    n_cls = 3
    rng = np.random.default_rng(6)
    out = np.zeros((4 + n_cls, len(ANCHORS)), np.float32)
    for i, (cx, cy, bw, bh, c, s) in enumerate(ANCHORS):
        out[:4, i] = (cx, cy, bw, bh)
        out[4 + c, i] = s
        out[4 + (c + 1) % n_cls, i] = float(rng.uniform(0, 0.2))  # a weaker runner-up class

    cases = []
    for shape, keep_ids in (((480, 640), None), ((720, 1280), None), ((480, 640), [0, 2])):
        _, scale, pad = letterbox(np.zeros((*shape, 3), np.uint8), 640)
        keep = set(keep_ids) if keep_ids else None
        res = decode(out, n_cls, 0.4, 0.45, scale, pad, shape, keep)
        cases.append(
            {
                "shape": list(shape),
                "scale": scale,
                "pad": list(pad),
                "conf": 0.4,
                "iou": 0.45,
                "keep_ids": keep_ids,
                "expected": [[c, s, list(b)] for c, s, b in res],
            }
        )

    nms_cases = []
    for boxes, scores, thr, iou in NMS_CASES:
        xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
        keep = [int(i) for i in np.array(cv2.dnn.NMSBoxes(xywh, scores, thr, iou)).flatten()]
        nms_cases.append(
            {"boxes": boxes, "scores": scores, "score_thr": thr, "iou_thr": iou, "keep": keep}
        )
    return {
        "letterbox": lb,
        "n_cls": n_cls,
        "output": [[float(v) for v in row] for row in out],
        "cases": cases,
        "nms": nms_cases,
    }


def render() -> dict[str, str]:
    files = {
        "guarded_object.json": guarded_object(),
        "geometry.json": geometry(),
        "yolo_decode.json": yolo_decode(),
    }
    return {name: json.dumps(obj, indent=1) + "\n" for name, obj in files.items()}


def main():
    OUT.mkdir(exist_ok=True)
    for name, text in render().items():
        (OUT / name).write_bytes(text.encode())
        print(f"Wrote {(OUT / name).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
