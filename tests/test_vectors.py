"""Shared test vectors (scripts/gen_vectors.py): web/test/*.test.ts replays the same JSON
against the TypeScript port."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.gen_vectors import render, replay
from trinetra.onnx_runtime import letterbox, nms
from trinetra.yolo import decode
from trinetra.zones import box_intersection_ratio, box_overlap_ratio, point_in_polygon

VECTORS = Path(__file__).parent / "vectors"


def load(name: str) -> dict:
    return json.loads((VECTORS / name).read_text(encoding="utf-8"))


GUARDED = load("guarded_object.json")["scenarios"]
GEOMETRY = load("geometry.json")
YOLO = load("yolo_decode.json")


def test_vectors_in_sync():
    for name, text in render().items():
        assert (VECTORS / name).read_text(encoding="utf-8") == text, (
            "run: python -m scripts.gen_vectors"
        )


@pytest.mark.parametrize("sc", GUARDED, ids=lambda s: s["name"])
def test_guarded_object(sc):
    assert replay(sc) == sc["expected"]


def test_point_in_polygon():
    for c in GEOMETRY["point_in_polygon"]:
        assert point_in_polygon(tuple(c["point"]), [tuple(p) for p in c["poly"]]) is c["inside"], c


def test_overlap_ratios():
    for c in GEOMETRY["box_overlap_ratio"]:
        assert box_overlap_ratio(tuple(c["box"]), [tuple(p) for p in c["poly"]]) == pytest.approx(
            c["ratio"]
        )
    for c in GEOMETRY["box_intersection_ratio"]:
        assert box_intersection_ratio(tuple(c["a"]), tuple(c["b"])) == pytest.approx(c["ratio"])


def test_letterbox_params():
    for c in YOLO["letterbox"]:
        img = np.zeros((c["height"], c["width"], 3), np.uint8)
        _, scale, pad = letterbox(img, c["size"])
        assert scale == pytest.approx(c["scale"]) and list(pad) == c["pad"]


@pytest.mark.parametrize("case", range(len(YOLO["cases"])))
def test_decode(case):
    c = YOLO["cases"][case]
    out = np.array(YOLO["output"], np.float32)
    keep = set(c["keep_ids"]) if c["keep_ids"] is not None else None
    got = decode(
        out, YOLO["n_cls"], c["conf"], c["iou"], c["scale"], tuple(c["pad"]), c["shape"], keep
    )
    assert [[k, s, list(b)] for k, s, b in got] == c["expected"]


def test_nms_matches_opencv_semantics():
    for c in YOLO["nms"]:
        keep = nms(
            np.array(c["boxes"], np.float64), np.array(c["scores"]), c["score_thr"], c["iou_thr"]
        )
        assert keep == c["keep"], c
