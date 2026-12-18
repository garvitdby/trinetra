import numpy as np
import pytest

from tests.conftest import needs_models
from trinetra.alerts import AlertSink
from trinetra.annotate import draw
from trinetra.config import ROOT, load_config, models_dir
from trinetra.detectors import available, get_detector
from trinetra.onnx_runtime import letterbox, nms
from trinetra.schemas import Detection, Prediction


def test_config_paths_are_relative():
    cfg = load_config()
    assert not any(
        str(v).startswith(("D:", "C:")) for v in (cfg["models_dir"], cfg["faces"]["gallery_dir"])
    )
    assert models_dir().is_relative_to(ROOT)


def test_faces_hidden_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_FACES", raising=False)
    assert available() == ["weapon", "fire-smoke", "accident"]
    with pytest.raises(KeyError):
        get_detector("faces")


def test_letterbox_keeps_aspect():
    img = np.zeros((100, 200, 3), np.uint8)
    out, scale, (px, py) = letterbox(img, 640)
    assert out.shape == (640, 640, 3) and scale == 3.2 and (px, py) == (0, 160)


def test_nms_suppresses_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7], np.float32), 0.5, 0.45)
    assert sorted(keep) == [0, 2]


def test_alert_cooldown(tmp_path):
    sink = AlertSink(tmp_path, cooldown_s=10)
    pred = Prediction(module="weapon", alert=True, detections=[Detection("gun", 0.9, (1, 1, 5, 5))])
    img = np.zeros((10, 10, 3), np.uint8)
    assert sink.maybe_save(pred, img, now=100) is not None
    assert sink.maybe_save(pred, img, now=105) is None
    assert sink.maybe_save(pred, img, now=111) is not None
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_draw_returns_copy():
    img = np.zeros((50, 50, 3), np.uint8)
    out = draw(
        img,
        Prediction(module="weapon", alert=True, detections=[Detection("gun", 0.9, (5, 5, 40, 40))]),
    )
    assert out.any() and not img.any()


@needs_models
def test_weapon_detects_gun(gun_img):
    pred = get_detector("weapon").predict(gun_img)
    assert pred.alert
    top = max(pred.detections, key=lambda d: d.score)
    assert top.label == "gun" and top.score > 0.7
    h, w = gun_img.shape[:2]
    assert 0 <= top.box[0] < top.box[2] <= w and 0 <= top.box[1] < top.box[3] <= h


@needs_models
def test_weapon_blank_image_is_quiet():
    pred = get_detector("weapon").predict(np.full((480, 640, 3), 127, np.uint8))
    assert not pred.detections and not pred.alert


@needs_models
def test_accident_classifier(accident_img):
    pred = get_detector("accident").predict(accident_img)
    assert pred.label == "Accident" and pred.alert
    assert abs(sum(pred.scores.values()) - 1) < 1e-3


@needs_models
def test_accident_is_experimental(accident_img):
    assert get_detector("accident").predict(accident_img).experimental
    assert not get_detector("weapon").predict(accident_img).experimental


@needs_models
@pytest.mark.parametrize("color", [0, 127, 255])
def test_fire_smoke_flat_frames_are_quiet(color):
    pred = get_detector("fire-smoke").predict(np.full((480, 640, 3), color, np.uint8))
    assert not pred.detections and not pred.alert


@needs_models
def test_fire_smoke_boxes_are_valid(accident_img):
    pred = get_detector("fire-smoke").predict(accident_img)
    h, w = accident_img.shape[:2]
    for d in pred.detections:
        assert d.label in {"smoke", "fire"} and 0 <= d.box[0] <= d.box[2] <= w


def test_experimental_class_never_alerts(monkeypatch):
    det = get_detector("weapon")
    knife = Detection("knife", 0.9, (1, 1, 5, 5), experimental=True)
    gun = Detection("gun", 0.8, (6, 6, 9, 9))
    img = np.zeros((10, 10, 3), np.uint8)
    monkeypatch.setattr(det, "raw", lambda bgr, conf=None: [knife])
    pred = det.predict(img)
    assert pred.detections == [knife] and not pred.alert
    monkeypatch.setattr(det, "raw", lambda bgr, conf=None: [knife, gun])
    assert det.predict(img).alert


def test_knife_is_configured_experimental():
    assert load_config()["weapon"]["experimental_classes"] == ["knife"]


def test_faces_recognize_gallery_image(monkeypatch):
    """Local-only: each gallery photo should match its own name. Skips without models or photos."""
    import cv2

    from trinetra.config import resolve
    from trinetra.detectors.faces import FaceRecognizer

    monkeypatch.setenv("ENABLE_FACES", "1")
    rec = FaceRecognizer()
    if not (models_dir() / rec.cfg["recognizer"]).exists() or not rec.gallery:
        pytest.skip("face models or gallery photos not present")
    photo = next(
        p for p in resolve(rec.cfg["gallery_dir"]).glob("*") if p.suffix.lower() in {".jpg", ".png"}
    )
    labels = [d.label for d in rec.predict(cv2.imread(str(photo))).detections]
    assert any(label != "Unknown" for label in labels)


@needs_models
def test_rejects_non_bgr():
    with pytest.raises(ValueError):
        get_detector("weapon").predict(np.zeros((10, 10), np.uint8))


def test_tracker_keeps_experimental_flag():
    pytest.importorskip("supervision")
    from trinetra.tracking import Tracker

    tracker = Tracker(fps=10)
    dets = [
        Detection("knife", 0.9, (10, 10, 50, 50), experimental=True),
        Detection("gun", 0.8, (100, 100, 160, 160)),
    ]
    for _ in range(3):  # ByteTrack confirms tracks after a few frames
        out = tracker.update(dets)
    assert {(d.label, d.experimental) for d in out} == {("knife", True), ("gun", False)}
    assert all(d.track_id is not None for d in out)
