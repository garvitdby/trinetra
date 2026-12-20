import threading
import time
import urllib.error

import numpy as np
import pytest

from trinetra import notify
from trinetra.alerts import AlertSink, Dispatcher, detector_text, jpeg_bytes
from trinetra.notify import NotifyQueue, NtfySender, TelegramSender, senders_from_env
from trinetra.rules.guarded_object import Event
from trinetra.schemas import Detection, Prediction

TOKEN = "123456:SECRET-bot-token"


@pytest.fixture
def sent(monkeypatch):
    """Capture every urllib request instead of touching the network."""
    reqs = []
    monkeypatch.setattr(notify, "_post", lambda req, timeout: reqs.append(req))
    return reqs


def test_ntfy_photo(sent):
    NtfySender("my-topic", "https://ntfy.example/", token="tk").send("WEAPON gun 0.82 · x", b"JPG")
    (req,) = sent
    assert req.full_url == "https://ntfy.example/my-topic"
    assert req.get_method() == "PUT"
    assert req.data == b"JPG"
    h = {k.lower(): v for k, v in req.header_items()}
    assert h["message"] == "WEAPON gun 0.82 ? x"  # ASCII-safe header
    assert h["filename"] == "event.jpg"
    assert h["authorization"] == "Bearer tk"


def test_ntfy_header_strips_control_chars(sent):
    NtfySender("t").send("REMOVED in desk\r\nX-Evil: 1", b"JPG")
    (req,) = sent
    assert req.get_header("Message") == "REMOVED in desk  X-Evil: 1"


def test_ntfy_text_no_token(sent):
    NtfySender("t").send("hello")
    (req,) = sent
    assert req.full_url == "https://ntfy.sh/t"
    assert req.get_method() == "POST" and req.data == b"hello"
    assert "authorization" not in {k.lower() for k, _ in req.header_items()}


def test_telegram_photo_and_text(sent):
    tg = TelegramSender(TOKEN, "42")
    tg.send("REMOVED in desk", b"\xff\xd8JPEGDATA")
    tg.send("summary")
    photo, text = sent
    assert photo.full_url.endswith(f"bot{TOKEN}/sendPhoto")
    assert photo.get_header("Content-type").startswith("multipart/form-data; boundary=")
    assert b'name="chat_id"\r\n\r\n42\r\n' in photo.data
    assert b'name="caption"\r\n\r\nREMOVED in desk\r\n' in photo.data
    assert b'filename="event.jpg"' in photo.data and b"\xff\xd8JPEGDATA" in photo.data
    assert text.full_url.endswith("/sendMessage")
    assert b'"chat_id": "42"' in text.data and b'"text": "summary"' in text.data


def test_senders_from_env(capsys):
    assert senders_from_env(env={}) == []
    only_token = senders_from_env(env={"TELEGRAM_BOT_TOKEN": TOKEN})
    assert only_token == [] and "skipped" in capsys.readouterr().out
    both = senders_from_env(
        env={"NTFY_TOPIC": "t", "TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "1"}
    )
    assert [s.name for s in both] == ["ntfy", "telegram"]


def test_queue_failure_is_redacted_and_never_raises(monkeypatch):
    def boom(req, timeout):
        raise urllib.error.URLError(f"cannot reach {req.full_url}")

    monkeypatch.setattr(notify, "_post", boom)
    logs = []
    q = NotifyQueue([TelegramSender(TOKEN, "1")], log=logs.append)
    q.send("x")
    q.close()
    assert any("telegram notification failed" in m for m in logs)
    assert not any(TOKEN in m for m in logs)


class Slow:
    name = "slow"

    def __init__(self):
        self.gate = threading.Event()
        self.got = []

    def send(self, text, jpeg=None):
        self.gate.wait(5)
        self.got.append(text)


def test_queue_drops_oldest_and_flushes():
    s = Slow()
    logs = []
    q = NotifyQueue([s], maxsize=2, log=logs.append)
    q.send("a")  # taken by the worker, which blocks on the gate
    for _ in range(500):  # wait until the worker holds "a"
        if not q.q.qsize():
            break
        time.sleep(0.01)
    for t in "bcd":
        q.send(t)  # queue holds 2: "b" is dropped
    s.gate.set()
    q.close()
    assert s.got == ["a", "c", "d"]
    assert any("dropped" in m for m in logs)
    assert not q.thread.is_alive()


class FakeLog:
    def __init__(self):
        self.rows = []

    def add(self, *args):
        self.rows.append(args)


class FakeNotifier:
    def __init__(self):
        self.msgs = []

    def send(self, text, jpeg=None):
        self.msgs.append((text, jpeg))


def gun(alert=True):
    return Prediction(
        module="weapon",
        alert=alert,
        detections=[
            Detection("gun", 0.82, (1, 1, 5, 5)),
            Detection("knife", 0.9, (1, 1, 5, 5), experimental=True),
        ],
    )


def test_detector_text():
    assert detector_text(gun()) == "WEAPON gun 0.82"
    cls = Prediction(module="accident", alert=True, label="Accident", scores={"Accident": 0.7})
    assert detector_text(cls) == "ACCIDENT Accident 0.70"


def test_dispatcher_cooldown(tmp_path):
    img = np.zeros((20, 30, 3), np.uint8)
    log, note = FakeLog(), FakeNotifier()
    d = Dispatcher(AlertSink(tmp_path), log, note, cooldown_s=10, notify_cooldown_s=60, source="0")
    assert d.detector(gun(), img, now=100)
    assert not d.detector(gun(), img, now=105)
    assert not d.detector(gun(alert=False), img, now=200)
    assert d.detector(gun(), img, now=111)  # saved and logged, but no second push within 60 s
    assert d.detector(gun(), img, now=161)
    assert len(log.rows) == 3 and len(note.msgs) == 2
    assert note.msgs[0][0].startswith("WEAPON gun 0.82 - ")
    assert note.msgs[0][1][:2] == b"\xff\xd8"  # JPEG
    assert log.rows[0][1:3] == ("detector", "weapon") and log.rows[0][-1] == "0"
    assert len(list(tmp_path.glob("weapon_*.jpg"))) == 3

    for _ in range(2):  # rules events carry their own cooldown: all pass
        d.rule(Event("removed", "desk", [3], 120.0), img, {"guard": ["cell_phone"]})
    assert [r[2] for r in log.rows[3:]] == ["removed", "removed"]
    assert note.msgs[-1][0].startswith("REMOVED in desk #3 - ")
    assert log.rows[-1][4] == {"track_ids": [3], "guard": ["cell_phone"]}


def test_dispatcher_parts_off():
    img = np.zeros((10, 10, 3), np.uint8)
    note = FakeNotifier()
    d = Dispatcher(notifier=note)
    assert d.detector(gun(), img)
    d.rule(Event("intrusion", "door", [], 1.0), img)
    assert len(note.msgs) == 2
    Dispatcher().rule(Event("intrusion", "door", [], 1.0), img)  # nothing on: no error


def test_dispatcher_reuses_small_snapshot(tmp_path):
    img = np.full((40, 60, 3), 128, np.uint8)
    note = FakeNotifier()
    Dispatcher(AlertSink(tmp_path), notifier=note).detector(gun(), img, now=1)
    (saved,) = tmp_path.glob("*.jpg")
    assert note.msgs[0][1] == saved.read_bytes()  # encoded once, sent as saved


def test_jpeg_bytes_shrinks():
    import cv2

    big = np.zeros((3000, 4000, 3), np.uint8)
    out = cv2.imdecode(np.frombuffer(jpeg_bytes(big, 1280), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == (960, 1280)
