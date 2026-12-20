import csv
import json
import os
from datetime import datetime

import pytest

import cli
from trinetra.config import load_dotenv
from trinetra.events import EventLog, export, parse_time


def ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "sub" / "events.db"
    log = EventLog(path)
    log.add(ts("2026-12-19T23:59:00"), "detector", "weapon", detail={"alert": True})
    log.add(ts("2026-12-20T09:00:00"), "rule", "interaction", "desk", {"track_ids": [1]})
    log.add(ts("2026-12-20T09:00:05"), "rule", "removed", "desk", snapshot=tmp_path / "a.jpg")
    log.add(ts("2026-12-20T18:30:00"), "detector", "weapon", source="0")
    log.close()
    return path


def test_query_filters(db):
    log = EventLog(db)
    assert len(log.query()) == 4
    assert [r["type"] for r in log.query(limit=2)] == ["weapon", "removed"]
    assert len(log.query(since=parse_time("2026-12-20"))) == 3
    assert len(log.query(until=parse_time("2026-12-20"))) == 1
    assert [r["zone"] for r in log.query(type="removed")] == ["desk"]
    log.close()


def test_summary(db):
    log = EventLog(db)
    assert log.summary("2026-12-20") == {"interaction": 1, "removed": 1, "weapon": 1}
    assert log.summary("2026-12-19") == {"weapon": 1}
    assert log.summary("2026-01-01") == {}
    log.close()


def test_export(db, tmp_path):
    log = EventLog(db)
    rows = log.query()
    log.close()
    data = json.loads(export(rows, tmp_path / "e.json").read_text(encoding="utf-8"))
    assert data[-1]["detail"] == {"alert": True} and data[-1]["time"] == "2026-12-19 23:59:00"
    with open(export(rows, tmp_path / "e.csv"), encoding="utf-8", newline="") as f:
        got = list(csv.DictReader(f))
    assert len(got) == 4 and got[0]["type"] == "weapon"
    with pytest.raises(ValueError):
        export(rows, tmp_path / "e.txt")


def test_cli_events(db, tmp_path, capsys):
    cli.main(["events", "--db", str(db), "--type", "removed"])
    out = capsys.readouterr().out
    assert "removed zone=desk" in out and "interaction" not in out

    cli.main(
        ["events", "--db", str(db), "--since", "2026-12-20", "--export", str(tmp_path / "x.csv")]
    )
    assert "Wrote 3 events" in capsys.readouterr().out

    cli.main(["events", "--db", str(db), "--summary", "--day", "2026-12-20"])
    assert "2026-12-20: 3 events (interaction 1, removed 1, weapon 1)" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="No event log"):
        cli.main(["events", "--db", str(tmp_path / "none.db")])
    with pytest.raises(SystemExit, match="Bad date"):
        cli.main(["events", "--db", str(db), "--since", "yesterday"])


def test_cli_notify_needs_a_channel(db, monkeypatch):
    for k in ("NTFY_TOPIC", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    with pytest.raises(SystemExit, match="no channel configured"):
        cli.main(["events", "--db", str(db), "--summary", "--notify"])


def test_load_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_bytes(
        b'\xef\xbb\xbf# comment\nTRINETRA_T1=new\nexport TRINETRA_T2="quoted value"\n'
        b"TRINETRA_T3=keep\nnot a pair\n"
    )
    monkeypatch.setenv("TRINETRA_T3", "already")
    for k in ("TRINETRA_T1", "TRINETRA_T2"):
        monkeypatch.delenv(k, raising=False)
    load_dotenv(env)
    assert os.environ["TRINETRA_T1"] == "new"
    assert os.environ["TRINETRA_T2"] == "quoted value"
    assert os.environ["TRINETRA_T3"] == "already"
    for k in ("TRINETRA_T1", "TRINETRA_T2"):
        monkeypatch.delenv(k)


def test_cli_rejects_no_log_without_save_alerts():
    with pytest.raises(SystemExit):
        cli.parse_args(["--no-log"])
