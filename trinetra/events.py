"""Local SQLite event log (alerts/events.db by default). Stays on this device."""

import csv
import json
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

COLUMNS = ("id", "ts", "kind", "type", "zone", "detail", "snapshot", "source")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    type TEXT NOT NULL,
    zone TEXT,
    detail TEXT,
    snapshot TEXT,
    source TEXT
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
"""


def parse_time(value: str | None) -> float | None:
    """'2026-12-20' or '2026-12-20T14:03' (local time) -> epoch seconds."""
    return None if not value else datetime.fromisoformat(value).timestamp()


def fmt_ts(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


class EventLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def add(
        self,
        ts: float,
        kind: str,
        type: str,
        zone: str | None = None,
        detail: dict | None = None,
        snapshot: str | Path | None = None,
        source: str | None = None,
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO events (ts, kind, type, zone, detail, snapshot, source)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ts,
                kind,
                type,
                zone,
                json.dumps(detail) if detail else None,
                str(snapshot) if snapshot else None,
                source,
            ),
        )
        self.db.commit()
        return cur.lastrowid

    def query(
        self,
        since: float | None = None,
        until: float | None = None,
        type: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        sql, args = "SELECT * FROM events WHERE 1=1", []
        if since is not None:
            sql += " AND ts >= ?"
            args.append(since)
        if until is not None:
            sql += " AND ts < ?"
            args.append(until)
        if type:
            sql += " AND type = ?"
            args.append(type)
        sql += " ORDER BY ts DESC, id DESC"
        if limit:
            sql += " LIMIT ?"
            args.append(limit)
        return [dict(r) for r in self.db.execute(sql, args)]

    def summary(self, day: str | None = None) -> dict[str, int]:
        """Counts per event type for one local day (default: today)."""
        start = datetime.fromisoformat(day) if day else datetime.now()
        start = start.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        rows = self.db.execute(
            "SELECT type, COUNT(*) FROM events WHERE ts >= ? AND ts < ?"
            " GROUP BY type ORDER BY COUNT(*) DESC, type",
            (start.timestamp(), end.timestamp()),
        )
        return {t: n for t, n in rows}

    def close(self) -> None:
        self.db.close()


def export(rows: list[dict], path: str | Path) -> Path:
    """Write rows as CSV or JSON, chosen by the file extension."""
    path = Path(path)
    out = [{**r, "time": fmt_ts(r["ts"])} for r in rows]
    if path.suffix.lower() == ".json":
        for r in out:
            r["detail"] = json.loads(r["detail"]) if r["detail"] else None
        path.write_bytes(json.dumps(out, indent=2).encode("utf-8"))
    elif path.suffix.lower() == ".csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["time", *COLUMNS])
            w.writeheader()
            w.writerows(out)
    else:
        raise ValueError("export path must end in .csv or .json")
    return path
