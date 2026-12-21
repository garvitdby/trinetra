"""Run TriNetra locally on a webcam, RTSP stream, video file or image.

Examples:
  python cli.py --source 0 --module weapon --show
  python cli.py --source rtsp://user:pass@cam/stream --module weapon --module fire-smoke
  python cli.py --source clip.mp4 --module fire-smoke --every 5 --save-alerts
  python cli.py --source 0 --guard laptop --zone 0.4,0.5,0.7,0.9 --show --save-alerts
  python cli.py --source 0 --zones config/zones.yaml --show
  python cli.py --source 0 --guard "cell phone" --zone 0.3,0.3,0.7,0.9 --save-alerts --notify
  python cli.py events --since 2026-12-20 --type weapon --export events.csv
  python cli.py events --summary --notify

--notify sends to ntfy and/or Telegram, configured by env vars or .env (see .env.example).
"""

import argparse
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2

from trinetra.alerts import AlertSink, Dispatcher
from trinetra.annotate import draw, draw_banner, draw_zones
from trinetra.config import load_config, load_dotenv, resolve
from trinetra.detectors import available, get_detector
from trinetra.detectors.coco import CocoDetector, canonical
from trinetra.rules.guarded_object import GuardedObjectRules, RuleConfig, Vote
from trinetra.schemas import Prediction
from trinetra.zones import box_zone, load_zones

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BOX_MODULES = {"weapon", "fire-smoke", "faces"}  # modules that output boxes (trackable)
BANNER_S = 3.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--source", default="0", help="webcam index, video/image path or RTSP URL")
    p.add_argument(
        "--module", action="append", choices=available(), help="repeatable; default: weapon"
    )
    p.add_argument("--every", type=int, default=1, help="analyse every Nth frame")
    p.add_argument("--track", action="store_true", help="ByteTrack ids for detector modules")
    p.add_argument("--show", action="store_true", help="display a window (press q to quit)")
    p.add_argument(
        "--save-alerts", action="store_true", help="save alert snapshots and log them to events.db"
    )
    p.add_argument("--no-log", action="store_true", help="with --save-alerts: skip events.db")
    p.add_argument(
        "--notify",
        action="store_true",
        help="send alerts to ntfy / Telegram (env); on exit, pending sends get up to 15 s "
        "(Ctrl+C again to skip)",
    )
    g = p.add_argument_group("Guarded Object (video only)")
    g.add_argument("--guard", action="append", help="COCO class to guard in --zone (repeatable)")
    g.add_argument("--zone", help="x1,y1,x2,y2 box, normalised 0..1 or pixels")
    g.add_argument("--restricted", action="store_true", help="--zone raises intrusion events")
    g.add_argument("--zones", help="YAML file with zones (see config/zones.yaml)")
    args = p.parse_args(argv)
    if (args.guard or args.restricted) and not args.zone:
        p.error("--guard/--restricted need --zone")
    if args.no_log and not args.save_alerts:
        p.error("--no-log only applies with --save-alerts")
    return args


def redact(source: str) -> str:
    """Hide user:password in stream URLs before printing them."""
    return re.sub(r"(://)[^/@]+@", r"\1***@", source)


def build_zones(args) -> list:
    zones = load_zones(args.zones) if args.zones else []
    if args.zone:
        box = tuple(float(v) for v in args.zone.split(","))
        if len(box) != 4:
            raise SystemExit("--zone must be x1,y1,x2,y2")
        zones.append(
            box_zone("zone", box, guard=tuple(args.guard or ()), restricted=args.restricted)
        )
    return zones


class Guard:
    """COCO detector + ByteTrack + rules engine for one video stream."""

    def __init__(self, zones, fps: int):
        from trinetra.tracking import Tracker  # needs supervision (requirements-dev.txt)

        self.zones = [replace(z, guard=tuple(canonical(c) for c in z.guard)) for z in zones]
        self.detector = CocoDetector(tuple(c for z in self.zones for c in z.guard))
        self.tracker = Tracker(fps)
        self.rule_cfg = RuleConfig.from_dict(load_config().get("guarded_object"))
        self.rules = None
        self.pred = Prediction(module="coco", alert=False)
        self.banner: list[tuple[float, str, str]] = []  # (until, zone, text)

    def step(self, frame, ts: float):
        if self.rules is None:
            h, w = frame.shape[:2]
            self.zones = [z.to_pixels(w, h) for z in self.zones]
            self.rules = GuardedObjectRules(self.zones, self.rule_cfg)
        self.pred = self.detector.predict(frame)
        self.pred.detections = self.tracker.update(self.pred.detections)
        events = self.rules.update(self.pred.detections, ts, frame)
        for e in events:
            ids = f" #{','.join(map(str, e.track_ids))}" if e.track_ids else ""
            self.banner.append((ts + BANNER_S, e.zone, f"{e.type.upper()} in {e.zone}{ids}"))
        self.banner = [b for b in self.banner if b[0] > ts]
        return events

    def info(self, zone: str) -> dict:
        z = next((z for z in self.zones if z.name == zone), None)
        return {"guard": list(z.guard)} if z and z.guard else {}

    def render(self, frame):
        view = draw(frame, self.pred)
        draw_zones(view, self.zones, {zone for _, zone, _ in self.banner})
        return draw_banner(view, [text for _, _, text in self.banner])


def events_db() -> Path:
    return resolve(load_config().get("events", {}).get("db", "alerts/events.db"))


def make_notifier():
    """A NotifyQueue over the configured channels; exits if none is configured."""
    from trinetra.notify import NotifyQueue, senders_from_env

    ncfg = load_config().get("notify", {})
    senders = senders_from_env(ncfg.get("timeout_s", 10))
    if not senders:
        raise SystemExit(
            "--notify: no channel configured. Set NTFY_TOPIC, or TELEGRAM_BOT_TOKEN and "
            "TELEGRAM_CHAT_ID, in the environment or .env (see .env.example)."
        )
    print("Notifications on:", ", ".join(s.name for s in senders))
    return NotifyQueue(senders, ncfg.get("queue", 20))


def events_main(argv) -> None:
    from trinetra.events import EventLog, export, fmt_ts, parse_time

    p = argparse.ArgumentParser(prog="cli.py events", description="List or export logged events.")
    p.add_argument("--db", help=f"default: {events_db()}")
    p.add_argument("--since", help="local date/time, e.g. 2026-12-20 or 2026-12-20T14:00")
    p.add_argument("--until", help="local date/time (exclusive)")
    p.add_argument("--type", help="event type, e.g. weapon, fire-smoke, removed, interaction")
    p.add_argument("--limit", type=int, default=50, help="0 = all (default 50)")
    p.add_argument("--export", help="write the rows to a .csv or .json file")
    p.add_argument("--summary", action="store_true", help="counts per type for one day")
    p.add_argument("--day", help="with --summary: YYYY-MM-DD (default today)")
    p.add_argument("--notify", action="store_true", help="with --summary: send it to the phone")
    args = p.parse_args(argv)
    if args.notify and not args.summary:
        p.error("--notify needs --summary")

    path = Path(args.db) if args.db else events_db()
    if not path.exists():
        raise SystemExit(f"No event log at {path} (run with --save-alerts first)")
    log = EventLog(path)
    try:
        if args.summary:
            try:
                counts = log.summary(args.day)
            except ValueError as e:
                raise SystemExit(f"Bad --day: {e}") from None
            day = args.day or time.strftime("%Y-%m-%d")
            body = ", ".join(f"{t} {n}" for t, n in counts.items()) or "no events"
            text = f"TriNetra {day}: {sum(counts.values())} events ({body})"
            print(text)
            if args.notify:
                q = make_notifier()
                q.send(text)
                q.close()
            return
        try:
            rows = log.query(
                parse_time(args.since), parse_time(args.until), args.type, args.limit or None
            )
        except ValueError as e:
            raise SystemExit(f"Bad date: {e}") from None
        if args.export:
            try:
                print(f"Wrote {len(rows)} events to {export(rows, args.export)}")
            except ValueError as e:
                raise SystemExit(str(e)) from None
            return
        if not rows:
            print("No events.")
        for r in rows:
            zone = f" zone={r['zone']}" if r["zone"] else ""
            snap = f"  {r['snapshot']}" if r["snapshot"] else ""
            print(f"{r['id']:>5}  {fmt_ts(r['ts'])}  {r['kind']:<8} {r['type']}{zone}{snap}")
    finally:
        log.close()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    load_dotenv()
    if argv[:1] == ["events"]:
        return events_main(argv[1:])
    args = parse_args(argv)
    try:
        zones = build_zones(args)
    except (ValueError, KeyError) as e:
        raise SystemExit(f"Bad zone: {e}") from None
    notifier = make_notifier() if args.notify else None  # fail fast, before loading models
    log = None
    try:
        modules = args.module or ([] if zones else ["weapon"])
        detectors = [get_detector(m) for m in modules]
        acfg, ncfg = load_config()["alerts"], load_config().get("notify", {})
        sink = AlertSink(resolve(acfg["output_dir"])) if args.save_alerts else None
        if args.save_alerts and not args.no_log:
            from trinetra.events import EventLog

            log = EventLog(events_db())
        dispatch = Dispatcher(
            sink,
            log,
            notifier,
            cooldown_s=acfg["cooldown_seconds"],
            notify_cooldown_s=ncfg.get("cooldown_s", 60),
            max_px=ncfg.get("max_px", 1280),
            source=redact(args.source),
        )
        run(args, zones, detectors, dispatch)
    finally:
        if notifier:
            try:
                notifier.close()
            except KeyboardInterrupt:  # second Ctrl+C: skip the pending sends
                print("Pending notifications dropped.")
        if log:
            log.close()


def run(args, zones, detectors, dispatch):
    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        if zones:
            raise SystemExit("Guarded Object needs a video source (it is stateful)")
        img = cv2.imread(args.source)
        if img is None:
            raise SystemExit(f"Could not read {args.source}")
        for det in detectors:
            pred = det.predict(img)
            print(pred.to_dict())
            if dispatch.active and pred.alert:
                dispatch.detector(pred, draw(img, pred))
            img = draw(img, pred)
        if args.show:
            cv2.imshow("TriNetra", img)
            cv2.waitKey(0)
        return

    live = args.source.isdigit() or "://" in args.source
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {redact(args.source)}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    trackers = {}
    if args.track:
        from trinetra.tracking import Tracker

        trackers = {
            d.name: Tracker(max(1, int(fps) // args.every))
            for d in detectors
            if d.name in BOX_MODULES
        }
    try:
        guard = Guard(zones, max(1, int(fps) // args.every)) if zones else None
    except ValueError as e:
        cap.release()
        raise SystemExit(str(e)) from None

    votes = {d.name: Vote(*v) for d in detectors if (v := getattr(d, "cfg", {}).get("vote"))}
    frame_no, last, t0 = 0, {}, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_no % args.every == 0:
                ts = time.time() if live else t0 + frame_no / fps
                for det in detectors:
                    pred = det.predict(frame)
                    if det.name in votes:  # debounce one-frame flickers; this frame must hit too
                        pred.alert = votes[det.name].update(pred.alert) and pred.alert
                    if pred.alert:
                        what = pred.label or [f"{d.label} {d.score:.2f}" for d in pred.detections]
                        print(f"[frame {frame_no}] ALERT {det.name}: {what}")
                    if dispatch.active and pred.alert:  # raw boxes: new tracks need a frame
                        dispatch.detector(pred, draw(frame, pred), ts)
                    if det.name in trackers:
                        pred.detections = (
                            trackers[det.name].update(pred.detections) or pred.detections
                        )
                    last[det.name] = pred
                if guard:
                    events = guard.step(frame, ts)
                    for e in events:
                        print(f"[frame {frame_no}] EVENT {e.type} zone={e.zone} ids={e.track_ids}")
                    if dispatch.active and events:
                        snap = guard.render(frame)
                        for e in events:
                            dispatch.rule(e, snap, {"frame": frame_no, **guard.info(e.zone)})
            if args.show:
                view = guard.render(frame) if guard else frame
                for pred in last.values():
                    view = draw(view, pred)
                cv2.imshow("TriNetra", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_no += 1
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
    print(f"Processed {frame_no} frames.")


if __name__ == "__main__":
    main()
