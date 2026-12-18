"""Run TriNetra locally on a webcam, RTSP stream, video file or image.

Examples:
  python cli.py --source 0 --module weapon --show
  python cli.py --source rtsp://user:pass@cam/stream --module weapon --module fire-smoke
  python cli.py --source clip.mp4 --module fire-smoke --every 5 --save-alerts
  python cli.py --source 0 --guard laptop --zone 0.4,0.5,0.7,0.9 --show --save-alerts
  python cli.py --source 0 --zones config/zones.yaml --show
"""

import argparse
import re
import time
from dataclasses import replace
from pathlib import Path

import cv2

from trinetra.alerts import AlertSink
from trinetra.annotate import draw, draw_banner, draw_zones
from trinetra.config import load_config, resolve
from trinetra.detectors import available, get_detector
from trinetra.detectors.coco import CocoDetector, canonical
from trinetra.rules.guarded_object import GuardedObjectRules, RuleConfig
from trinetra.schemas import Prediction
from trinetra.zones import box_zone, load_zones

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BOX_MODULES = {"weapon", "fire-smoke", "faces"}  # modules that output boxes (trackable)
BANNER_S = 3.0


def parse_args():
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
    p.add_argument("--save-alerts", action="store_true", help="save alert snapshots with cooldown")
    g = p.add_argument_group("Guarded Object (video only)")
    g.add_argument("--guard", action="append", help="COCO class to guard in --zone (repeatable)")
    g.add_argument("--zone", help="x1,y1,x2,y2 box, normalised 0..1 or pixels")
    g.add_argument("--restricted", action="store_true", help="--zone raises intrusion events")
    g.add_argument("--zones", help="YAML file with zones (see config/zones.yaml)")
    args = p.parse_args()
    if (args.guard or args.restricted) and not args.zone:
        p.error("--guard/--restricted need --zone")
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

    def render(self, frame):
        view = draw(frame, self.pred)
        draw_zones(view, self.zones, {zone for _, zone, _ in self.banner})
        return draw_banner(view, [text for _, _, text in self.banner])


def main():
    args = parse_args()
    try:
        zones = build_zones(args)
    except (ValueError, KeyError) as e:
        raise SystemExit(f"Bad zone: {e}") from None
    modules = args.module or ([] if zones else ["weapon"])
    detectors = [get_detector(m) for m in modules]
    acfg = load_config()["alerts"]
    sink = (
        AlertSink(resolve(acfg["output_dir"]), acfg["cooldown_seconds"])
        if args.save_alerts
        else None
    )

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        if zones:
            raise SystemExit("Guarded Object needs a video source (it is stateful)")
        img = cv2.imread(args.source)
        if img is None:
            raise SystemExit(f"Could not read {args.source}")
        for det in detectors:
            pred = det.predict(img)
            print(pred.to_dict())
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

    frame_no, last, t0 = 0, {}, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_no % args.every == 0:
                for det in detectors:
                    pred = det.predict(frame)
                    if pred.alert:
                        what = pred.label or [f"{d.label} {d.score:.2f}" for d in pred.detections]
                        print(f"[frame {frame_no}] ALERT {det.name}: {what}")
                    if det.name in trackers:  # new tracks need a frame; alerts use raw boxes
                        pred.detections = (
                            trackers[det.name].update(pred.detections) or pred.detections
                        )
                    last[det.name] = pred
                    if sink:
                        sink.maybe_save(pred, draw(frame, pred))
                if guard:
                    ts = time.time() if live else t0 + frame_no / fps
                    events = guard.step(frame, ts)
                    for e in events:
                        print(f"[frame {frame_no}] EVENT {e.type} zone={e.zone} ids={e.track_ids}")
                    if sink and events:
                        snap = guard.render(frame)
                        for e in events:
                            print("  saved", sink.save_event(e, snap, {"frame": frame_no}))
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
