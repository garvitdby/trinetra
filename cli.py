"""Run TriNetra locally on a webcam, RTSP stream, video file or image.

Examples:
  python cli.py --source 0 --module weapon --show
  python cli.py --source rtsp://user:pass@cam/stream --module weapon --module fire-smoke
  python cli.py --source clip.mp4 --module fire-smoke --every 5 --save-alerts
"""

import argparse
from pathlib import Path

import cv2

from trinetra.alerts import AlertSink
from trinetra.annotate import draw
from trinetra.config import load_config, resolve
from trinetra.detectors import available, get_detector

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BOX_MODULES = {"weapon", "faces"}  # modules that output boxes (trackable)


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
    return p.parse_args()


def main():
    args = parse_args()
    modules = args.module or ["weapon"]
    detectors = [get_detector(m) for m in modules]
    acfg = load_config()["alerts"]
    sink = (
        AlertSink(resolve(acfg["output_dir"]), acfg["cooldown_seconds"])
        if args.save_alerts
        else None
    )

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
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

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {args.source}")
    trackers = {}
    if args.track:
        from trinetra.tracking import Tracker

        fps = int(cap.get(cv2.CAP_PROP_FPS) or 25)
        trackers = {
            d.name: Tracker(max(1, fps // args.every)) for d in detectors if d.name in BOX_MODULES
        }

    frame_no, last = 0, {}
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
                    if (
                        det.name in trackers
                    ):  # new tracks need a frame to confirm; alerts use raw detections
                        pred.detections = (
                            trackers[det.name].update(pred.detections) or pred.detections
                        )
                    last[det.name] = pred
                    if sink:
                        sink.maybe_save(pred, draw(frame, pred))
            if args.show:
                view = frame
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
