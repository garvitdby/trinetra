"""Turn a screen recording into a small animated WebP for the README and portfolio.

    python -m scripts.make_demo in.mp4 --out docs/demo.webp --start 2 --dur 12 --crop 0,80,1280,720

Writes <out> and <out stem>-poster.webp (first frame). Needs Pillow (requirements-dev).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def read_frames(
    src: Path,
    start: float = 0.0,
    dur: float | None = None,
    fps: float = 10.0,
    width: int = 720,
    crop: tuple[int, int, int, int] | None = None,
) -> list[np.ndarray]:
    """RGB frames sampled at `fps` from [start, start + dur), cropped then resized to `width`."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[np.ndarray] = []
    next_t = start
    end = None if dur is None else start + dur
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / src_fps
        i += 1
        if t + 1e-9 < next_t:
            continue
        if end is not None and t >= end:
            break
        next_t += 1.0 / fps
        if crop:
            x, y, w, h = crop
            frame = frame[y : y + h, x : x + w]
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit("no frames in the chosen range")
    return frames


def write_webp(frames: list[np.ndarray], out: Path, fps: float = 10.0, quality: int = 60) -> Path:
    from PIL import Image

    out.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(
        out,
        format="WEBP",
        save_all=True,
        append_images=imgs[1:],
        duration=round(1000 / fps),
        loop=0,
        quality=quality,
        method=6,
    )
    poster = out.with_name(f"{out.stem}-poster.webp")
    imgs[0].save(poster, format="WEBP", quality=75, method=6)
    return poster


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/demo.webp"))
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--dur", type=float, help="seconds (default: to the end)")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--quality", type=int, default=60)
    p.add_argument("--crop", help="x,y,w,h in source pixels")
    a = p.parse_args()
    crop = tuple(int(v) for v in a.crop.split(",")) if a.crop else None
    if crop is not None and len(crop) != 4:
        raise SystemExit("--crop needs x,y,w,h")
    frames = read_frames(a.src, a.start, a.dur, a.fps, a.width, crop)
    poster = write_webp(frames, a.out, a.fps, a.quality)
    h, w = frames[0].shape[:2]
    print(
        f"{a.out}: {len(frames)} frames {w}x{h}, {a.out.stat().st_size / 1e6:.2f} MB; poster {poster}"
    )


if __name__ == "__main__":
    main()
