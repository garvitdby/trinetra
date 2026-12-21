import cv2
import numpy as np
import pytest

from scripts.make_demo import read_frames, write_webp

Image = pytest.importorskip("PIL.Image")


def _clip(path, n=20, fps=20, size=(320, 240)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), i * 10, np.uint8))
    w.release()


def test_samples_crops_and_resizes(tmp_path):
    src = tmp_path / "c.avi"
    _clip(src)  # 1 s at 20 fps
    frames = read_frames(src, start=0.25, dur=0.5, fps=10, width=100, crop=(0, 0, 200, 100))
    assert len(frames) == 5
    assert frames[0].shape == (50, 100, 3)


def test_writes_animated_webp_and_poster(tmp_path):
    src = tmp_path / "c.avi"
    _clip(src)
    out = tmp_path / "demo.webp"
    poster = write_webp(read_frames(src, fps=10), out)
    with Image.open(out) as im:
        assert im.n_frames == 10
    assert poster.name == "demo-poster.webp" and poster.exists()
