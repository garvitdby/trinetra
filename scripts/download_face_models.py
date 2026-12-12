"""Download OpenCV Zoo YuNet + SFace (Apache-2.0) into models/onnx for the local-only faces module."""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trinetra.config import load_config, models_dir  # noqa: E402

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
URLS = {
    "detector": f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "recognizer": f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

if __name__ == "__main__":
    cfg = load_config()["faces"]
    out = models_dir()
    out.mkdir(parents=True, exist_ok=True)
    for key, url in URLS.items():
        dest = out / cfg[key]
        if dest.exists():
            print("exists:", dest)
            continue
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
        print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
