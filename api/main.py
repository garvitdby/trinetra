"""TriNetra inference API. Uploads are decoded in memory and never written to disk."""

import base64

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from trinetra import __version__
from trinetra.annotate import draw
from trinetra.config import load_config
from trinetra.detectors import available, get_detector

cfg = load_config()["api"]
MAX_BYTES = cfg["max_upload_mb"] * 1024 * 1024

app = FastAPI(
    title="TriNetra API",
    version=__version__,
    description="Weapon, fire/smoke and accident detection. Decision support only.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg["cors_origins"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/modules")
def modules():
    return {"modules": available()}


@app.post("/detect/{module}")
async def detect(module: str, file: UploadFile = File(...), annotate: bool = Query(False)):
    if module not in available():
        raise HTTPException(404, f"Unknown module '{module}'. Available: {available()}")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image larger than {cfg['max_upload_mb']} MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(415, "Could not decode image (use JPEG, PNG or WebP)")

    pred = get_detector(module).predict(img)
    body = pred.to_dict()
    if annotate:
        ok, jpg = cv2.imencode(".jpg", draw(img, pred), [cv2.IMWRITE_JPEG_QUALITY, 85])
        body["annotated_jpeg_base64"] = base64.b64encode(jpg.tobytes()).decode() if ok else None
    return body
