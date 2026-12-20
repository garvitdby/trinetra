import base64

from fastapi.testclient import TestClient

from api.main import app, cfg
from tests.conftest import FIXTURES, needs_models

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_cors_allows_only_configured_origins():
    evil = "https://evil.example"
    assert evil not in cfg["cors_origins"]
    r = client.get("/health", headers={"Origin": evil})
    assert "access-control-allow-origin" not in r.headers
    preflight = {"Access-Control-Request-Method": "POST"}
    assert (
        client.options("/detect/weapon", headers={**preflight, "Origin": evil}).status_code == 400
    )
    for origin in cfg["cors_origins"]:
        r = client.get("/health", headers={"Origin": origin})
        assert r.headers["access-control-allow-origin"] == origin


def test_modules_excludes_faces():
    assert "faces" not in client.get("/modules").json()["modules"]


def test_unknown_module_404():
    r = client.post("/detect/faces", files={"file": ("a.jpg", b"x", "image/jpeg")})
    assert r.status_code == 404


def test_bad_image_415():
    r = client.post("/detect/weapon", files={"file": ("a.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 415


def test_too_large_413():
    r = client.post(
        "/detect/weapon", files={"file": ("a.jpg", b"0" * (5 * 1024 * 1024 + 10), "image/jpeg")}
    )
    assert r.status_code == 413


@needs_models
def test_detect_weapon_with_annotation():
    with open(FIXTURES / "weapon_gun.jpg", "rb") as f:
        r = client.post(
            "/detect/weapon?annotate=true", files={"file": ("gun.jpg", f, "image/jpeg")}
        )
    body = r.json()
    assert r.status_code == 200 and body["alert"] is True
    assert body["detections"][0]["label"] == "gun"
    assert base64.b64decode(body["annotated_jpeg_base64"])[:2] == b"\xff\xd8"


@needs_models
def test_detect_accident_is_experimental():
    with open(FIXTURES / "accident.jpg", "rb") as f:
        r = client.post("/detect/accident", files={"file": ("acc.jpg", f, "image/jpeg")})
    body = r.json()
    assert r.status_code == 200 and body["label"] == "Accident" and body["experimental"] is True


@needs_models
def test_detect_fire_smoke_quiet_on_non_fire_image():
    """No fire in the gun photo (top fire score ~0.26, threshold 0.4)."""
    with open(FIXTURES / "weapon_gun.jpg", "rb") as f:
        r = client.post("/detect/fire-smoke", files={"file": ("gun.jpg", f, "image/jpeg")})
    body = r.json()
    assert r.status_code == 200 and body["module"] == "fire-smoke"
    assert body["detections"] == [] and body["alert"] is False and body["experimental"] is False
