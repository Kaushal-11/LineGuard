import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("PIL")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from lineguard.api.main import app, get_detector  # noqa: E402
from lineguard.detection.onnx_detector import Box  # noqa: E402


class FakeDetector:
    def __call__(self, img, conf=0.25, iou=0.5):
        h, w = img.shape[:2]
        boxes = [Box("scratches", 0.9, (0.0, 0.0, w / 2, h / 2))]
        return [b for b in boxes if b.confidence > conf], {"inference": 1.0}


app.dependency_overrides[get_detector] = FakeDetector
client = TestClient(app)


def png_bytes(w=200, h=100):
    buf = io.BytesIO()
    Image.new("L", (w, h), 128).save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ask_validates_input():
    assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_inspect_rejects_bad_mode():
    r = client.post(
        "/inspect", params={"mode": "nope"}, files={"image": ("a.jpg", b"123", "image/jpeg")}
    )
    assert r.status_code == 422


def test_inspect_returns_detections():
    r = client.post("/inspect", files={"image": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["image_size"] == [200, 100]
    [det] = body["detections"]
    assert det["cls"] == "scratches"
    assert det["xyxy"] == [0.0, 0.0, 100.0, 50.0]
    assert "scratches" in det["query"]
    assert "inference" in body["timings_ms"]


def test_inspect_conf_filters():
    r = client.post(
        "/inspect", params={"conf": 0.95}, files={"image": ("a.png", png_bytes(), "image/png")}
    )
    assert r.json()["detections"] == []


def test_inspect_rejects_non_image():
    r = client.post("/inspect", files={"image": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_inspect_anomaly_not_available():
    r = client.post(
        "/inspect", params={"mode": "anomaly"}, files={"image": ("a.png", png_bytes(), "image/png")}
    )
    assert r.status_code == 501
