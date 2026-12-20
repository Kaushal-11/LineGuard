import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from lineguard.api.main import app  # noqa: E402

client = TestClient(app)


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
