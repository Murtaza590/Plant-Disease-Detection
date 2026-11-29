import io
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())      # keep test logs out of the project

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:        # "with" runs start-up, so the model is loaded
        yield c


def fake_leaf(fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (40, 160, 40)).save(buf, fmt)
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_predict_returns_disease_and_confidence(client):
    classes = client.get("/model-info").json()["classes"]
    r = client.post("/predict", files={"file": ("leaf.jpg", fake_leaf(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["disease"] in classes
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top3"]) == min(3, len(classes))


def test_predict_accepts_png(client):
    r = client.post("/predict", files={"file": ("leaf.png", fake_leaf("PNG"), "image/png")})
    assert r.status_code == 200


def test_predict_rejects_non_image_type(client):
    r = client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_predict_rejects_corrupt_image(client):
    r = client.post("/predict", files={"file": ("bad.jpg", b"not really an image", "image/jpeg")})
    assert r.status_code == 400


def test_prediction_is_logged(client):
    client.post("/predict", files={"file": ("logme.jpg", fake_leaf(), "image/jpeg")})
    log = Path(os.environ["LOG_DIR"]) / "predictions.jsonl"
    assert "logme.jpg" in log.read_text()


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Plant Disease Detection" in r.text