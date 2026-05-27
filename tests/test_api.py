"""
Integration tests for the FastAPI endpoints.
Run: pytest tests/test_api.py -v
"""
import io
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)

MOCK_PREDICT = {"label": "cat", "confidence": 0.87}


def make_image_bytes(color=(255, 100, 50)) -> bytes:
    img = Image.fromarray(np.full((64, 64, 3), color, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@patch("app.model.predict", return_value=MOCK_PREDICT)
@patch("app.model.load_model", return_value=None)
@patch("app.model.is_loaded", return_value=True)
def test_health(mock_loaded, mock_load, mock_predict):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@patch("app.model.predict", return_value=MOCK_PREDICT)
@patch("app.model.load_model", return_value=None)
def test_predict_jpeg(mock_load, mock_predict):
    image_bytes = make_image_bytes()
    resp = client.post(
        "/predict",
        files={"file": ("test.jpg", image_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["label"] in {"cat", "dog"}
    assert 0.0 <= data["confidence"] <= 1.0


@patch("app.model.predict", return_value=MOCK_PREDICT)
@patch("app.model.load_model", return_value=None)
def test_predict_unsupported_type(mock_load, mock_predict):
    resp = client.post(
        "/predict",
        files={"file": ("doc.pdf", b"fake-pdf", "application/pdf")},
    )
    assert resp.status_code == 415
