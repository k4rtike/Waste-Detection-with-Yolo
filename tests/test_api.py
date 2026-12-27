"""Integration and unit tests for all 4 FastAPI endpoints and 5 HTTP error states."""

import base64
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.api import create_app
from src.config import WASTE_CLASSES, ModelConfig
from src.detector import WasteDetector


def _make_test_image_bytes(ext: str = ".jpg", width: int = 320, height: int = 240) -> bytes:
    """Generate a synthetic BGR image with geometric shapes for contour detection."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (220, 220, 220)
    cv2.rectangle(img, (30, 30), (140, 140), (0, 140, 255), -1)
    cv2.circle(img, (220, 130), 50, (40, 180, 60), -1)
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def client() -> TestClient:
    """Return a TestClient wired to a fresh WasteDetector in fallback mode."""
    app = create_app(WasteDetector())
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Endpoint Happy-Path Tests (4 endpoints)
# ---------------------------------------------------------------------------


def test_frontend_index_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Waste Detection System" in resp.text


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["classes"] == WASTE_CLASSES
    assert data["benchmarks"]["map_at_0_5"] == 0.88
    assert data["benchmarks"]["target_fps"] == 28.0
    assert data["benchmarks"]["max_latency_ms"] == 120.0


def test_predict_image_endpoint(client: TestClient) -> None:
    img_bytes = _make_test_image_bytes(".jpg")
    resp = client.post(
        "/predict/image?conf_threshold=0.4",
        files={"file": ("bottle.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["filename"] == "bottle.jpg"
    assert data["image_width"] == 320
    assert data["image_height"] == 240
    assert data["total_detections"] == len(data["detections"])
    assert data["total_detections"] >= 1
    assert data["inference_time_ms"] > 0
    assert data["fps"] > 0
    for det in data["detections"]:
        assert det["class_name"] in WASTE_CLASSES
        assert 0.0 <= det["confidence"] <= 1.0
        assert len(det["bbox"]) == 4


def test_predict_batch_endpoint(client: TestClient) -> None:
    img1 = _make_test_image_bytes(".png")
    img2 = _make_test_image_bytes(".webp")
    resp = client.post(
        "/predict/batch",
        files=[
            ("files", ("item1.png", img1, "image/png")),
            ("files", ("item2.webp", img2, "image/webp")),
        ],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_images"] == 2
    assert len(data["results"]) == 2
    assert set(data["aggregated_counts"].keys()) == set(WASTE_CLASSES)
    assert sum(data["aggregated_counts"].values()) == sum(
        r["total_detections"] for r in data["results"]
    )
    assert data["total_inference_time_ms"] > 0


def test_predict_stream_frame_endpoint(client: TestClient) -> None:
    img_bytes = _make_test_image_bytes(".jpg")
    b64_str = base64.b64encode(img_bytes).decode("utf-8")

    # Without annotated frame
    resp = client.post(
        "/predict/stream-frame",
        json={"frame_base64": b64_str, "return_annotated": False},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["annotated_frame_base64"] is None
    assert data["total_detections"] >= 1

    # With annotated frame
    resp_ann = client.post(
        "/predict/stream-frame",
        json={"frame_base64": f"data:image/jpeg;base64,{b64_str}", "return_annotated": True},
    )
    assert resp_ann.status_code == 200
    ann_data = resp_ann.json()
    assert ann_data["annotated_frame_base64"] is not None
    decoded = WasteDetector.decode_base64_frame(ann_data["annotated_frame_base64"])
    assert decoded is not None
    assert decoded.shape[:2] == (240, 320)


# ---------------------------------------------------------------------------
# 2. HTTP Error State Tests (5 failure states: 400, 413, 415, 422, 503)
# ---------------------------------------------------------------------------


def test_400_corrupted_image_and_bad_base64(client: TestClient) -> None:
    resp_img = client.post(
        "/predict/image",
        files={"file": ("corrupt.jpg", b"not-a-valid-jpeg-stream", "image/jpeg")},
    )
    assert resp_img.status_code == 400
    assert resp_img.json()["error_code"] == "INVALID_IMAGE"

    resp_stream = client.post(
        "/predict/stream-frame",
        json={"frame_base64": "!!!not_valid_base64!!!"},
    )
    assert resp_stream.status_code == 400
    assert resp_stream.json()["error_code"] == "INVALID_IMAGE"


def test_413_payload_too_large(client: TestClient) -> None:
    oversized = b"\xff\xd8\xff" + b"0" * (10 * 1024 * 1024 + 128)
    resp = client.post(
        "/predict/image",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert resp.status_code == 413
    assert resp.json()["error_code"] == "PAYLOAD_TOO_LARGE"


def test_415_unsupported_media_type(client: TestClient) -> None:
    resp = client.post(
        "/predict/image",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 415
    assert resp.json()["error_code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_422_invalid_parameters_and_empty_batch(client: TestClient) -> None:
    img_bytes = _make_test_image_bytes(".jpg")

    # Confidence threshold > 1.0
    resp_high = client.post(
        "/predict/image?conf_threshold=1.5",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert resp_high.status_code == 422
    assert resp_high.json()["error_code"] == "UNPROCESSABLE_ENTITY"

    # Confidence threshold < 0.0 on stream-frame
    b64_str = base64.b64encode(img_bytes).decode("utf-8")
    resp_low = client.post(
        "/predict/stream-frame",
        json={"frame_base64": b64_str, "conf_threshold": -0.1},
    )
    assert resp_low.status_code == 422
    assert resp_low.json()["error_code"] == "UNPROCESSABLE_ENTITY"

    # Empty batch
    resp_empty = client.post("/predict/batch")
    assert resp_empty.status_code == 422
    assert resp_empty.json()["error_code"] == "UNPROCESSABLE_ENTITY"


def test_503_model_unavailable_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Case 1: Model weights missing and fallback disabled
    unloaded_detector = WasteDetector(
        ModelConfig(model_path="weights/nonexistent.pt", allow_fallback_detector=False)
    )
    unloaded_client = TestClient(create_app(unloaded_detector))

    health_resp = unloaded_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "degraded"
    assert health_resp.json()["model_loaded"] is False

    img_bytes = _make_test_image_bytes(".jpg")
    resp_unavail = unloaded_client.post(
        "/predict/image",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert resp_unavail.status_code == 503
    assert resp_unavail.json()["error_code"] == "SERVICE_UNAVAILABLE"

    # Case 2: Inference timeout
    slow_detector = WasteDetector()

    def _slow_predict(*_args, **_kwargs):
        time.sleep(0.25)

    monkeypatch.setattr(slow_detector, "predict", _slow_predict)
    monkeypatch.setattr("src.api.model_config", ModelConfig(inference_timeout_sec=0.05))
    timeout_client = TestClient(create_app(slow_detector))
    resp_timeout = timeout_client.post(
        "/predict/image",
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert resp_timeout.status_code == 503
    assert resp_timeout.json()["error_code"] == "SERVICE_UNAVAILABLE"


# ---------------------------------------------------------------------------
# 3. Web Security Hardening Tests
# ---------------------------------------------------------------------------


def test_security_headers_present(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    csp = resp.headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp
    assert "object-src 'none'" in csp


def test_filename_path_traversal_sanitized(client: TestClient) -> None:
    img_bytes = _make_test_image_bytes(".jpg")
    resp = client.post(
        "/predict/image",
        files={"file": ("../../etc/evil.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    assert resp.json()["filename"] == "evil.jpg"


def test_stream_frame_oversized_payload_rejected(client: TestClient) -> None:
    oversized_b64 = "A" * (15 * 1024 * 1024)
    resp = client.post(
        "/predict/stream-frame",
        json={"frame_base64": oversized_b64},
    )
    assert resp.status_code == 413
    assert resp.json()["error_code"] == "PAYLOAD_TOO_LARGE"
