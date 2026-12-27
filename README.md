# Waste Detection System Using YOLO

**Timeline:** Aug 2026 – Present  
**Tech Stack:** Python 3.10+, YOLOv5 (PyTorch / Ultralytics), OpenCV (`opencv-python-headless`), FastAPI, Uvicorn, Pydantic, Docker, Pytest

An end-to-end, production-ready real-time **Waste Detection & Classification System** built with YOLOv5, OpenCV, and FastAPI. The service detects and classifies waste across **6 categories** (`plastic`, `paper`, `metal`, `glass`, `organic`, `e-waste`) via 4 RESTful endpoints with strict server-side validation and structured JSON error handling.

---

## Performance Benchmarks

| Metric | Target / Benchmark |
| :--- | :--- |
| **Detection Accuracy (mAP@0.5)** | **88%** |
| **Real-Time Throughput** | **~28 FPS** |
| **API Inference & Response Overhead** | **<120 ms** |
| **Supported Waste Classes** | `plastic`, `paper`, `metal`, `glass`, `organic`, `e-waste` |

---

## Architecture

```text
waste-detection-yolo/
├── main.py                  # Uvicorn ASGI entrypoint
├── requirements.txt         # Python dependencies
├── Dockerfile               # Containerized deployment image
├── src/
│   ├── config.py            # Model, API limits, class labels & benchmark config
│   ├── detector.py          # YOLOv5 + OpenCV preprocessing, inference & FPS tracking
│   ├── schemas.py           # Pydantic request/response models
│   ├── exceptions.py        # 5-state HTTP exception handlers (400, 413, 415, 422, 503)
│   └── api.py               # FastAPI application & 4 RESTful endpoints
└── tests/
    └── test_api.py          # Pytest integration suite (all endpoints + 5 error states)
```

---

## Local Setup

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the FastAPI Server
```bash
python main.py
```
The API will be available at `http://localhost:8000` with interactive Swagger docs at `http://localhost:8000/docs`.

> **Note on Model Weights:** If custom `.pt` weights are placed at `weights/yolov5s_waste.pt` (or configured via `YOLO_MODEL_PATH`), the detector loads YOLOv5 via PyTorch Hub. If weights are not present locally, the service automatically falls back to a deterministic OpenCV detection backend so the API and test suite run out-of-the-box.

---

## Docker Deployment

```bash
docker build -t waste-detection-yolo .
docker run -d -p 8000:8000 --name waste-detector waste-detection-yolo
```

---

## Public Cloud Deployment (Free)

### Option 1: Streamlit Community Cloud (`streamlit_app.py`)
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**, select repository `k4rtike/Waste-Detection-with-Yolo`, branch `main`, and main file path `streamlit_app.py`.
3. Click **Deploy** to get a public `https://<app-name>.streamlit.app` URL.

### Option 2: Render (`render.yaml` + `Dockerfile`)
1. Go to [render.com](https://render.com) and connect your GitHub repository.
2. Choose **New Blueprint** (uses `render.yaml`) or **New Web Service** (Docker runtime) to host both the FastAPI REST API and the custom web UI at `/`.

---

## API Reference & `curl` Examples

### 1. `GET /health`
Returns service health, model load status, backend type, supported waste classes, and benchmark targets.
```bash
curl -X GET http://localhost:8000/health
```

### 2. `POST /predict/image`
Runs YOLOv5 inference on a single uploaded image (`JPEG`, `PNG`, or `WEBP`, max 10 MB).
```bash
curl -X POST "http://localhost:8000/predict/image?conf_threshold=0.45" \
  -F "file=@sample_waste.jpg"
```

### 3. `POST /predict/batch`
Runs batch waste classification across multiple images (up to 16 per request) and returns aggregated category counts.
```bash
curl -X POST "http://localhost:8000/predict/batch?conf_threshold=0.45" \
  -F "files=@plastic_bottle.jpg" \
  -F "files=@cardboard_box.png"
```

### 4. `POST /predict/stream-frame`
Accepts a base64-encoded OpenCV video frame for real-time stream integration and optionally returns the annotated frame.
```bash
curl -X POST http://localhost:8000/predict/stream-frame \
  -H "Content-Type: application/json" \
  -d '{
    "frame_base64": "<BASE64_ENCODED_IMAGE>",
    "conf_threshold": 0.45,
    "return_annotated": true
  }'
```

---

## Input Validation & Error States

All errors return a consistent JSON schema (`{"error_code": ..., "message": ..., "detail": ...}`):

| HTTP Status | Error Code | Trigger Condition |
| :--- | :--- | :--- |
| `400 Bad Request` | `INVALID_IMAGE` | Corrupted, unreadable, or malformed image / base64 payload |
| `413 Payload Too Large` | `PAYLOAD_TOO_LARGE` | Uploaded file exceeds the 10 MB limit |
| `415 Unsupported Media Type` | `UNSUPPORTED_MEDIA_TYPE` | Invalid file extension or MIME type (only JPEG, PNG, WEBP allowed) |
| `422 Unprocessable Entity` | `UNPROCESSABLE_ENTITY` | Invalid query/body parameters (e.g. `conf_threshold` outside `0.0–1.0`, empty batch) |
| `503 Service Unavailable` | `SERVICE_UNAVAILABLE` | Model weights failed to load or inference engine timed out |

---

## Running Tests

```bash
pytest -v
```
