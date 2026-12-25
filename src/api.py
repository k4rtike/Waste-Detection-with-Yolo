"""FastAPI application and RESTful endpoints for the Waste Detection System."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from src.config import BENCHMARK_METRICS, WASTE_CLASSES, api_config, model_config
from src.detector import InferenceResult, WasteDetector
from src.exceptions import (
    InvalidImageError,
    ModelUnavailableError,
    PayloadTooLargeError,
    UnprocessableParameterError,
    UnsupportedMediaTypeError,
    register_exception_handlers,
)
from src.schemas import (
    BatchImageResult,
    BatchPredictionResponse,
    DetectionItem,
    HealthResponse,
    ImagePredictionResponse,
    StreamFrameRequest,
    StreamFrameResponse,
)


def _to_detection_items(result: InferenceResult) -> List[DetectionItem]:
    """Convert internal Detection dataclasses into Pydantic response items."""
    return [
        DetectionItem(
            class_id=det.class_id,
            class_name=det.class_name,
            confidence=det.confidence,
            bbox=det.bbox,
        )
        for det in result.detections
    ]


def create_app(detector_instance: Optional[WasteDetector] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title=api_config.title,
        description=api_config.description,
        version=api_config.version,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(application)
    application.state.detector = detector_instance or WasteDetector()

    static_dir = Path(__file__).resolve().parent.parent / "static"
    if static_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @application.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            return FileResponse(str(static_dir / "index.html"))

    def get_detector() -> WasteDetector:
        return application.state.detector

    def _validate_conf_threshold(conf_threshold: Optional[float]) -> Optional[float]:
        if conf_threshold is not None and not (0.0 <= conf_threshold <= 1.0):
            raise UnprocessableParameterError(
                message="Confidence threshold must be between 0.0 and 1.0.",
                detail={"conf_threshold": conf_threshold},
            )
        return conf_threshold

    async def _validate_and_decode_upload(upload: UploadFile) -> np.ndarray:
        filename = upload.filename or ""
        ext = Path(filename).suffix.lower()
        content_type = (upload.content_type or "").lower()

        ext_valid = ext in api_config.allowed_extensions if ext else False
        mime_valid = content_type in api_config.allowed_mime_types if content_type else False

        if not (ext_valid and (mime_valid or not content_type)):
            raise UnsupportedMediaTypeError(
                detail={"filename": filename, "content_type": upload.content_type}
            )

        raw_bytes = await upload.read()
        if len(raw_bytes) > api_config.max_upload_size_bytes:
            raise PayloadTooLargeError(
                message=(
                    f"File '{filename}' exceeds max size of "
                    f"{api_config.max_upload_size_bytes // (1024 * 1024)} MB."
                ),
                detail={"size_bytes": len(raw_bytes), "max_bytes": api_config.max_upload_size_bytes},
            )

        frame = WasteDetector.decode_image_bytes(raw_bytes)
        if frame is None:
            raise InvalidImageError(
                message=f"Could not decode image file '{filename}'.",
                detail={"filename": filename},
            )
        return frame

    async def _run_inference(
        detector: WasteDetector,
        frame: np.ndarray,
        conf_threshold: Optional[float],
        annotate: bool = False,
    ) -> InferenceResult:
        if not detector.is_ready():
            raise ModelUnavailableError(
                message="Detection model weights are not loaded.",
                detail={"backend": detector.backend},
            )
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    detector.predict,
                    frame,
                    conf_threshold,
                    annotate,
                ),
                timeout=model_config.inference_timeout_sec,
            )
        except asyncio.TimeoutError as exc:
            raise ModelUnavailableError(
                message="Inference engine timed out.",
                detail={"timeout_sec": model_config.inference_timeout_sec},
            ) from exc
        except RuntimeError as exc:
            raise ModelUnavailableError(message=str(exc)) from exc

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check(
        detector: WasteDetector = Depends(get_detector),
    ) -> HealthResponse:
        """Return service health, model readiness, and supported waste classes."""
        ready = detector.is_ready()
        return HealthResponse(
            status="healthy" if ready else "degraded",
            model_loaded=ready,
            backend=detector.backend,
            classes=list(WASTE_CLASSES),
            benchmarks=dict(BENCHMARK_METRICS),
        )

    @application.post(
        "/predict/image",
        response_model=ImagePredictionResponse,
        tags=["Prediction"],
    )
    async def predict_image(
        file: UploadFile = File(...),
        conf_threshold: Optional[float] = Query(default=None),
        detector: WasteDetector = Depends(get_detector),
    ) -> ImagePredictionResponse:
        """Run YOLOv5 waste detection on a single uploaded image."""
        _validate_conf_threshold(conf_threshold)
        frame = await _validate_and_decode_upload(file)
        result = await _run_inference(detector, frame, conf_threshold, annotate=False)
        items = _to_detection_items(result)
        return ImagePredictionResponse(
            filename=file.filename,
            image_width=result.image_width,
            image_height=result.image_height,
            detections=items,
            total_detections=len(items),
            inference_time_ms=result.inference_time_ms,
            fps=result.fps,
        )

    @application.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["Prediction"],
    )
    async def predict_batch(
        files: Optional[List[UploadFile]] = File(default=None),
        conf_threshold: Optional[float] = Query(default=None),
        detector: WasteDetector = Depends(get_detector),
    ) -> BatchPredictionResponse:
        """Run waste detection across multiple uploaded images and aggregate counts."""
        _validate_conf_threshold(conf_threshold)
        if not files:
            raise UnprocessableParameterError(
                message="Batch request must contain at least one image file.",
                detail={"files_count": 0},
            )
        if len(files) > api_config.max_batch_size:
            raise UnprocessableParameterError(
                message=f"Batch size exceeds maximum of {api_config.max_batch_size} images.",
                detail={"files_count": len(files), "max_batch_size": api_config.max_batch_size},
            )

        aggregated_counts: Dict[str, int] = {cls: 0 for cls in WASTE_CLASSES}
        batch_results: List[BatchImageResult] = []
        total_time_ms = 0.0

        for upload in files:
            frame = await _validate_and_decode_upload(upload)
            result = await _run_inference(detector, frame, conf_threshold, annotate=False)
            items = _to_detection_items(result)
            for item in items:
                if item.class_name in aggregated_counts:
                    aggregated_counts[item.class_name] += 1
            total_time_ms += result.inference_time_ms
            batch_results.append(
                BatchImageResult(
                    filename=upload.filename or "unnamed",
                    detections=items,
                    total_detections=len(items),
                    inference_time_ms=result.inference_time_ms,
                )
            )

        return BatchPredictionResponse(
            results=batch_results,
            total_images=len(batch_results),
            aggregated_counts=aggregated_counts,
            total_inference_time_ms=round(total_time_ms, 2),
        )

    @application.post(
        "/predict/stream-frame",
        response_model=StreamFrameResponse,
        tags=["Prediction"],
    )
    async def predict_stream_frame(
        payload: StreamFrameRequest,
        detector: WasteDetector = Depends(get_detector),
    ) -> StreamFrameResponse:
        """Run real-time waste detection on a base64-encoded video frame."""
        _validate_conf_threshold(payload.conf_threshold)
        frame = WasteDetector.decode_base64_frame(payload.frame_base64)
        if frame is None:
            raise InvalidImageError(
                message="Invalid or corrupted base64 image frame.",
            )

        result = await _run_inference(
            detector,
            frame,
            payload.conf_threshold,
            annotate=payload.return_annotated,
        )
        items = _to_detection_items(result)
        annotated_b64 = (
            WasteDetector.encode_frame_base64(result.annotated_frame)
            if payload.return_annotated and result.annotated_frame is not None
            else None
        )

        return StreamFrameResponse(
            image_width=result.image_width,
            image_height=result.image_height,
            detections=items,
            total_detections=len(items),
            inference_time_ms=result.inference_time_ms,
            fps=result.fps,
            annotated_frame_base64=annotated_b64,
        )

    return application


app = create_app()
