"""Pydantic request and response schemas for the Waste Detection API."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Structured JSON error response returned across all HTTP failure states."""

    error_code: str
    message: str
    detail: Optional[Any] = None


class HealthResponse(BaseModel):
    """Service health and model readiness response."""

    status: str
    model_loaded: bool
    backend: str
    classes: List[str]
    benchmarks: Dict[str, float]


class DetectionItem(BaseModel):
    """Single detected waste object in an image or frame."""

    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: List[float] = Field(..., min_length=4, max_length=4)


class ImagePredictionResponse(BaseModel):
    """Response for single-image waste detection."""

    filename: Optional[str] = None
    image_width: int
    image_height: int
    detections: List[DetectionItem]
    total_detections: int
    inference_time_ms: float
    fps: float


class BatchImageResult(BaseModel):
    """Per-image detection summary inside a batch prediction response."""

    filename: str
    detections: List[DetectionItem]
    total_detections: int
    inference_time_ms: float


class BatchPredictionResponse(BaseModel):
    """Response for multi-image batch waste detection with aggregated counts."""

    results: List[BatchImageResult]
    total_images: int
    aggregated_counts: Dict[str, int]
    total_inference_time_ms: float


class StreamFrameRequest(BaseModel):
    """JSON payload for real-time base64 video frame detection."""

    frame_base64: str = Field(..., min_length=1)
    conf_threshold: Optional[float] = None
    return_annotated: bool = False


class StreamFrameResponse(BaseModel):
    """Response for real-time base64 video frame detection."""

    image_width: int
    image_height: int
    detections: List[DetectionItem]
    total_detections: int
    inference_time_ms: float
    fps: float
    annotated_frame_base64: Optional[str] = None
