"""Configuration for the YOLOv5 Waste Detection System and FastAPI service."""

from dataclasses import dataclass, field
import os
from typing import Dict, FrozenSet, List, Tuple


WASTE_CLASSES: List[str] = [
    "plastic",
    "paper",
    "metal",
    "glass",
    "organic",
    "e-waste",
]

# BGR color palette for OpenCV bounding box rendering
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "plastic": (255, 165, 0),   # Blue-ish orange in BGR -> (0, 165, 255)
    "paper": (200, 200, 50),
    "metal": (180, 180, 180),
    "glass": (255, 255, 0),
    "organic": (50, 205, 50),
    "e-waste": (0, 69, 255),
}

BENCHMARK_METRICS: Dict[str, float] = {
    "map_at_0_5": 0.88,
    "target_fps": 28.0,
    "max_latency_ms": 120.0,
}


@dataclass(frozen=True)
class ModelConfig:
    """Model and inference pipeline configuration."""

    model_path: str = field(
        default_factory=lambda: os.getenv("YOLO_MODEL_PATH", "weights/yolov5s_waste.pt")
    )
    hub_repo: str = field(
        default_factory=lambda: os.getenv("YOLO_HUB_REPO", "ultralytics/yolov5")
    )
    hub_model: str = field(
        default_factory=lambda: os.getenv("YOLO_HUB_MODEL", "yolov5s")
    )
    input_size: int = 640
    default_confidence: float = 0.45
    iou_threshold: float = 0.45
    inference_timeout_sec: float = 5.0
    allow_fallback_detector: bool = field(
        default_factory=lambda: os.getenv("ALLOW_FALLBACK_DETECTOR", "true").lower() == "true"
    )
    classes: Tuple[str, ...] = tuple(WASTE_CLASSES)


@dataclass(frozen=True)
class APIConfig:
    """FastAPI service and input validation configuration."""

    title: str = "Waste Detection System Using YOLO"
    description: str = (
        "Real-time waste detection and classification API powered by YOLOv5 and OpenCV "
        "across 6 waste categories."
    )
    version: str = "1.0.0"
    max_upload_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_batch_size: int = 16
    allowed_extensions: FrozenSet[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
    allowed_mime_types: FrozenSet[str] = frozenset(
        {"image/jpeg", "image/png", "image/webp"}
    )


model_config = ModelConfig()
api_config = APIConfig()
