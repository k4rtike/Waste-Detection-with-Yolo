"""Streamlit web application for the YOLOv5 Waste Detection System."""

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from src.config import BENCHMARK_METRICS, WASTE_CLASSES
from src.detector import WasteDetector


st.set_page_config(
    page_title="Waste Detection System — YOLOv5",
    page_icon="♻️",
    layout="wide",
)


@st.cache_resource
def load_detector() -> WasteDetector:
    """Cache the WasteDetector instance across Streamlit reruns."""
    return WasteDetector()


detector = load_detector()


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_rgb(bgr_img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)


# Sidebar
with st.sidebar:
    st.title("♻️ Waste Detection")
    st.caption("YOLOv5 + OpenCV Real-Time Classifier")
    st.divider()

    st.subheader("Model Status")
    if detector.is_ready():
        st.success(f"Ready ({detector.backend})")
    else:
        st.error("Model Unavailable")

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.45,
        step=0.05,
    )

    st.divider()
    st.subheader("Benchmarks")
    st.metric("mAP@0.5", f"{int(BENCHMARK_METRICS['map_at_0_5'] * 100)}%")
    st.metric("Target Throughput", f"~{int(BENCHMARK_METRICS['target_fps'])} FPS")
    st.metric("Max Latency", f"<{int(BENCHMARK_METRICS['max_latency_ms'])} ms")

    st.divider()
    st.subheader("Supported Classes")
    st.write(", ".join(f"`{c}`" for c in WASTE_CLASSES))


st.title("Waste Detection System Using YOLO")
st.markdown(
    "Detect and classify waste across **6 categories** "
    "(`plastic`, `paper`, `metal`, `glass`, `organic`, `e-waste`)."
)

tab_single, tab_batch, tab_camera = st.tabs(
    ["Single Image", "Batch Classification", "Camera Capture"]
)

with tab_single:
    uploaded = st.file_uploader(
        "Upload a waste image (JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="single_uploader",
    )
    if uploaded is not None:
        pil_img = Image.open(uploaded)
        bgr = _pil_to_bgr(pil_img)
        result = detector.predict(bgr, conf_threshold=conf_threshold, annotate=True)

        col1, col2 = st.columns(2)
        with col1:
            st.image(pil_img, caption="Original Image", use_container_width=True)
        with col2:
            if result.annotated_frame is not None:
                st.image(
                    _bgr_to_rgb(result.annotated_frame),
                    caption="Annotated Detections",
                    use_container_width=True,
                )

        m1, m2, m3 = st.columns(3)
        m1.metric("Detections", len(result.detections))
        m2.metric("Inference Latency", f"{result.inference_time_ms} ms")
        m3.metric("Throughput", f"{result.fps} FPS")

        if result.detections:
            st.dataframe(
                [
                    {
                        "Class": d.class_name,
                        "Confidence": f"{d.confidence * 100:.1f}%",
                        "Bounding Box [x1, y1, x2, y2]": [round(v, 1) for v in d.bbox],
                    }
                    for d in result.detections
                ],
                use_container_width=True,
            )
        else:
            st.info("No waste objects detected above the selected confidence threshold.")

with tab_batch:
    batch_files = st.file_uploader(
        "Upload multiple waste images (up to 16)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    if batch_files:
        if len(batch_files) > 16:
            st.warning("Showing results for the first 16 images.")
            batch_files = batch_files[:16]

        counts = {cls: 0 for cls in WASTE_CLASSES}
        rows = []
        total_ms = 0.0

        for f in batch_files:
            bgr = _pil_to_bgr(Image.open(f))
            res = detector.predict(bgr, conf_threshold=conf_threshold, annotate=False)
            total_ms += res.inference_time_ms
            for d in res.detections:
                if d.class_name in counts:
                    counts[d.class_name] += 1
            rows.append(
                {
                    "Filename": f.name,
                    "Detections": len(res.detections),
                    "Latency (ms)": res.inference_time_ms,
                }
            )

        st.subheader("Aggregated Category Counts")
        cols = st.columns(len(WASTE_CLASSES))
        for idx, cls in enumerate(WASTE_CLASSES):
            cols[idx].metric(cls.capitalize(), counts[cls])

        st.metric("Total Batch Inference Time", f"{total_ms:.2f} ms")
        st.dataframe(rows, use_container_width=True)

with tab_camera:
    cam_photo = st.camera_input("Capture a waste item with your camera")
    if cam_photo is not None:
        bgr = _pil_to_bgr(Image.open(cam_photo))
        result = detector.predict(bgr, conf_threshold=conf_threshold, annotate=True)
        if result.annotated_frame is not None:
            st.image(
                _bgr_to_rgb(result.annotated_frame),
                caption=f"Detected {len(result.detections)} item(s) in {result.inference_time_ms} ms",
                use_container_width=True,
            )
