import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# --- Page Configuration ---
st.set_page_config(
    page_title="Cocoa Disease Detector", page_icon="🍫", layout="wide"
)

# --- Class Metadata & Recommendations ---
DISEASE_INFO = {
    "blackpod": {
        "severity": "High",
        "description": (
            "Caused by Phytophthora species. Appears as brown/black lesions"
            " that spread rapidly across the pod."
        ),
        "action": (
            "Harvest and destroy infected pods immediately. Apply recommended"
            " copper-based fungicides and improve farm drainage/shade"
            " management."
        ),
    },
    "frostypod": {
        "severity": "High",
        "description": (
            "Caused by Moniliophthora roreri. Characterized by swelling and a"
            " dense white/cream fungal powder on the pod surface."
        ),
        "action": (
            "Remove infected pods carefully without shaking spores loose, bury"
            " them, and prune trees to improve airflow."
        ),
    },
    "mirid": {
        "severity": "Moderate to High",
        "description": (
            "Insect damage caused by sap-sucking mirids (capsids), leaving dark"
            " circular lesions that can invite secondary fungal infections."
        ),
        "action": (
            "Monitor pest thresholds and apply targeted, approved insecticides"
            " during peak mirid activity."
        ),
    },
    "healthy": {
        "severity": "None",
        "description": "The cocoa pod shows no visible signs of disease or pest damage.",
        "action": "Continue routine farm maintenance and regular monitoring.",
    },
}


# --- Model Loading ---
@st.cache_resource
def load_model(model_path: str):
    """Loads and caches the YOLO11 model to avoid reloading on every UI interaction."""
    return YOLO(model_path)


# --- Sidebar Controls ---
st.sidebar.header("Model Settings")
model_path = st.sidebar.text_input("Model Weights Path", value="model/yolo11_cocoa_best.pt")
conf_threshold = st.sidebar.slider(
    "Confidence Threshold", min_value=0.10, max_value=1.00, value=0.40, step=0.05
)
iou_threshold = st.sidebar.slider(
    "IoU Threshold (NMS)", min_value=0.10, max_value=1.00, value=0.45, step=0.05
)

try:
    model = load_model(model_path)
    st.sidebar.success("Model loaded successfully!")
except Exception as e:
    st.sidebar.error(f"Error loading model: {e}")
    st.stop()

# --- Main UI ---
st.title("🍫 Cocoa Pod Disease Detection")
st.write(
    "Upload an image of a cocoa pod to detect **Black Pod**, **Frosty Pod**,"
    " **Mirid damage**, or confirm if it is **Healthy**."
)

uploaded_file = st.file_uploader(
    "Choose a cocoa pod image...", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    # Load image with PIL
    image = Image.open(uploaded_file).convert("RGB")

    # Run YOLO11 Inference
    with st.spinner("Analyzing cocoa pod..."):
        results = model.predict(
            source=image, conf=conf_threshold, iou=iou_threshold
        )
        result = results[0]

    # Plot bounding boxes (Ultralytics returns a BGR numpy array)
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # Display Original vs Annotated Images side-by-side
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detection Results")
        st.image(annotated_rgb, use_container_width=True)

    # --- Detection Breakdown ---
    st.divider()
    st.subheader("Diagnostic Summary")

    boxes = result.boxes
    if len(boxes) == 0:
        st.warning(
            "No cocoa pods or diseases detected at the current confidence"
            " threshold. Try lowering the confidence slider in the sidebar."
        )
    else:
        detections = []
        detected_classes = set()

        for box in boxes:
            cls_id = int(box.cls[0].item())
            cls_name = model.names[cls_id]
            conf_score = float(box.conf[0].item())

            detected_classes.add(cls_name.lower())
            detections.append({
                "Detected Class": cls_name,
                "Confidence": f"{conf_score * 100:.1f}%",
            })

        # Show summary table of all bounding boxes
        df_detections = pd.DataFrame(detections)
        st.dataframe(df_detections, use_container_width=True, hide_index=True)

        # Show actionable agronomic insights for each unique class found
        st.subheader("Recommended Actions")
        for cls_key in detected_classes:
            # Normalize class name lookup (handles slight casing/spacing differences)
            normalized_key = cls_key.replace(" ", "").lower()
            info = DISEASE_INFO.get(normalized_key)

            if info:
                if normalized_key == "healthy":
                    st.success(f"**{cls_key.title()}**: {info['description']}")
                else:
                    with st.expander(
                        f"⚠️ {cls_key.title()} (Severity: {info['severity']})",
                        expanded=True,
                    ):
                        st.write(f"**Description:** {info['description']}")
                        st.write(f"**Management:** {info['action']}")