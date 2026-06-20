"""
app.py
Streamlit web demo for Plant Disease Detection
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ─────────────────────────────────────────────────────────────
# 🔥 VERY IMPORTANT FIX FOR KERAS 3 (Lambda deserialization)
# ─────────────────────────────────────────────────────────────
try:
    import keras
    keras.config.enable_unsafe_deserialization()
except Exception:
    pass
# ─────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import src.models.transfer_learning  # ensures custom layer registration
from src.evaluation.gradcam import GradCAM, overlay_gradcam

MODEL_DIR = ROOT / "outputs" / "models"
CLASS_FILE = MODEL_DIR / "class_names.txt"

BACKBONE_KEYS = ["efficientnetb0", "resnet50", "mobilenetv2", "custom_cnn"]

# ─────────────────────────────────────────────────────────────
# Streamlit Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌿 Plant Disease AI",
    page_icon="🌱",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────
# Model Loader (FIXED)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model weights...")
def load_model(backbone_key: str):

    candidates = (
        list(MODEL_DIR.glob(f"{backbone_key}*.keras")) +
        list(MODEL_DIR.glob(f"{backbone_key}*.h5")) +
        list(MODEL_DIR.glob("plant_disease_final.keras")) +
        list(MODEL_DIR.glob("plant_disease_final.h5"))
    )

    if not candidates:
        return None

    model_path = str(candidates[0])

    try:
        # 🔥 Explicitly allow Lambda deserialization
        model = tf.keras.models.load_model(
            model_path,
            safe_mode=False
        )
        return model

    except Exception as e:
        st.error(f"Model loading failed:\n{e}")
        return None


# ─────────────────────────────────────────────────────────────
# Class Loader
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_class_names():
    if CLASS_FILE.exists():
        return CLASS_FILE.read_text().splitlines()
    return ["Healthy", "Early Blight", "Late Blight"]


# ─────────────────────────────────────────────────────────────
# Image Preprocessing
# ─────────────────────────────────────────────────────────────
def preprocess_image(pil_img: Image.Image, size: int = 224):
    img = np.array(pil_img.convert("RGB"))
    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 255.0
    return img, np.expand_dims(img, axis=0)


# ─────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────
st.title("🌿 Plant Disease Detection AI")

class_names = load_class_names()

uploaded = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    pil_img = Image.open(uploaded)
    st.image(pil_img, caption="Uploaded Image", use_column_width=True)

    display_img, model_input = preprocess_image(pil_img)

    backbone_key = st.selectbox(
        "Select Model",
        BACKBONE_KEYS
    )

    model = load_model(backbone_key)

    if model is None:
        st.warning("No trained model found. Running demo mode.")
        rng = np.random.default_rng(42)
        proba = rng.dirichlet(np.ones(len(class_names)))
    else:
        with st.spinner("Running inference..."):
            proba = model.predict(model_input, verbose=0)[0]

    top_indices = np.argsort(proba)[::-1][:3]

    st.subheader("Top Predictions")

    for i, idx in enumerate(top_indices, 1):
        st.write(
            f"**#{i} — {class_names[idx]}** : {proba[idx]*100:.2f}%"
        )
        st.progress(float(proba[idx]))

    # Grad-CAM
    if model is not None:
        try:
            st.subheader("Grad-CAM Heatmap")
            gcam = GradCAM(model)
            heatmap = gcam.compute_heatmap(model_input, int(top_indices[0]))
            overlay = overlay_gradcam(display_img, heatmap)
            st.image(overlay, caption="Grad-CAM Overlay", use_column_width=True)
        except Exception as e:
            st.warning(f"Grad-CAM unavailable: {e}")

else:
    st.info("Upload an image to begin.")