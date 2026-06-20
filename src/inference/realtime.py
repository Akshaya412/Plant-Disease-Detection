"""
realtime.py
───────────
Real-time plant disease detection using a webcam.

Press 'q' to quit, 's' to save the current frame with Grad-CAM overlay.

Usage:
    python src/inference/realtime.py \\
        --model outputs/models/efficientnetb0_best.keras \\
        --classes outputs/models/class_names.txt
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─── Constants ────────────────────────────────────────────────────────────────
CONFIDENCE_COLORS = {
    "high":   (50,  200, 50),   # Green  — confident healthy or disease detection
    "medium": (50,  180, 255),  # Orange — moderate confidence
    "low":    (50,  50,  255),  # Red    — low confidence
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ─── Frame Preprocessing ──────────────────────────────────────────────────────
def preprocess_frame(frame: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Convert an OpenCV BGR frame to a model-ready float32 array."""
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size))
    norm = resized.astype(np.float32) / 255.0
    return np.expand_dims(norm, axis=0)  # (1, H, W, 3)


# ─── Overlay Drawing ─────────────────────────────────────────────────────────
def draw_prediction_overlay(
    frame: np.ndarray,
    class_names: list[str],
    proba: np.ndarray,
    fps: float,
    top_k: int = 3,
) -> np.ndarray:
    """Draw prediction labels and FPS counter on a video frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent background panel
    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 25), FONT, 0.6, (200, 200, 200), 1)

    # Top-K predictions
    top_indices = np.argsort(proba)[::-1][:top_k]
    for rank, idx in enumerate(top_indices):
        conf  = float(proba[idx])
        label = class_names[idx].replace("___", " — ").replace("_", " ")
        text  = f"#{rank+1} {label}: {conf*100:.1f}%"

        color = (
            CONFIDENCE_COLORS["high"]   if conf > 0.7 else
            CONFIDENCE_COLORS["medium"] if conf > 0.4 else
            CONFIDENCE_COLORS["low"]
        )

        y_pos = 30 + rank * 30
        cv2.putText(frame, text, (10, y_pos), FONT, 0.65, color, 2)

    return frame


# ─── Main Loop ────────────────────────────────────────────────────────────────
def run_realtime(
    model: tf.keras.Model,
    class_names: list[str],
    image_size: int = 224,
    camera_index: int = 0,
    save_dir: str = "outputs/predictions",
    top_k: int = 3,
) -> None:
    """
    Start the webcam loop for real-time plant disease detection.

    Controls:
        q — Quit
        s — Save current frame + prediction to disk

    Args:
        model:        Trained Keras model.
        class_names:  List of class name strings.
        image_size:   Model input spatial dimension.
        camera_index: OpenCV camera device index (0 = default webcam).
        save_dir:     Directory for saved frames.
        top_k:        Number of predictions to display.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        logger.error(f"Cannot open camera index {camera_index}. "
                     "Check that a webcam is connected and accessible.")
        return

    logger.info("Real-time detection started. Press 'q' to quit, 's' to save frame.")

    prev_time = time.time()
    save_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame from camera.")
                break

            # ── Inference ────────────────────────────────────────────────────
            input_tensor = preprocess_frame(frame, image_size)
            proba        = model.predict(input_tensor, verbose=0)[0]

            # ── FPS ──────────────────────────────────────────────────────────
            curr_time = time.time()
            fps       = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            # ── Overlay ──────────────────────────────────────────────────────
            annotated = draw_prediction_overlay(frame.copy(), class_names, proba, fps, top_k)
            cv2.imshow("Plant Disease Detection — Press Q to quit", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                save_path = str(Path(save_dir) / f"capture_{save_count:04d}.png")
                cv2.imwrite(save_path, annotated)
                logger.info(f"Frame saved: {save_path}")
                save_count += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Real-time detection stopped.")


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time plant disease detection via webcam")
    parser.add_argument("--model",   required=True, help="Path to .keras model file")
    parser.add_argument("--classes", default="outputs/models/class_names.txt")
    parser.add_argument("--camera",  type=int, default=0)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--save_dir",   default="outputs/predictions")
    args = parser.parse_args()

    model_      = tf.keras.models.load_model(args.model)
    class_names = open(args.classes).read().splitlines()

    run_realtime(model_, class_names, args.image_size, args.camera, args.save_dir)
