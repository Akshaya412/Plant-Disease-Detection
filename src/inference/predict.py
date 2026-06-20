"""
predict.py
──────────
Inference module: single image or batch folder prediction.

The model is loaded with a plain tf.keras.models.load_model() call — no
custom_objects argument is needed because all preprocessing is handled by
the serializable BackbonePreprocess layer in src/models/transfer_learning.py.

Usage:
    # Single image
    python src/inference/predict.py \\
        --model outputs/models/efficientnetb0_final.keras \\
        --image data/sample/tomato_leaf.jpg \\
        --classes outputs/models/class_names.txt

    # Batch folder
    python src/inference/predict.py \\
        --model outputs/models/efficientnetb0_final.keras \\
        --batch_dir data/sample/ \\
        --classes outputs/models/class_names.txt \\
        --output_csv outputs/predictions/batch_results.csv
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.preprocess import preprocess_single_image

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


# ─── Model Loading ────────────────────────────────────────────────────────────
def load_model(model_path: str) -> tf.keras.Model:
    """
    Load a saved Keras model.

    Models built with BackbonePreprocess are fully self-contained — no
    custom_objects argument is required.

    Args:
        model_path: Path to a .keras or .h5 model file.

    Returns:
        Loaded tf.keras.Model.
    """
    logger.info(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    logger.info("Model loaded successfully.")
    return model


# ─── Single Image Prediction ──────────────────────────────────────────────────
def predict_image(
    model: tf.keras.Model,
    img_path: str,
    class_names: list[str],
    image_size: int = 224,
    top_k: int = 3,
) -> list[dict]:
    """
    Predict the disease class of a single leaf image.

    The model expects float32 inputs in [0, 1]; BackbonePreprocess inside the
    model handles the backbone-specific normalization automatically.

    Args:
        model:       Trained Keras model (with BackbonePreprocess layer).
        img_path:    Absolute or relative path to the image file.
        class_names: Ordered list of class name strings.
        image_size:  Model input spatial size (pixels).
        top_k:       Number of top predictions to return.

    Returns:
        List of dicts with keys 'rank', 'class', 'confidence', sorted by
        descending confidence.

    Example:
        [
          {'rank': 1, 'class': 'Tomato___Early_blight', 'confidence': 0.934},
          {'rank': 2, 'class': 'Tomato___Late_blight',  'confidence': 0.051},
          {'rank': 3, 'class': 'Tomato___healthy',      'confidence': 0.012},
        ]
    """
    # preprocess_single_image returns a (1, H, W, 3) float32 array in [0, 1]
    img_array = preprocess_single_image(img_path, size=image_size, imagenet_norm=False)
    proba     = model.predict(img_array, verbose=0)[0]  # (num_classes,)

    top_indices = np.argsort(proba)[::-1][:top_k]
    return [
        {
            "rank":       i + 1,
            "class":      class_names[idx],
            "confidence": float(proba[idx]),
        }
        for i, idx in enumerate(top_indices)
    ]


def format_prediction(results: list[dict]) -> str:
    """Format prediction results as a human-readable string."""
    lines = ["┌─ Prediction Results ─────────────────────────────────┐"]
    for r in results:
        bar_len = int(r["confidence"] * 30)
        bar     = "█" * bar_len + "░" * (30 - bar_len)
        lines.append(
            f"│  #{r['rank']} [{bar}] {r['confidence']*100:5.1f}%  {r['class']}"
        )
    lines.append("└───────────────────────────────────────────────────────┘")
    return "\n".join(lines)


# ─── Batch Folder Prediction ──────────────────────────────────────────────────
def predict_batch(
    model: tf.keras.Model,
    img_dir: str,
    class_names: list[str],
    image_size: int = 224,
    output_csv: str | None = None,
) -> list[dict]:
    """
    Run prediction on all images in a directory.

    Args:
        model:       Trained Keras model.
        img_dir:     Directory containing image files.
        class_names: Ordered list of class name strings.
        image_size:  Model input spatial size.
        output_csv:  If provided, saves results table to this CSV path.

    Returns:
        List of result dicts with keys: 'file', 'predicted_class', 'confidence'.
    """
    img_dir = Path(img_dir)
    image_files = [
        p for p in img_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not image_files:
        logger.warning(f"No images found in '{img_dir}'")
        return []

    logger.info(f"Running batch prediction on {len(image_files)} images...")
    batch_results = []

    for img_path in sorted(image_files):
        preds = predict_image(model, str(img_path), class_names, image_size, top_k=1)
        row   = {
            "file":            img_path.name,
            "predicted_class": preds[0]["class"],
            "confidence":      f"{preds[0]['confidence']:.4f}",
        }
        batch_results.append(row)
        logger.info(
            f"  {img_path.name:40s} → {row['predicted_class']} "
            f"({float(row['confidence'])*100:.1f}%)"
        )

    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["file", "predicted_class", "confidence"]
            )
            writer.writeheader()
            writer.writerows(batch_results)
        logger.info(f"Batch results saved to: {output_csv}")

    return batch_results


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict plant disease from image(s)")
    parser.add_argument("--model",      required=True, help="Path to .keras model file")
    parser.add_argument("--classes",    default="outputs/models/class_names.txt")
    parser.add_argument("--image",      default=None, help="Single image path")
    parser.add_argument("--batch_dir",  default=None, help="Directory of images for batch prediction")
    parser.add_argument("--output_csv", default=None, help="CSV output path for batch results")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--top_k",      type=int, default=3)
    args = parser.parse_args()

    model       = load_model(args.model)
    class_names = open(args.classes).read().splitlines()

    if args.image:
        results = predict_image(model, args.image, class_names, args.image_size, args.top_k)
        print(format_prediction(results))

    elif args.batch_dir:
        predict_batch(model, args.batch_dir, class_names, args.image_size, args.output_csv)

    else:
        parser.error("Either --image or --batch_dir is required.")
