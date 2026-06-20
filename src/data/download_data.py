"""
download_data.py
────────────────
Download and organize the PlantVillage dataset using TensorFlow Datasets.

Usage:
    python src/data/download_data.py --output_dir data/raw
"""

import os
import argparse
import logging
import shutil

import numpy as np
from PIL import Image

# ─── Logger ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Class Labels ─────────────────────────────────────────────────────────────
PLANT_VILLAGE_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]


def get_class_names() -> list[str]:
    """Return the list of all 38 PlantVillage class names."""
    return PLANT_VILLAGE_CLASSES


def download_plant_village(output_dir: str = "data/raw", image_size: int = 224) -> str:
    """
    Download PlantVillage dataset via TensorFlow Datasets and save images as
    individual PNG files organized by class label.

    Args:
        output_dir: Root directory where images will be saved.
        image_size: Target image size (square).

    Returns:
        Path to the organized dataset directory.
    """
    import tensorflow as tf
    import tensorflow_datasets as tfds

    logger.info("Downloading PlantVillage dataset via tensorflow_datasets...")

    os.makedirs(output_dir, exist_ok=True)

    (ds_train, ds_test), info = tfds.load(
        "plant_village",
        split=["train[:80%]", "train[80%:]"],
        with_info=True,
        as_supervised=True,
    )

    class_names = info.features["label"].names
    logger.info(f"Number of classes: {len(class_names)}")
    logger.info(f"Dataset info: {info.splits['train'].num_examples} total examples")

    def _save_split(dataset, split_name: str):
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        count = 0
        for img, label in dataset:
            class_name = class_names[label.numpy()]
            class_dir = os.path.join(split_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            # Resize and save
            img_np = tf.image.resize(img, [image_size, image_size]).numpy().astype(np.uint8)
            pil_img = Image.fromarray(img_np)
            pil_img.save(os.path.join(class_dir, f"{count:06d}.png"))
            count += 1
        logger.info(f"  Saved {count} images to '{split_dir}'")

    logger.info("Saving train split...")
    _save_split(ds_train, "train_raw")
    logger.info("Saving test split...")
    _save_split(ds_test, "test_raw")

    logger.info(f"Dataset saved to: {os.path.abspath(output_dir)}")
    return output_dir


def generate_synthetic_samples(output_dir: str = "data/sample", num_classes: int = 5,
                                num_per_class: int = 10, image_size: int = 224) -> str:
    """
    Generate synthetic colored noise images for quick testing when the real
    dataset is not available.

    Args:
        output_dir: Directory to save synthetic images.
        num_classes: Number of mock disease classes.
        num_per_class: Images per class.
        image_size: Image dimensions.

    Returns:
        Path to synthetic dataset directory.
    """
    logger.info("Generating synthetic sample images for quick testing...")
    mock_classes = [
        "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy",
        "Potato___Early_blight", "Potato___healthy",
    ][:num_classes]

    rng = np.random.default_rng(42)
    for cls in mock_classes:
        class_dir = os.path.join(output_dir, cls)
        os.makedirs(class_dir, exist_ok=True)
        for i in range(num_per_class):
            pixel_data = rng.integers(0, 256, (image_size, image_size, 3), dtype=np.uint8)
            Image.fromarray(pixel_data).save(os.path.join(class_dir, f"synth_{i:04d}.png"))

    logger.info(f"Synthetic samples saved to: {os.path.abspath(output_dir)}")
    return output_dir


# ─── CLI Entry Point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download PlantVillage dataset")
    parser.add_argument("--output_dir", default="data/raw", help="Output directory")
    parser.add_argument("--image_size", type=int, default=224, help="Target image size")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate synthetic samples instead of downloading")
    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic_samples(output_dir="data/sample", image_size=args.image_size)
    else:
        download_plant_village(output_dir=args.output_dir, image_size=args.image_size)
