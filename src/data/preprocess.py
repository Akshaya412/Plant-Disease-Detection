"""
preprocess.py
─────────────
Image preprocessing and augmentation utilities for Plant Disease Detection.

Provides deterministic preprocessing (resize + normalize) and training-time
augmentation using TensorFlow/Keras.
"""

import tensorflow as tf
import numpy as np
from tensorflow.keras import layers


# ─── Constants ────────────────────────────────────────────────────────────────
IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
IMAGENET_STD  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)


# ─── Core Preprocessing ───────────────────────────────────────────────────────
def resize_and_normalize(image: tf.Tensor, size: int = 224,
                         imagenet_norm: bool = False) -> tf.Tensor:
    """
    Resize an image to (size × size) and normalize pixel values to [0, 1].

    Optionally applies ImageNet mean/std normalization required by pretrained
    backbones such as ResNet50 and EfficientNet.

    Args:
        image:          Input tensor of shape (H, W, 3), uint8 or float.
        size:           Target spatial dimension.
        imagenet_norm:  If True, apply ImageNet mean/std normalization.

    Returns:
        Float32 tensor of shape (size, size, 3).
    """
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, [size, size])
    image = image / 255.0  # Scale to [0, 1]

    if imagenet_norm:
        image = (image - IMAGENET_MEAN) / IMAGENET_STD

    return image


def decode_and_preprocess(file_path: str, label: int, size: int = 224,
                           imagenet_norm: bool = True) -> tuple:
    """
    Decode a JPEG/PNG file from a file path and preprocess it.
    Compatible with `tf.data.Dataset.map`.

    Args:
        file_path:   Path tensor to image file.
        label:       Integer class label.
        size:        Target image size.
        imagenet_norm: Apply ImageNet normalization.

    Returns:
        Tuple of (preprocessed image tensor, one-hot label tensor).
    """
    raw = tf.io.read_file(file_path)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = resize_and_normalize(image, size, imagenet_norm)
    return image, label


# ─── Augmentation Pipeline ────────────────────────────────────────────────────
def build_augmentation_layer(cfg: dict = None) -> tf.keras.Sequential:
    """
    Build a Keras Sequential augmentation model applied only during training.

    Args:
        cfg: Dict with augmentation parameters (from config.yaml augmentation block).
             Falls back to sensible defaults if None.

    Returns:
        A tf.keras.Sequential model of augmentation layers.
    """
    if cfg is None:
        cfg = {
            "rotation_range": 30,
            "zoom_range": 0.2,
            "horizontal_flip": True,
            "brightness_range": [0.8, 1.2],
        }

    aug_layers = [
        layers.RandomFlip("horizontal") if cfg.get("horizontal_flip", True) else None,
        layers.RandomFlip("vertical")   if cfg.get("vertical_flip", False) else None,
        layers.RandomRotation(cfg.get("rotation_range", 30) / 360.0),
        layers.RandomZoom(cfg.get("zoom_range", 0.2)),
        layers.RandomTranslation(
            height_factor=cfg.get("height_shift_range", 0.15),
            width_factor=cfg.get("width_shift_range", 0.15),
        ),
        layers.RandomBrightness(
            factor=1.0 - cfg.get("brightness_range", [0.8, 1.2])[0]
        ),
        layers.RandomContrast(factor=0.1),
    ]

    # Filter out None entries
    aug_layers = [l for l in aug_layers if l is not None]
    return tf.keras.Sequential(aug_layers, name="augmentation")


def apply_augmentation(image: tf.Tensor, label, augmentation_model) -> tuple:
    """
    Apply augmentation model to a single image during training.

    Args:
        image:              Float32 image tensor.
        label:              Label tensor.
        augmentation_model: Keras Sequential augmentation model.

    Returns:
        Tuple of (augmented image, label).
    """
    image = augmentation_model(tf.expand_dims(image, 0), training=True)
    image = tf.squeeze(image, 0)
    return image, label


# ─── Preprocessing for Inference ─────────────────────────────────────────────
def preprocess_single_image(img_path: str, size: int = 224,
                             imagenet_norm: bool = True) -> np.ndarray:
    """
    Load and preprocess a single image file for model inference.

    Args:
        img_path:       Path to image file.
        size:           Target image dimension.
        imagenet_norm:  Apply ImageNet normalization.

    Returns:
        NumPy array of shape (1, size, size, 3), ready for model.predict().
    """
    raw = tf.io.read_file(img_path)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = resize_and_normalize(image, size, imagenet_norm)
    return tf.expand_dims(image, 0).numpy()


def get_class_names() -> list[str]:
    """Return the 38 PlantVillage class labels in sorted order."""
    from src.data.download_data import get_class_names as _get_names
    return _get_names()
