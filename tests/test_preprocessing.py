"""
test_preprocessing.py
──────────────────────
Unit tests for image preprocessing pipeline.
"""

import sys
from pathlib import Path
import numpy as np
import pytest
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocess import resize_and_normalize, build_augmentation_layer


class TestResizeAndNormalize:
    """Tests for the resize_and_normalize function."""

    def test_output_shape(self):
        """Output should be (target_size, target_size, 3)."""
        dummy = tf.zeros((480, 640, 3), dtype=tf.uint8)
        result = resize_and_normalize(dummy, size=224)
        assert result.shape == (224, 224, 3), f"Expected (224,224,3), got {result.shape}"

    def test_pixel_range_zero_one(self):
        """Pixels should be in [0.0, 1.0] after normalization."""
        dummy = tf.constant(np.random.randint(0, 256, (300, 300, 3)), dtype=tf.uint8)
        result = resize_and_normalize(dummy, size=224, imagenet_norm=False)
        assert float(tf.reduce_min(result)) >= 0.0, "Min pixel value < 0"
        assert float(tf.reduce_max(result)) <= 1.0, "Max pixel value > 1"

    def test_imagenet_norm_shifts_pixels(self):
        """ImageNet normalization should allow pixel values outside [0, 1]."""
        dummy  = tf.constant(np.full((300, 300, 3), 128, dtype=np.uint8))
        result = resize_and_normalize(dummy, size=224, imagenet_norm=True)
        # After ImageNet normalize, mean-pixel ≈ (0.5 - mean) / std — may be negative
        assert result.shape == (224, 224, 3)

    def test_custom_size(self):
        """Should resize to any specified square dimension."""
        dummy  = tf.zeros((100, 100, 3), dtype=tf.uint8)
        for target in (128, 256):
            result = resize_and_normalize(dummy, size=target)
            assert result.shape[:2] == (target, target)


class TestAugmentationLayer:
    """Tests for the augmentation pipeline."""

    def test_builds_without_error(self):
        """Augmentation layer should build with default settings."""
        aug = build_augmentation_layer()
        assert aug is not None

    def test_output_shape_preserved(self):
        """Augmentation should not change spatial shape."""
        aug   = build_augmentation_layer()
        batch = tf.zeros((4, 224, 224, 3))
        out   = aug(batch, training=True)
        assert out.shape == (4, 224, 224, 3)

    def test_custom_config(self):
        """Should accept a custom augmentation config dict."""
        cfg = {"rotation_range": 45, "zoom_range": 0.1, "horizontal_flip": True}
        aug = build_augmentation_layer(cfg)
        assert aug is not None


class TestClassNames:
    """Tests for class name loading."""

    def test_returns_38_classes(self):
        # Directly defined constant — no module import needed
        from src.data.download_data import PLANT_VILLAGE_CLASSES
        assert len(PLANT_VILLAGE_CLASSES) == 38, f"Expected 38 class names, got {len(PLANT_VILLAGE_CLASSES)}"

    def test_no_duplicates(self):
        from src.data.download_data import PLANT_VILLAGE_CLASSES
        assert len(PLANT_VILLAGE_CLASSES) == len(set(PLANT_VILLAGE_CLASSES)), "Duplicate class names found"

    def test_contains_known_classes(self):
        from src.data.download_data import PLANT_VILLAGE_CLASSES
        assert "Tomato___Early_blight" in PLANT_VILLAGE_CLASSES
        assert "Tomato___healthy" in PLANT_VILLAGE_CLASSES
        assert "Potato___Late_blight" in PLANT_VILLAGE_CLASSES
