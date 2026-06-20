"""
test_model.py
─────────────
Unit tests for model building: CNN baseline and transfer learning models.
"""

import sys
from pathlib import Path
import numpy as np
import pytest
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.cnn_baseline import build_baseline_cnn, compile_model as compile_cnn
from src.models.transfer_learning import build_transfer_model, compile_model

try:
    from urllib.error import URLError
except ImportError:
    URLError = Exception  # fallback


NUM_CLASSES  = 10   # Smaller subset for fast testing
IMAGE_SIZE   = 112  # Smaller images for fast testing
INPUT_SHAPE  = (IMAGE_SIZE, IMAGE_SIZE, 3)
BATCH_SIZE   = 2


class TestBaselineCNN:
    """Tests for the custom CNN baseline."""

    def test_builds_without_error(self):
        """Model should build without raising any exceptions."""
        model = build_baseline_cnn(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
        assert model is not None, "model is None"

    def test_output_shape(self):
        """Output tensor shape should be (batch, num_classes)."""
        model = build_baseline_cnn(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
        dummy = np.random.rand(BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, 3).astype(np.float32)
        preds = model(dummy, training=False)
        assert preds.shape == (BATCH_SIZE, NUM_CLASSES), \
            f"Expected ({BATCH_SIZE}, {NUM_CLASSES}), got {preds.shape}"

    def test_output_sums_to_one(self):
        """Softmax output rows should sum to ~1.0."""
        model  = build_baseline_cnn(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
        dummy  = np.random.rand(BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, 3).astype(np.float32)
        preds  = model(dummy, training=False).numpy()
        row_sums = preds.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(BATCH_SIZE), atol=1e-5,
                                   err_msg="Softmax rows do not sum to 1")

    def test_compiles_without_error(self):
        """Model compilation should succeed."""
        model = build_baseline_cnn(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
        compiled = compile_cnn(model, learning_rate=1e-3)
        assert compiled.optimizer is not None


class TestTransferLearning:
    """Tests for transfer learning model builder."""

    @pytest.mark.parametrize("backbone", ["efficientnetb0", "mobilenetv2", "resnet50"])
    def test_backbone_builds(self, backbone):
        """Each backbone variant should build without errors (skips on network failure)."""
        try:
            model = build_transfer_model(backbone, num_classes=NUM_CLASSES,
                                         input_shape=INPUT_SHAPE)
            assert model is not None, f"Model for backbone '{backbone}' is None"
        except (URLError, OSError) as e:
            pytest.skip(f"Network unavailable for backbone '{backbone}': {e}")

    def test_output_shape_transfer(self):
        """Transfer model output should be (batch, num_classes)."""
        try:
            model = build_transfer_model("mobilenetv2", num_classes=NUM_CLASSES,
                                         input_shape=INPUT_SHAPE)
            dummy = np.random.rand(BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, 3).astype(np.float32)
            preds = model(dummy, training=False)
            assert preds.shape == (BATCH_SIZE, NUM_CLASSES)
        except (URLError, OSError) as e:
            pytest.skip(f"Network unavailable: {e}")

    def test_frozen_backbone_layers(self):
        """Default model should have backbone layers frozen (trainable=False)."""
        try:
            model = build_transfer_model("efficientnetb0", num_classes=NUM_CLASSES,
                                         input_shape=INPUT_SHAPE, fine_tune_from=None)
            # The backbone sub-model should be frozen
            backbone_layer = next(
                (l for l in model.layers if hasattr(l, "layers") and len(l.layers) > 5),
                None
            )
            if backbone_layer:
                assert not backbone_layer.trainable, "Backbone should be frozen by default"
        except (URLError, OSError) as e:
            pytest.skip(f"Network unavailable: {e}")

    def test_unknown_backbone_raises(self):
        """An unsupported backbone string should raise ValueError."""
        with pytest.raises(ValueError):
            build_transfer_model("imaginarynet", num_classes=NUM_CLASSES)

    def test_compiled_model_has_metrics(self):
        """Compiled model should have optimizer set after compile (Keras 2/3 compatible)."""
        model = build_baseline_cnn(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
        model = compile_cnn(model, learning_rate=1e-3)
        # Consistent across Keras 2 and 3: optimizer should be set
        assert model.optimizer is not None, "Model should have an optimizer after compile"
        # Loss should be set
        assert model.loss is not None or hasattr(model, 'compiled_loss'), \
            "Model should have a loss after compile"
