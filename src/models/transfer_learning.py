"""
transfer_learning.py
────────────────────
Transfer learning model builder supporting three ImageNet-pretrained backbones:
  • ResNet50
  • EfficientNetB0
  • MobileNetV2

Two-stage training strategy:
  Stage 1 — Frozen backbone, train head only  (fast convergence)
  Stage 2 — Unfreeze top layers, fine-tune end-to-end  (improved accuracy)

Architecture notes
──────────────────
Preprocessing is handled by a fully serializable custom Keras layer
(BackbonePreprocess) instead of a Lambda layer.  Lambda layers break
model serialization because anonymous Python functions cannot be
reconstructed across sessions.  The custom layer is registered with
@tf.keras.utils.register_keras_serializable so Keras discovers it
automatically — no custom_objects are needed when loading saved models.

Input convention
────────────────
The model expects float32 images in the range [0, 1].
BackbonePreprocess rescales them to [0, 255] and then applies the
backbone-specific preprocess_input normalization internally.
"""

from __future__ import annotations

import logging
import tensorflow as tf
from tensorflow.keras import layers, Model

logger = logging.getLogger(__name__)


# ─── Backbone Registry ────────────────────────────────────────────────────────
# Maps backbone name → (KerasApplicationClass, preprocess_input function)
_BACKBONE_MAP: dict[str, tuple] = {
    "resnet50":       (
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet.preprocess_input,
    ),
    "efficientnetb0": (
        tf.keras.applications.EfficientNetB0,
        tf.keras.applications.efficientnet.preprocess_input,
    ),
    "mobilenetv2":    (
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
    ),
}


# ─── Serializable Preprocessing Layer ────────────────────────────────────────
@tf.keras.utils.register_keras_serializable(package="PlantDisease")
class BackbonePreprocess(tf.keras.layers.Layer):
    """
    A fully serializable preprocessing layer that applies each backbone's
    specific preprocess_input normalization.

    Accepts float32 images in **[0, 1]** and internally:
      1. Rescales to [0, 255]
      2. Applies the backbone's preprocess_input (e.g. channel-wise mean subtraction
         for ResNet, pixel-scaling for EfficientNet, etc.)

    Because this layer stores only the backbone name string in its config,
    it can be saved and reloaded without any custom_objects argument.

    Args:
        backbone_name: One of 'resnet50', 'efficientnetb0', 'mobilenetv2'.
    """

    def __init__(self, backbone_name: str, **kwargs):
        super().__init__(**kwargs)
        backbone_name = backbone_name.lower()
        if backbone_name not in _BACKBONE_MAP:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. "
                f"Choose from: {list(_BACKBONE_MAP)}"
            )
        self.backbone_name = backbone_name
        # Look up the preprocess function but do NOT store it as an attribute —
        # functions are not JSON-serializable.  We resolve it on each call.
        _, self._preprocess_fn = _BACKBONE_MAP[backbone_name]

    def call(self, inputs, training=None):
        # Scale [0,1] → [0,255] then apply backbone normalization
        x = tf.cast(inputs, tf.float32) * 255.0
        return self._preprocess_fn(x)

    def get_config(self):
        config = super().get_config()
        config.update({"backbone_name": self.backbone_name})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ─── Model Builder ────────────────────────────────────────────────────────────
def build_transfer_model(
    backbone: str,
    num_classes: int,
    input_shape: tuple = (224, 224, 3),
    dense_units: int = 256,
    dropout: float = 0.5,
    fine_tune_from: int | None = None,
) -> tf.keras.Model:
    """
    Build a transfer-learning model with a pretrained ImageNet backbone.

    The backbone is loaded WITHOUT the top classification layer.  A new head
    (GlobalAveragePooling → Dense → BatchNorm → Dropout → Softmax) is added.

    Preprocessing is done by BackbonePreprocess, a custom serializable layer —
    no Lambda layers are used anywhere in the graph.

    Args:
        backbone:       One of 'resnet50', 'efficientnetb0', 'mobilenetv2'.
        num_classes:    Number of output classes.
        input_shape:    (H, W, C) — must be compatible with the chosen backbone.
        dense_units:    Units in the dense layer of the classification head.
        dropout:        Dropout rate before the output layer.
        fine_tune_from: If not None, layers from this index onward are unfrozen
                        for end-to-end fine-tuning.  None keeps backbone frozen.

    Returns:
        tf.keras.Model (not yet compiled).
    """
    backbone = backbone.lower()
    if backbone not in _BACKBONE_MAP:
        raise ValueError(
            f"Unknown backbone '{backbone}'. Choose from: {list(_BACKBONE_MAP)}"
        )

    BackboneClass, _ = _BACKBONE_MAP[backbone]
    logger.info(f"Building transfer model with backbone: {backbone.upper()}")

    # ── Backbone ──────────────────────────────────────────────────────────────
    base_model = BackboneClass(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base_model.trainable = False  # Stage 1: freeze backbone

    if fine_tune_from is not None:
        # Stage 2: unfreeze layers from 'fine_tune_from' onward
        for layer in base_model.layers[fine_tune_from:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
        n_trainable = sum(1 for l in base_model.layers if l.trainable)
        logger.info(
            f"Fine-tuning: {n_trainable} backbone layers unfrozen "
            f"(from index {fine_tune_from})"
        )

    # ── Input ─────────────────────────────────────────────────────────────────
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # ── Preprocessing (serializable — no Lambda) ──────────────────────────────
    x = BackbonePreprocess(backbone, name=f"preprocess_{backbone}")(inputs)

    # ── Feature Extraction ────────────────────────────────────────────────────
    x = base_model(x, training=False)

    # ── Classification Head ───────────────────────────────────────────────────
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name=f"PlantDisease_{backbone.replace('net', 'Net').title()}",
    )
    logger.info(f"Model '{model.name}' built — {model.count_params():,} parameters")
    return model


# ─── Compile Helper ───────────────────────────────────────────────────────────
def compile_model(
    model: tf.keras.Model,
    learning_rate: float = 1e-3,
    fine_tuning: bool = False,
) -> tf.keras.Model:
    """
    Compile the model with Adam and categorical cross-entropy.

    Args:
        model:          Keras model to compile.
        learning_rate:  Base learning rate.
        fine_tuning:    If True, uses 10× lower LR suited for fine-tuning.

    Returns:
        Compiled model.
    """
    lr = learning_rate * 0.1 if fine_tuning else learning_rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    logger.info(f"Model compiled | LR={lr:.2e} | fine_tuning={fine_tuning}")
    return model


# ─── Config-Dict Factory ──────────────────────────────────────────────────────
def get_model(cfg: dict) -> tf.keras.Model:
    """
    Convenience factory: build + compile from a config dictionary.

    Args:
        cfg: Full config dict (from config.yaml).

    Returns:
        Compiled tf.keras.Model.
    """
    model_cfg    = cfg["model"]
    training_cfg = cfg["training"]
    data_cfg     = cfg["data"]

    backbone = model_cfg.get("backbone", "efficientnetb0")

    if backbone == "custom_cnn":
        from src.models.cnn_baseline import build_baseline_cnn, compile_model as _compile_cnn
        model = build_baseline_cnn(
            num_classes=data_cfg["num_classes"],
            input_shape=(data_cfg["image_size"], data_cfg["image_size"], 3),
            dropout=model_cfg.get("dropout", 0.5),
        )
        return _compile_cnn(model, training_cfg["learning_rate"])

    model = build_transfer_model(
        backbone=backbone,
        num_classes=data_cfg["num_classes"],
        input_shape=(data_cfg["image_size"], data_cfg["image_size"], 3),
        dense_units=model_cfg.get("dense_units", 256),
        dropout=model_cfg.get("dropout", 0.5),
        fine_tune_from=model_cfg.get("fine_tune_from"),
    )
    return compile_model(model, training_cfg["learning_rate"])


# ─── CLI / Smoke Test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import tempfile
    import os

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Build and smoke-test a transfer model")
    parser.add_argument("--backbone",     default="efficientnetb0", choices=list(_BACKBONE_MAP))
    parser.add_argument("--num_classes",  type=int, default=38)
    parser.add_argument("--no_roundtrip", action="store_true",
                        help="Skip save/load round-trip test")
    args = parser.parse_args()

    # 1. Build & compile
    m = build_transfer_model(args.backbone, args.num_classes)
    m = compile_model(m)
    m.summary()

    if not args.no_roundtrip:
        # 2. Save/load round-trip (no custom_objects needed)
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            save_path = os.path.join(tmp, "model_test.keras")
            logger.info(f"Saving model to {save_path} ...")
            m.save(save_path)

            logger.info("Reloading model with plain tf.keras.models.load_model() ...")
            loaded = tf.keras.models.load_model(save_path)  # no custom_objects!

            # 3. Verify output shape
            dummy  = np.random.rand(2, 224, 224, 3).astype(np.float32)
            preds  = loaded.predict(dummy, verbose=0)
            assert preds.shape == (2, args.num_classes), \
                f"Expected (2, {args.num_classes}), got {preds.shape}"
            assert abs(preds[0].sum() - 1.0) < 1e-5, "Softmax rows should sum to 1"

            logger.info(
                f"✅ Round-trip test passed! "
                f"Output shape: {preds.shape}, row sum: {preds[0].sum():.6f}"
            )
