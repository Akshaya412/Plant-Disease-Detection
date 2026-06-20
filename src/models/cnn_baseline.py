"""
cnn_baseline.py
───────────────
Custom 5-block Convolutional Neural Network trained from scratch.

This serves as the baseline model against which transfer learning results
are compared. Architecture: Conv → BN → ReLU → MaxPool (×5) → GAP → Dense.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers


def build_baseline_cnn(
    num_classes: int,
    input_shape: tuple = (224, 224, 3),
    dropout: float = 0.5,
    l2_lambda: float = 1e-4,
) -> tf.keras.Model:
    """
    Build a custom 5-block CNN for plant disease classification.

    Architecture:
        Block 1–5: Conv2D(k, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
        Head:      GlobalAveragePooling → Dense(256, relu) → Dropout → Dense(num_classes, softmax)

    Filter progression: 32 → 64 → 128 → 256 → 512

    Args:
        num_classes:  Number of output disease / healthy classes.
        input_shape:  (H, W, C) input image shape.
        dropout:      Dropout rate before the final classification head.
        l2_lambda:    L2 weight decay for all convolutional layers.

    Returns:
        Compiled tf.keras.Model.
    """
    reg = regularizers.l2(l2_lambda)

    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    x = inputs

    # ── Convolutional Blocks ──────────────────────────────────────────────────
    filter_sizes = [32, 64, 128, 256, 512]
    for i, filters in enumerate(filter_sizes, start=1):
        x = layers.Conv2D(
            filters, (3, 3), padding="same",
            kernel_regularizer=reg,
            name=f"conv{i}_1"
        )(x)
        x = layers.BatchNormalization(name=f"bn{i}_1")(x)
        x = layers.ReLU(name=f"relu{i}_1")(x)

        # Second conv in each block (starting from block 2) for richer features
        if i >= 2:
            x = layers.Conv2D(
                filters, (3, 3), padding="same",
                kernel_regularizer=reg,
                name=f"conv{i}_2"
            )(x)
            x = layers.BatchNormalization(name=f"bn{i}_2")(x)
            x = layers.ReLU(name=f"relu{i}_2")(x)

        x = layers.MaxPooling2D((2, 2), name=f"pool{i}")(x)
        x = layers.SpatialDropout2D(0.1, name=f"spatial_drop{i}")(x)

    # ── Classification Head ───────────────────────────────────────────────────
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=reg, name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="PlantDisease_CNN_Baseline")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> tf.keras.Model:
    """
    Compile a Keras model with Adam optimizer and categorical cross-entropy.

    Args:
        model:          Uncompiled Keras model.
        learning_rate:  Adam learning rate.

    Returns:
        Compiled model.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = build_baseline_cnn(num_classes=38)
    model = compile_model(model)
    model.summary()
