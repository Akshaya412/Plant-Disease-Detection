"""
callbacks.py
────────────
Keras training callbacks: early stopping, model checkpointing,
learning rate scheduling, CSV logging, and TensorBoard.
"""

import os
import logging
from pathlib import Path

import tensorflow as tf

logger = logging.getLogger(__name__)


def get_callbacks(
    model_name: str,
    output_dir: str = "outputs",
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 3,
    reduce_lr_factor: float = 0.5,
) -> list:
    """
    Build training callbacks for a Keras model.

    Callbacks included:
      1. EarlyStopping      — stops when val_loss stops improving
      2. ModelCheckpoint    — saves best model weights (.keras format)
      3. ReduceLROnPlateau  — halves LR when val_loss plateaus
      4. CSVLogger          — writes per-epoch metrics to CSV file
      5. TensorBoard        — logs for TensorBoard visualization

    Args:
        model_name:              Used to namespace checkpoint and log files.
        output_dir:              Root output directory.
        early_stopping_patience: Epochs to wait before stopping.
        reduce_lr_patience:      Epochs to wait before reducing LR.
        reduce_lr_factor:        Factor by which LR is reduced.

    Returns:
        List of tf.keras.callbacks.Callback instances.
    """
    models_dir  = Path(output_dir) / "models"
    history_dir = Path(output_dir) / "history"
    tb_dir      = Path(output_dir) / "tensorboard" / model_name

    for d in (models_dir, history_dir, tb_dir):
        d.mkdir(parents=True, exist_ok=True)

    checkpoint_path = str(models_dir / f"{model_name}_best.keras")
    csv_path        = str(history_dir / f"{model_name}_history.csv")

    callbacks = [
        # 1. Early Stopping
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        # 2. Model Checkpoint
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        # 3. Reduce LR On Plateau
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1,
        ),
        # 4. CSV Logger
        tf.keras.callbacks.CSVLogger(csv_path, append=True),

        # 5. TensorBoard
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tb_dir),
            histogram_freq=1,
            update_freq="epoch",
        ),
    ]

    logger.info(f"Callbacks ready | Checkpoint: {checkpoint_path}")
    return callbacks
