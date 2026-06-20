"""
train.py
────────
Main training script for plant disease classification.

Usage:
    python src/training/train.py --config configs/config.yaml

    # Quick smoke test with 2 epochs on 200 images
    python src/training/train.py --config configs/config.yaml --epochs 2 --subset 200
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import yaml
import tensorflow as tf

# ─── Allow imports from project root ─────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import load_datasets
from src.models.transfer_learning import get_model
from src.training.callbacks import get_callbacks
from src.visualization.plot_metrics import plot_training_curves

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# ─── Training Function ────────────────────────────────────────────────────────
def train_model(
    cfg: dict,
    epochs: int | None = None,
    subset: int | None = None,
) -> tuple:
    """
    Full training pipeline.

    Args:
        cfg:    Configuration dictionary parsed from config.yaml.
        epochs: Override epoch count (useful for testing).
        subset: If set, only use this many samples per split (quick test).

    Returns:
        (model, history) — trained Keras model and History object.
    """
    start_time = time.time()

    # ── GPU Setup ─────────────────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logger.info(f"GPUs available: {[g.name for g in gpus]}")
    else:
        logger.info("No GPU detected — running on CPU")

    tf.random.set_seed(cfg["training"]["seed"])

    # ── Dataset ───────────────────────────────────────────────────────────────
    logger.info("Loading datasets...")
    train_ds, val_ds, test_ds, class_names = load_datasets(cfg)

    if subset:
        logger.info(f"Using subset of {subset} samples for quick testing")
        train_ds = train_ds.unbatch().take(subset).batch(cfg["data"]["batch_size"])
        val_ds   = val_ds.unbatch().take(subset // 4).batch(cfg["data"]["batch_size"])

    cfg["data"]["num_classes"] = len(class_names)

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info(f"Building model: {cfg['model']['backbone']}")
    model = get_model(cfg)
    model.summary(print_fn=logger.info)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    model_name = cfg["model"]["backbone"]
    callbacks  = get_callbacks(
        model_name              = model_name,
        output_dir              = cfg["output"]["models_dir"].rsplit("/", 1)[0],
        early_stopping_patience = cfg["training"]["early_stopping_patience"],
        reduce_lr_patience      = cfg["training"]["reduce_lr_patience"],
        reduce_lr_factor        = cfg["training"]["reduce_lr_factor"],
    )

    # ── Stage 1: Train with Frozen Backbone ───────────────────────────────────
    n_epochs = epochs if epochs is not None else cfg["training"]["epochs"]
    logger.info(f"Stage 1: Training head (backbone frozen) for up to {n_epochs} epochs...")

    history = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = n_epochs,
        callbacks       = callbacks,
    )

    # ── Stage 2: Fine-tune (optional) ─────────────────────────────────────────
    fine_tune_from = cfg["model"].get("fine_tune_from")
    if fine_tune_from is not None and not subset:
        logger.info(f"Stage 2: Fine-tuning from layer {fine_tune_from}...")
        # Unfreeze backbone layers
        backbone_name = cfg["model"]["backbone"].lower()
        for layer in model.layers:
            if hasattr(layer, "layers"):  # It's the backbone sub-model
                for i, sub_layer in enumerate(layer.layers):
                    if i >= fine_tune_from and not isinstance(
                        sub_layer, tf.keras.layers.BatchNormalization
                    ):
                        sub_layer.trainable = True

        # Re-compile with lower LR
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["training"]["learning_rate"] * 0.1),
            loss="categorical_crossentropy",
            metrics=["accuracy",
                     tf.keras.metrics.Precision(name="precision"),
                     tf.keras.metrics.Recall(name="recall")],
        )

        ft_callbacks = get_callbacks(
            model_name  = f"{model_name}_finetune",
            output_dir  = cfg["output"]["models_dir"].rsplit("/", 1)[0],
            early_stopping_patience = cfg["training"]["early_stopping_patience"],
            reduce_lr_patience      = cfg["training"]["reduce_lr_patience"],
        )

        history_ft = model.fit(
            train_ds,
            validation_data = val_ds,
            epochs          = n_epochs // 2,
            callbacks       = ft_callbacks,
        )
        # Merge histories
        for key in history.history:
            history.history[key].extend(history_ft.history.get(key, []))

    # ── Save Final Model ──────────────────────────────────────────────────────
    final_path = os.path.join(cfg["output"]["models_dir"], f"{model_name}_final.keras")
    os.makedirs(cfg["output"]["models_dir"], exist_ok=True)
    model.save(final_path)
    # Model is fully self-contained: BackbonePreprocess is a registered Keras
    # layer, so no custom_objects are needed when loading this file.
    logger.info(f"Model saved → {final_path}")


    # ── Save Class Names ──────────────────────────────────────────────────────
    class_names_path = os.path.join(cfg["output"]["models_dir"], "class_names.txt")
    with open(class_names_path, "w") as f:
        f.write("\n".join(class_names))

    # ── Plot Training Curves ──────────────────────────────────────────────────
    plot_dir = cfg["output"]["plots_dir"]
    os.makedirs(plot_dir, exist_ok=True)
    plot_training_curves(
        history       = history.history,
        save_path     = os.path.join(plot_dir, f"{model_name}_training_curves.png"),
        model_name    = model_name,
    )

    elapsed = time.time() - start_time
    logger.info(f"Training complete in {elapsed / 60:.1f} minutes")

    # ── Quick Evaluation on Test Set ──────────────────────────────────────────
    logger.info("Evaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=1)
    logger.info(f"Test results: {dict(zip(model.metrics_names, test_results))}")

    return model, history


# ─── CLI Entry Point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train plant disease detection model")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--subset", type=int, default=None,
                        help="Use only N samples (quick smoke test)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    train_model(cfg, epochs=args.epochs, subset=args.subset)
