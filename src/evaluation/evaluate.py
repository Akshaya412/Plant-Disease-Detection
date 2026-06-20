"""
evaluate.py
───────────
Model evaluation: full metrics suite + confusion matrix visualization.

Usage:
    python src/evaluation/evaluate.py \\
        --model outputs/models/efficientnetb0_best.keras \\
        --data_dir data/raw \\
        --config configs/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import PlantDiseaseDataset

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─── Prediction Collection ────────────────────────────────────────────────────
def collect_predictions(
    model: tf.keras.Model, dataset: tf.data.Dataset, class_names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on a dataset and collect (y_true, y_pred, y_proba).

    Args:
        model:       Compiled Keras model.
        dataset:     Batched tf.data.Dataset yielding (image, one-hot label).
        class_names: List of class name strings.

    Returns:
        Tuple of (y_true, y_pred, y_proba) as NumPy integer / float arrays.
    """
    all_proba, all_true = [], []
    for batch_images, batch_labels in dataset:
        proba = model.predict(batch_images, verbose=0)
        all_proba.append(proba)
        all_true.append(batch_labels.numpy())

    y_proba = np.concatenate(all_proba, axis=0)           # (N, num_classes)
    y_true  = np.argmax(np.concatenate(all_true, axis=0), axis=1)  # (N,) int
    y_pred  = np.argmax(y_proba, axis=1)                   # (N,) int

    return y_true, y_pred, y_proba


# ─── Metrics Report ───────────────────────────────────────────────────────────
def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> dict:
    """
    Compute accuracy, precision, recall, and F1 score.

    Args:
        y_true:      Ground-truth integer labels.
        y_pred:      Predicted integer labels.
        class_names: Class name list.

    Returns:
        Dictionary of metric name → value.
    """
    metrics = {
        "accuracy":          accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted":   recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted":       f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro":   precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro":      recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro":          f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    return metrics


def print_full_report(y_true, y_pred, class_names: list[str]):
    """Print per-class precision / recall / F1 classification report."""
    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


# ─── Confusion Matrix ─────────────────────────────────────────────────────────
def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    save_path: str | None = None,
    normalize: bool = True,
) -> None:
    """
    Render and optionally save a seaborn confusion matrix heatmap.

    Args:
        y_true:      Ground-truth labels.
        y_pred:      Predicted labels.
        class_names: Class name list (up to 38 for PlantVillage).
        save_path:   File path to save PNG; if None, shows interactively.
        normalize:   If True, normalize each row to [0,1].
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    n = len(class_names)
    fig_size = max(14, n // 2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    sns.heatmap(
        cm,
        annot=(n <= 20),          # Only annotate if ≤ 20 classes (readability)
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.3,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""), fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        logger.info(f"Confusion matrix saved to: {save_path}")
    else:
        plt.show()
    plt.close()


# ─── Top-K Accuracy Helper ────────────────────────────────────────────────────
def top_k_accuracy(y_true: np.ndarray, y_proba: np.ndarray, k: int = 5) -> float:
    """Return Top-K accuracy."""
    top_k = np.argsort(y_proba, axis=1)[:, -k:]
    correct = [y_true[i] in top_k[i] for i in range(len(y_true))]
    return float(np.mean(correct))


# ─── Full Evaluation Pipeline ─────────────────────────────────────────────────
def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: list[str],
    output_dir: str = "outputs/plots",
    model_name: str = "model",
) -> dict:
    """
    Run full evaluation: compute all metrics and produce confusion matrix.

    Args:
        model:       Trained Keras model.
        test_ds:     Batched test dataset.
        class_names: Ordered list of class names.
        output_dir:  Directory to save confusion matrix plot.
        model_name:  Used for naming output files.

    Returns:
        Dictionary of metric name → value.
    """
    logger.info("Collecting predictions...")
    y_true, y_pred, y_proba = collect_predictions(model, test_ds, class_names)

    metrics = compute_metrics(y_true, y_pred, class_names)
    top5    = top_k_accuracy(y_true, y_proba, k=5)
    metrics["top5_accuracy"] = top5

    logger.info("─" * 50)
    for k, v in metrics.items():
        logger.info(f"  {k:<25s}: {v:.4f}")
    logger.info("─" * 50)

    print_full_report(y_true, y_pred, class_names)

    # Confusion matrix
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cm_path = str(Path(output_dir) / f"{model_name}_confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, class_names, save_path=cm_path)

    return metrics


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained plant disease model")
    parser.add_argument("--model",    required=True, help="Path to .keras model file")
    parser.add_argument("--data_dir", required=True, help="Dataset directory (class subdirs)")
    parser.add_argument("--config",   default="configs/config.yaml")
    parser.add_argument("--output_dir", default="outputs/plots")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model = tf.keras.models.load_model(args.model)

    ds_factory = PlantDiseaseDataset(
        data_dir   = args.data_dir,
        image_size = cfg["data"]["image_size"],
        batch_size = cfg["data"]["batch_size"],
    )
    _, _, test_ds = ds_factory.build()

    evaluate_model(
        model,
        test_ds,
        class_names = ds_factory.class_names,
        output_dir  = args.output_dir,
        model_name  = Path(args.model).stem,
    )
