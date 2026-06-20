"""
plot_metrics.py
───────────────
Visualization utilities for training curves, class distributions,
and performance reports.
"""

import logging
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# ─── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#1a1a2e",
    "axes.facecolor":    "#16213e",
    "axes.edgecolor":    "#e0e0e0",
    "axes.labelcolor":   "#e0e0e0",
    "xtick.color":       "#e0e0e0",
    "ytick.color":       "#e0e0e0",
    "text.color":        "#e0e0e0",
    "grid.color":        "#2a2a4a",
    "grid.alpha":        0.5,
    "legend.facecolor":  "#1a1a2e",
    "legend.edgecolor":  "#444",
    "font.family":       "DejaVu Sans",
    "font.size":         11,
})

PALETTE = ["#00b4d8", "#e63946", "#2ecc71", "#f4a261", "#9b59b6"]


# ─── Training Curves ─────────────────────────────────────────────────────────
def plot_training_curves(
    history: dict,
    save_path: Optional[str] = None,
    model_name: str = "Model",
) -> None:
    """
    Plot training & validation loss and accuracy side by side.

    Args:
        history:    Dictionary with keys 'loss', 'val_loss', 'accuracy',
                    'val_accuracy' (as returned by model.fit().history).
        save_path:  File path to save the figure. Shows interactively if None.
        model_name: Title label for the figure.
    """
    epochs = range(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training History — {model_name}", fontsize=15, fontweight="bold", y=1.02)

    # ── Loss ──────────────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, history["loss"],     color=PALETTE[0], lw=2, label="Train Loss")
    ax.plot(epochs, history["val_loss"], color=PALETTE[1], lw=2, linestyle="--", label="Val Loss")
    ax.fill_between(epochs, history["loss"], history["val_loss"],
                    alpha=0.08, color=PALETTE[2])
    ax.set_xlabel("Epoch");  ax.set_ylabel("Loss")
    ax.set_title("Loss Curve");  ax.legend();  ax.grid(True)

    # ── Accuracy ──────────────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(epochs, history["accuracy"],     color=PALETTE[0], lw=2, label="Train Acc")
    ax.plot(epochs, history["val_accuracy"], color=PALETTE[1], lw=2, linestyle="--", label="Val Acc")
    ax.fill_between(epochs, history["accuracy"], history["val_accuracy"],
                    alpha=0.08, color=PALETTE[3])
    ax.set_xlabel("Epoch");  ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Curve");  ax.legend();  ax.grid(True)

    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Class Distribution ───────────────────────────────────────────────────────
def plot_class_distribution(
    dataset_dir: str,
    save_path: Optional[str] = None,
    top_n: int = 30,
) -> None:
    """
    Bar chart of the number of images per class in a directory.

    Args:
        dataset_dir: Root dir with class sub-folders.
        save_path:   File path to save.
        top_n:       Only show the top-N classes by count.
    """
    class_counts = {}
    for cls in sorted(Path(dataset_dir).iterdir()):
        if not cls.is_dir():
            continue
        count = sum(1 for f in cls.iterdir()
                    if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        class_counts[cls.name] = count

    if not class_counts:
        logger.warning(f"No class directories found in '{dataset_dir}'")
        return

    # Sort descending, take top-N
    sorted_items = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    labels, counts = zip(*sorted_items)
    short_labels   = [l.replace("___", "\n").replace("_", " ") for l in labels]

    n = len(labels)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, n))

    fig, ax = plt.subplots(figsize=(max(14, n // 2), 6))
    bars = ax.bar(range(n), counts, color=colors, edgecolor="none", width=0.7)
    ax.set_xticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Image Count")
    ax.set_title(f"Dataset Class Distribution (Top {top_n})", fontsize=13, fontweight="bold")

    # Value labels on bars
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(cnt), ha="center", va="bottom", fontsize=7)

    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Metrics Dashboard ────────────────────────────────────────────────────────
def plot_metrics_dashboard(
    metrics: dict,
    model_name: str = "Model",
    save_path: Optional[str] = None,
) -> None:
    """
    Horizontal bar chart of all evaluation metrics.

    Args:
        metrics:    Dict of metric_name → float value (all should be 0-1).
        model_name: Label for the title.
        save_path:  File path to save.
    """
    keys   = list(metrics.keys())
    values = [metrics[k] for k in keys]

    fig, ax = plt.subplots(figsize=(10, max(4, len(keys) * 0.6)))
    colors  = [PALETTE[0] if v >= 0.8 else PALETTE[3] if v >= 0.6 else PALETTE[1] for v in values]
    bars    = ax.barh(keys, values, color=colors, edgecolor="none", height=0.6)

    for bar, val in zip(bars, values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10)

    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Score")
    ax.set_title(f"Evaluation Metrics — {model_name}", fontsize=13, fontweight="bold")
    ax.axvline(0.9, color=PALETTE[2], linestyle="--", alpha=0.5, label="0.90 target")
    ax.legend()
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Sample Predictions Grid ──────────────────────────────────────────────────
def plot_sample_predictions(
    images: list,
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
    save_path: Optional[str] = None,
    grid_size: tuple = (4, 4),
) -> None:
    """
    Display a grid of sample images with true and predicted labels.

    Args:
        images:      List of (H, W, 3) float arrays in [0, 1].
        y_true:      Ground truth class name strings.
        y_pred:      Predicted class name strings.
        confidences: Confidence scores for predicted classes.
        save_path:   File path to save.
        grid_size:   (rows, cols) for the subplot grid.
    """
    rows, cols = grid_size
    n          = min(len(images), rows * cols)
    fig, axes  = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes       = axes.flatten()

    for i in range(n):
        ax    = axes[i]
        label = y_true[i].replace("___", "\n").replace("_", " ")
        pred  = y_pred[i].replace("___", "\n").replace("_", " ")
        ok    = y_true[i] == y_pred[i]
        color = "#2ecc71" if ok else "#e63946"

        ax.imshow(np.clip(images[i], 0, 1))
        ax.set_title(f"True: {label}\nPred: {pred}\n({confidences[i]*100:.1f}%)",
                     fontsize=7, color=color, fontweight="bold")
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(2.5)

    # Hide empty subplots
    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=13, y=1.01)
    plt.tight_layout()
    _save_or_show(fig, save_path)


# ─── Internal Helper ─────────────────────────────────────────────────────────
def _save_or_show(fig, save_path: Optional[str]) -> None:
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        logger.info(f"Plot saved to: {save_path}")
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)
