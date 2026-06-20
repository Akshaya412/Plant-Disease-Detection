"""
gradcam.py
──────────
Gradient-weighted Class Activation Mapping (Grad-CAM) for visual explanations.

Given a trained CNN model and an input image, Grad-CAM computes a heatmap that
highlights the image regions most responsible for the model's prediction.

References:
    Selvaraju et al. (2017) — https://arxiv.org/abs/1610.02391
"""

from __future__ import annotations

import logging
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm

logger = logging.getLogger(__name__)


# ─── Grad-CAM Implementation ──────────────────────────────────────────────────
class GradCAM:
    """
    Grad-CAM implementation for TensorFlow/Keras models.

    Args:
        model:      Trained Keras model.
        layer_name: Name of the last convolutional layer to hook gradients from.
                    If None, the last Conv2D layer is auto-detected.
    """

    def __init__(self, model: tf.keras.Model, layer_name: str | None = None):
        self.model = model

        if layer_name is None:
            layer_name = self._find_last_conv_layer()
        self.layer_name = layer_name
        logger.info(f"GradCAM target layer: '{self.layer_name}'")

        # Build gradient model: inputs → (target_layer output, model output)
        self.grad_model = tf.keras.Model(
            inputs  = model.inputs,
            outputs = [model.get_layer(self.layer_name).output, model.output],
        )

    def _find_last_conv_layer(self) -> str:
        """Auto-detect the last Conv2D layer in the model."""
        # First try direct layers in the model
        for layer in reversed(self.model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D,)):
                return layer.name
        # Then look inside sub-models (e.g. backbone)
        for layer in reversed(self.model.layers):
            if hasattr(layer, "layers"):
                for sub in reversed(layer.layers):
                    if isinstance(sub, tf.keras.layers.Conv2D):
                        return sub.name
        raise ValueError("No Conv2D layer found in the model.")

    def compute_heatmap(
        self,
        img_array: np.ndarray,
        class_idx: int | None = None,
    ) -> np.ndarray:
        """
        Compute normalized Grad-CAM heatmap for a given image.

        Args:
            img_array:  Preprocessed image array of shape (1, H, W, 3).
            class_idx:  Class index to explain. If None, uses the predicted class.

        Returns:
            Heatmap as a float32 NumPy array normalized to [0, 1], shape (H, W).
        """
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_array, training=False)
            if class_idx is None:
                class_idx = int(tf.argmax(predictions[0]))
            # Scalar loss: score for the target class
            loss = predictions[:, class_idx]

        # Gradients of the class score w.r.t. last conv feature maps
        grads = tape.gradient(loss, conv_outputs)          # (1, H', W', C')

        # Pool gradients across spatial dimensions
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C',)

        # Weight feature maps by pooled gradients
        conv_outputs = conv_outputs[0]                      # (H', W', C')
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]  # (H', W', 1)
        heatmap = tf.squeeze(heatmap)                       # (H', W')

        # ReLU and normalize
        heatmap = tf.nn.relu(heatmap)
        heatmap = heatmap.numpy()
        if heatmap.max() > 0:
            heatmap /= heatmap.max()

        return heatmap.astype(np.float32)


# ─── Overlay Helper ───────────────────────────────────────────────────────────
def overlay_gradcam(
    original_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Blend a Grad-CAM heatmap with the original image.

    Args:
        original_img: Original image as uint8 NumPy array (H, W, 3).
        heatmap:      Normalized heatmap float32 array (arbitrary H', W').
        alpha:        Weight for the heatmap overlay (0 = no overlay, 1 = full).
        colormap:     OpenCV colormap constant.

    Returns:
        Blended uint8 NumPy array of shape (H, W, 3).
    """
    # Resize heatmap to match original image
    h, w = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend
    superimposed = cv2.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)
    return superimposed


# ─── Visualization ────────────────────────────────────────────────────────────
def visualize_gradcam(
    model: tf.keras.Model,
    img_path: str,
    class_names: list[str],
    image_size: int = 224,
    save_path: str | None = None,
    layer_name: str | None = None,
) -> None:
    """
    Generate and display (or save) a Grad-CAM visualization for an image.

    Args:
        model:       Trained Keras model.
        img_path:    Path to input image file.
        class_names: List of class name strings.
        image_size:  Model input spatial dimension.
        save_path:   If given, saves the figure to this path instead of showing.
        layer_name:  Target convolutional layer name.
    """
    from src.data.preprocess import preprocess_single_image

    # Load and preprocess for model
    img_array = preprocess_single_image(img_path, size=image_size, imagenet_norm=True)

    # Load original image for display
    original = cv2.imread(img_path)
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    original = cv2.resize(original, (image_size, image_size))

    # Run Grad-CAM
    gcam   = GradCAM(model, layer_name)
    preds  = model.predict(img_array, verbose=0)[0]
    cls_id = int(np.argmax(preds))
    conf   = float(preds[cls_id]) * 100

    heatmap     = gcam.compute_heatmap(img_array, class_idx=cls_id)
    overlaid    = overlay_gradcam(original, heatmap, alpha=0.4)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original);      axes[0].set_title("Original Image"); axes[0].axis("off")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM Heatmap"); axes[1].axis("off")
    axes[2].imshow(overlaid);      axes[2].set_title(f"Overlay\n{class_names[cls_id]} ({conf:.1f}%)"); axes[2].axis("off")

    fig.suptitle("Grad-CAM Explainability Visualization", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Grad-CAM plot saved to: {save_path}")
    else:
        plt.show()
    plt.close()


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for a plant image")
    parser.add_argument("--model",   required=True, help="Path to .keras model")
    parser.add_argument("--image",   required=True, help="Path to input image")
    parser.add_argument("--classes", default="outputs/models/class_names.txt")
    parser.add_argument("--save",    default=None, help="Path to save output PNG")
    parser.add_argument("--layer",   default=None, help="Target conv layer name")
    args = parser.parse_args()

    model_      = tf.keras.models.load_model(args.model)
    class_names = open(args.classes).read().splitlines()
    visualize_gradcam(model_, args.image, class_names, save_path=args.save, layer_name=args.layer)
