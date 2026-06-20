"""
dataset.py
──────────
PlantDisease tf.data.Dataset factory.

Loads images from a directory structure:
    root/
      class_name_1/  *.png  *.jpg
      class_name_2/  ...

Splits into train / validation / test datasets (70 / 15 / 15 by default).
"""

import os
import pathlib
import logging
from typing import Tuple

import tensorflow as tf

from src.data.preprocess import (
    build_augmentation_layer,
    apply_augmentation,
    resize_and_normalize,
)

logger = logging.getLogger(__name__)


# ─── Dataset Factory ──────────────────────────────────────────────────────────
class PlantDiseaseDataset:
    """
    Wraps a directory-based image dataset as three tf.data.Dataset objects.

    Directory structure expected:
        data_dir/
          Tomato___Early_blight/  img0001.png  img0002.jpg ...
          Tomato___healthy/       ...
          ...

    Attributes:
        class_names (list[str]): Sorted list of class folder names.
        num_classes (int):       Number of unique disease / healthy classes.
    """

    def __init__(
        self,
        data_dir: str,
        image_size: int = 224,
        batch_size: int = 32,
        train_split: float = 0.70,
        val_split: float = 0.15,
        seed: int = 42,
        imagenet_norm: bool = True,
        augmentation_cfg: dict = None,
    ):
        """
        Args:
            data_dir:        Root directory with one sub-folder per class.
            image_size:      Target square image dimension.
            batch_size:      Mini-batch size.
            train_split:     Fraction used for training.
            val_split:       Fraction used for validation (rest → test).
            seed:            Random seed for reproducibility.
            imagenet_norm:   Apply ImageNet mean/std normalization.
            augmentation_cfg: Dict of augmentation parameters (None → defaults).
        """
        self.data_dir = pathlib.Path(data_dir)
        self.image_size = image_size
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = 1.0 - train_split - val_split
        self.seed = seed
        self.imagenet_norm = imagenet_norm
        self.augmentation_cfg = augmentation_cfg

        # Discover class names from directory structure
        self.class_names: list[str] = sorted(
            [d.name for d in self.data_dir.iterdir() if d.is_dir()]
        )
        self.num_classes: int = len(self.class_names)
        logger.info(f"Found {self.num_classes} classes in '{data_dir}'")

        self._augmentation_model = build_augmentation_layer(augmentation_cfg)

    # ── Internal helpers ─────────────────────────────────────────────────────
    def _build_file_label_lists(self) -> Tuple[list, list]:
        """Walk the data directory and collect (file_path, int_label) pairs."""
        file_paths, labels = [], []
        for label_idx, class_name in enumerate(self.class_names):
            class_path = self.data_dir / class_name
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
                for img_file in class_path.glob(ext):
                    file_paths.append(str(img_file))
                    labels.append(label_idx)
        logger.info(f"Total samples discovered: {len(file_paths)}")
        return file_paths, labels

    def _preprocess_map(self, file_path: tf.Tensor, label: tf.Tensor):
        """tf.data.Dataset map function: decode → resize → normalize → one-hot."""
        raw = tf.io.read_file(file_path)
        image = tf.image.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = resize_and_normalize(image, self.image_size, self.imagenet_norm)
        label_oh = tf.one_hot(label, self.num_classes)
        return image, label_oh

    def _augment_map(self, image: tf.Tensor, label: tf.Tensor):
        return apply_augmentation(image, label, self._augmentation_model)

    # ── Public API ───────────────────────────────────────────────────────────
    def build(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Build train / validation / test tf.data.Dataset objects.

        Returns:
            Tuple of (train_ds, val_ds, test_ds) — batched and prefetched.
        """
        file_paths, labels = self._build_file_label_lists()
        n = len(file_paths)

        # Create full shuffled dataset
        full_ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
        full_ds = full_ds.shuffle(buffer_size=n, seed=self.seed, reshuffle_each_iteration=False)

        # Compute split sizes
        n_train = int(n * self.train_split)
        n_val   = int(n * self.val_split)

        train_ds = full_ds.take(n_train)
        val_ds   = full_ds.skip(n_train).take(n_val)
        test_ds  = full_ds.skip(n_train + n_val)

        logger.info(f"Split sizes — Train: {n_train} | Val: {n_val} | Test: {n - n_train - n_val}")

        AUTOTUNE = tf.data.AUTOTUNE

        # Training: preprocess + augment + batch + prefetch
        train_ds = (
            train_ds
            .map(self._preprocess_map, num_parallel_calls=AUTOTUNE)
            .map(self._augment_map,    num_parallel_calls=AUTOTUNE)
            .batch(self.batch_size)
            .prefetch(AUTOTUNE)
        )

        # Validation / Test: preprocess only
        val_ds = (
            val_ds
            .map(self._preprocess_map, num_parallel_calls=AUTOTUNE)
            .batch(self.batch_size)
            .prefetch(AUTOTUNE)
        )
        test_ds = (
            test_ds
            .map(self._preprocess_map, num_parallel_calls=AUTOTUNE)
            .batch(self.batch_size)
            .prefetch(AUTOTUNE)
        )

        return train_ds, val_ds, test_ds

    def class_index(self, class_name: str) -> int:
        """Return integer index for a given class name string."""
        return self.class_names.index(class_name)


# ─── Convenience Function ─────────────────────────────────────────────────────
def load_datasets(cfg: dict) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list]:
    """
    High-level helper to build datasets from a config dictionary.

    Args:
        cfg: Config dict (from config.yaml → data section).

    Returns:
        (train_ds, val_ds, test_ds, class_names)
    """
    dataset = PlantDiseaseDataset(
        data_dir       = cfg["data"]["raw_dir"],
        image_size     = cfg["data"]["image_size"],
        batch_size     = cfg["data"]["batch_size"],
        train_split    = cfg["data"]["train_split"],
        val_split      = cfg["data"]["val_split"],
        seed           = cfg["training"]["seed"],
        augmentation_cfg = cfg.get("augmentation"),
    )
    train_ds, val_ds, test_ds = dataset.build()
    return train_ds, val_ds, test_ds, dataset.class_names
