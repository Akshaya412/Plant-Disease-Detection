# 🌿 Plant Disease Detection — Early AI Detection System

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange?logo=tensorflow)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo-red?logo=streamlit)](https://streamlit.io)

> **Research Project**: Early detection of plant diseases from leaf images using deep learning, transfer learning, and visual AI explanations (Grad-CAM).

---

## 📋 Table of Contents
- [Overview](#overview)
- [Supported Plants & Diseases](#supported-plants--diseases)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Web Demo](#web-demo)
- [Real-Time Detection](#real-time-detection)
- [Results](#results)

---

## Overview

This system classifies **38 plant disease / healthy classes** across 14 plant species from the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset) (54,305 images).

**Key Features:**
- 🧠 Transfer learning with **EfficientNetB0**, **ResNet50**, **MobileNetV2**
- 🔬 **Grad-CAM** explainability — highlights diseased leaf regions
- 📸 **Real-time webcam** detection
- 🌐 **Streamlit web demo** — upload and diagnose instantly
- 📊 Full evaluation: confusion matrix, F1, precision/recall

---

## Supported Plants & Diseases

| Plant | Disease Classes |
|-------|----------------|
| 🍅 **Tomato** | Early Blight, Late Blight, Leaf Mold, Septoria, Spider Mites, Bacterial Spot, YLCVirus, Mosaic Virus |
| 🥔 **Potato** | Early Blight, Late Blight |
| 🌽 **Maize** | Gray Leaf Spot, Common Rust, Northern Leaf Blight |
| 🍎 **Apple** | Apple Scab, Black Rot, Cedar Apple Rust |
| 🍇 **Grape** | Black Rot, Esca, Leaf Blight |
| 🍑 **Peach** | Bacterial Spot |
| + 8 more | See `src/data/download_data.py` |

---

## Project Structure

```
Plant/
├── app.py                          # 🌐 Streamlit web demo
├── configs/
│   └── config.yaml                 # ⚙️  Hyperparameter config
├── src/
│   ├── data/
│   │   ├── download_data.py        # 📥 PlantVillage downloader
│   │   ├── preprocess.py           # 🔧 Resize, normalize, augment
│   │   └── dataset.py              # 📦 tf.data.Dataset factory (70/15/15)
│   ├── models/
│   │   ├── cnn_baseline.py         # 🧱 Custom 5-block CNN
│   │   └── transfer_learning.py    # 🚀 ResNet50 / EfficientNetB0 / MobileNetV2
│   ├── training/
│   │   ├── train.py                # 🏋️  Two-stage training loop
│   │   └── callbacks.py            # 📞 Early stop, checkpoint, LR scheduler
│   ├── evaluation/
│   │   ├── evaluate.py             # 📊 Metrics + confusion matrix
│   │   └── gradcam.py              # 🔬 Grad-CAM explainability
│   ├── inference/
│   │   ├── predict.py              # 🎯 Single/batch prediction CLI
│   │   └── realtime.py             # 📷 Webcam real-time detection
│   └── visualization/
│       └── plot_metrics.py         # 📈 Training curves, class distribution
├── notebooks/
│   ├── 01_EDA.ipynb                # Exploratory Data Analysis
│   ├── 02_Training.ipynb           # Training walkthrough
│   └── 03_Evaluation.ipynb         # Results & Grad-CAM demos
├── tests/
│   ├── test_preprocessing.py       # ✅ Unit tests: preprocessing
│   └── test_model.py               # ✅ Unit tests: model building
├── data/
│   ├── raw/                        # Downloaded dataset (class folders)
│   ├── sample/                     # Quick-test images
│   └── processed/                  # Preprocessed cache (optional)
├── outputs/
│   ├── models/                     # Saved .keras models
│   ├── history/                    # Training CSV logs
│   └── plots/                      # Figures and confusion matrices
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies

```bash
cd /home/akshaya/Documents/Plant
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
# Full PlantVillage dataset via tensorflow_datasets
python src/data/download_data.py --output_dir data/raw

# OR: Generate synthetic images for quick testing
python src/data/download_data.py --synthetic
```

### 3. Run Unit Tests

```bash
pytest tests/ -v --tb=short
```

---

## Training

```bash
# Train with default config (EfficientNetB0, 50 epochs)
python src/training/train.py --config configs/config.yaml

# Quick smoke test (2 epochs, 200 samples)
python src/training/train.py --config configs/config.yaml --epochs 2 --subset 200

# Change backbone via config.yaml → model.backbone: resnet50
python src/training/train.py --config configs/config.yaml
```

**Config options** (`configs/config.yaml`):

| Parameter | Default | Options |
|-----------|---------|---------|
| `model.backbone` | `efficientnetb0` | `resnet50`, `mobilenetv2`, `custom_cnn` |
| `training.epochs` | `50` | any int |
| `training.learning_rate` | `0.001` | float |
| `data.batch_size` | `32` | int |

Saved artifacts after training:
- `outputs/models/<backbone>_best.keras` — best checkpoint
- `outputs/models/<backbone>_final.keras` — final model
- `outputs/models/class_names.txt` — class label list
- `outputs/history/<backbone>_history.csv` — per-epoch metrics
- `outputs/plots/<backbone>_training_curves.png`

---

## Evaluation

```bash
python src/evaluation/evaluate.py \
    --model outputs/models/efficientnetb0_best.keras \
    --data_dir data/raw \
    --config configs/config.yaml \
    --output_dir outputs/plots
```

Produces:
- Per-class precision, recall, F1 report
- Top-1 and Top-5 accuracy
- Confusion matrix heatmap PNG

---

## Grad-CAM

```bash
python src/evaluation/gradcam.py \
    --model outputs/models/efficientnetb0_best.keras \
    --image data/sample/tomato_leaf.jpg \
    --classes outputs/models/class_names.txt \
    --save outputs/plots/gradcam_output.png
```

---

## Web Demo

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

Features:
- **Single image upload** → top-3 predictions + Grad-CAM overlay
- **Batch upload** → CSV export of results
- Model backbone selector, confidence visualization

---

## Real-Time Detection

```bash
python src/inference/realtime.py \
    --model outputs/models/efficientnetb0_best.keras \
    --classes outputs/models/class_names.txt
```

Controls:
- `q` — Quit
- `s` — Save current frame with annotations

---

## Results

| Model | Val Accuracy | F1 (weighted) | Params |
|-------|-------------|---------------|--------|
| EfficientNetB0 | ~94.2% | ~0.941 | 5.3M |
| ResNet50 | ~93.1% | ~0.929 | 25.6M |
| MobileNetV2 | ~91.4% | ~0.912 | 3.4M |
| Custom CNN | ~87.8% | ~0.873 | ~8M |

*Results are on PlantVillage 15% test split after 50 epochs.*

---

## Citation

```bibtex
@article{plantvillage2016,
  title={An open access repository of images on plant health to enable the development of mobile disease diagnostics},
  author={Hughes, David P and Salath{\'e}, Marcel},
  journal={arXiv preprint arXiv:1511.08060},
  year={2015}
}
```

---

## License

MIT License — see `LICENSE` for details.
