# MELORA — Skin Lesion Classification

An experimental deep learning research platform for classifying dermoscopic skin lesion images into seven categories using transfer learning with ResNet50.

## Overview

MELORA uses computer vision and deep learning to classify skin lesion images. It includes model evaluation, visual explainability through Grad-CAM, and an interactive Streamlit interface.

The project compares three approaches:
- Custom CNN trained from scratch
- Pretrained ResNet50
- Fine-tuned ResNet50

## Dataset

**HAM10000 — Human Against Machine with 10,000 training images**

- 10,015 dermoscopic images
- Seven diagnostic categories
- Metadata provided through `HAM10000_metadata.csv`
- Images stored across two image directories

### Classification categories

| Code | Category |
|---|---|
| akiec | Actinic keratoses |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

## Methodology

1. Dataset inspection and exploratory data analysis
2. Image preprocessing and normalization
3. Lesion-level training, validation and test splitting
4. Class imbalance handling using weighted loss
5. CNN model development
6. ResNet50 transfer learning
7. Fine-tuning and model evaluation
8. Grad-CAM visual explainability
9. Streamlit application development

The dataset was split using lesion IDs to reduce the risk of images from the same lesion appearing across different subsets.

## Model Comparison

Historical test-set results (not yet independently reproduced):

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Scratch CNN | 50.99% | 42.69% | 33.78% |
| Pretrained ResNet50 | 67.09% | 59.03% | 46.16% |
| Fine-tuned ResNet50 | 73.86% | 58.52% | 55.54% |

The notebook contains conflicting fine-tuned ResNet50 metrics: a manual evaluation recorded 67.29% accuracy, 59.47% balanced accuracy, and 46.56% macro F1, while the model comparison recorded 73.86%, 58.52%, and 55.54%. Neither result is currently treated as authoritative. Run the evaluation commands below before citing test results.

## Explainability

Grad-CAM is used to visualize image regions that contribute to the model's predictions.

These heatmaps provide approximate model attribution. They are not lesion segmentation masks and do not establish clinical reasoning.

## Application Features

- Upload dermoscopic images
- Seven-class image classification
- Class-wise prediction scores
- Prediction confidence display
- Grad-CAM visual explanations
- Model information and research disclaimer

## Tech Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- OpenCV
- Streamlit
- Grad-CAM

## Running the Project Locally

Clone the repository:

```bash
git clone https://github.com/spavan2708/melora.git
cd melora
```

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow opencv-python streamlit tqdm kagglehub
```

The dataset directory defaults to the KaggleHub version 2 cache path used during development. To use another location, set `MELORA_DATASET_DIR` to the directory containing `HAM10000_metadata.csv` and both image directories. Model checkpoints are intentionally excluded from Git and must be present in `models/`.

### Reproducible evaluation

Run these commands from the repository root with the project environment. They preserve the established sequential `GroupShuffleSplit` procedure and seed 42, validate the 6,412 / 1,579 / 2,024 split sizes and lesion separation, and create `artifacts/splits/ham10000_seed42.json` on first run. An existing manifest is checked and never silently replaced.

Evaluate the fine-tuned ResNet50 checkpoint:

```bash
PYTHONHASHSEED=42 MELORA_DATASET_DIR="/path/to/HAM10000" .venv/bin/python -m src.evaluate_checkpoint --model resnet50_finetuned --device mps
```

Compare all three existing checkpoints on the same test loader:

```bash
PYTHONHASHSEED=42 MELORA_DATASET_DIR="/path/to/HAM10000" .venv/bin/python -m src.compare_models --device mps
```

Omit `MELORA_DATASET_DIR` when using the development machine's default cache path. Use `--device auto` to select MPS, CUDA, or CPU automatically. Evaluation output is written to a new timestamped directory under `artifacts/evaluations/`; each run contains metrics, a confusion matrix, per-image labels and scores, checkpoint and split hashes, configuration, and software/device versions. Evaluation directories are ignored by Git.

For notebook training reproducibility, start Jupyter with `PYTHONHASHSEED=42`; the notebook seeds Python, NumPy, PyTorch, and data-loader shuffling when its first cell runs. PyTorch deterministic operations are requested with warnings enabled. MPS and platform libraries may still produce small nondeterministic differences, so MELORA does not claim bitwise determinism across devices or software versions.

### Phase 2 E0-E4 screening

The approved sequential runner uses `best_resnet50.pth` as the common initialization, evaluates only train and validation data, and writes one subdirectory per experiment under `models/experiments/`. Each directory contains `config.json`, `metadata.json`, `training.log`, per-epoch `history.json` and `history.csv`, and the best validation-selected checkpoint. The root directory contains the sequential screen summary. E4 uses longest-edge resize and centered mean-color padding; its RGB fill is derived from the ImageNet mean so the padded pixels normalize close to zero. If E4 is selected, use `--transform-variant aspect_pad` for finalized evaluation and set the matching inference transform before deploying that model.

```bash
PYTHONHASHSEED=42 MELORA_DATASET_DIR="/path/to/HAM10000" .venv/bin/python -m src.train_experiment --device mps
```

The default runner runs E0 through E4 sequentially with seed 42. `--seed` and `--experiments` allow explicitly controlled follow-up runs; selected experiments must begin with E0 so regression flags have a baseline. Training-selection checkpoints are chosen by validation macro F1, with validation balanced accuracy as the tie-breaker. Test data is not loaded by the runner.

### Phase 2 seed repeatability

The approved repeatability runner reuses the original seed-42 E0/E1/E3 results only after verifying exact configuration, split-manifest, and initialization checkpoint provenance. It runs the same three variants sequentially for seeds 21 and 84, then writes per-class metrics, true-positive counts, per-epoch loss/metrics, and mean/sample-standard-deviation summaries beneath a new directory in `models/experiments/`.

```bash
.venv/bin/python -m src.run_seed_repeats --device mps
```

The runner uses the local HAM10000 cache when `MELORA_DATASET_DIR` is omitted. It does not load or evaluate the test split. Three-seed summaries are descriptive and do not establish statistical significance.

Launch the application:

```bash
streamlit run app.py
```

## Project Structure

```text
skin-cancer-classifier/
│
├── models/
│   ├── best_cnn.pth
│   ├── best_resnet50.pth
│   └── best_resnet50_finetuned.pth
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── config.py
│   ├── data.py
│   ├── evaluate_checkpoint.py
│   ├── model.py
│   ├── resnet_model.py
│   ├── predict.py
│   ├── evaluate.py
│   └── compare_models.py
│
├── app.py
├── download_dataset.py
├── inspect_dataset.py
├── test_prediction.py
├── model_comparison.csv
├── model_comparison.json
└── README.md
```

*The structure above describes the main project components; additional files may exist.*

## Phase 4 sampler intensity sweep

The controlled sampler sweep uses unweighted cross entropy for all sampler
strengths and per-image weights `training_class_count ** (-alpha)`, with
replacement and 6,412 draws per epoch. It runs the alpha 0.50 / seed 21 pilot
first, then continues the approved runs sequentially. It requires Apple MPS on
the intended Mac:

```bash
./.venv/bin/python -m src.run_sampler_intensity --device mps
```

To run only the pilot:

```bash
./.venv/bin/python -m src.run_sampler_intensity --device mps --pilot-only
```

Outputs are written to a new timestamped directory under
`models/experiments/phase4_sampler_intensity_<timestamp>/`. The fixed test
partition is not loaded by this runner.

## Limitations

- The dataset has substantial class imbalance.
- Performance varies across diagnostic categories.
- Some classes have relatively few test samples.
- Grad-CAM visualizations are approximate.
- Model predictions may be incorrect, including for potentially serious conditions.

## Disclaimer

**MELORA is an experimental academic research prototype. It is not a clinically validated diagnostic system.**

Predictions and confidence scores must not be used for medical diagnosis, treatment decisions, or self-assessment. Consult a qualified healthcare professional for medical concerns.

## Author

Developed as a deep learning and computer vision project.
