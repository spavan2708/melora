# MELORA — Skin Lesion Classification

MELORA is an experimental deep learning research platform for seven-class dermoscopic skin lesion classification using ResNet50, PyTorch and the HAM10000 dataset.

It combines controlled model experiments, probability calibration, Grad-CAM explainability and an interactive Streamlit application.

> **Disclaimer:** MELORA is an academic research prototype, not a clinically validated diagnostic system. Its predictions must not be used for medical diagnosis or treatment decisions.

## Features

- Seven-class dermoscopic image classification
- Fine-tuned ResNet50 architecture
- Class-wise prediction probabilities
- Validation-fitted temperature scaling
- Grad-CAM visual explainability
- Interactive Streamlit interface
- Lesion-level dataset splitting
- Controlled experiments for class imbalance and learning-rate scheduling

## Dataset

**HAM10000 — Human Against Machine with 10,000 training images**

- 10,015 dermoscopic images
- 7,470 unique lesion IDs
- Seven diagnostic categories
- Metadata: `HAM10000_metadata.csv`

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
3. Lesion-level train, validation and test splitting
4. CNN training and ResNet50 transfer learning
5. Fine-tuning and class-imbalance experiments
6. Controlled sampler-intensity comparisons
7. Learning-rate scheduler comparison
8. Validation-based temperature scaling
9. Grad-CAM visual explainability
10. Final evaluation on the held-out test set

The fixed split uses seed 42 and lesion IDs to reduce data leakage between subsets.

| Subset | Images |
|---|---:|
| Training | 6,412 |
| Validation | 1,579 |
| Test | 2,024 |

## Final Model

The selected model is the Phase 5.2 control experiment: fine-tuned ResNet50 without a learning-rate scheduler.

The final checkpoint is evaluated using the untouched test split.

### Final test results

| Metric | Result |
|---|---:|
| Accuracy | 75.69% |
| Balanced accuracy | 53.39% |
| Macro F1 | 54.75% |
| Weighted F1 | 75.86% |

### Probability calibration

Temperature scaling was fitted using validation data only.

- Temperature: 1.465448
- Test ECE before calibration: 12.17%
- Test ECE after calibration: 6.73%
- Test Brier score before: 0.3523
- Test Brier score after: 0.3292
- Test NLL before: 0.7791
- Test NLL after: 0.6536

Calibration improved the reported probability-quality metrics without changing predicted classes or classification accuracy.

## Explainability

MELORA uses Grad-CAM to visualize image regions that contribute to a model prediction.

These visualizations are approximate model attributions. They are not lesion segmentation masks and do not establish clinical reasoning.

## Project Structure

```text
melora/
├── app.py
├── requirements.txt
├── README.md
├── download_dataset.py
├── inspect_dataset.py
├── test_prediction.py
├── artifacts/
│   └── splits/
├── models/
│   └── [model checkpoints are not tracked]
├── notebooks/
└── src/
    ├── config.py
    ├── data.py
    ├── model.py
    ├── predict.py
    ├── resnet_model.py
    ├── train_experiment.py
    └── evaluate.py
git clone https://github.com/spavan2708/melora.git
cd melora
