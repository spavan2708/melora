# DermaAI — Skin Lesion Classification

An experimental deep learning research platform for classifying dermoscopic skin lesion images into seven categories using transfer learning with ResNet50.

## Overview

DermaAI uses computer vision and deep learning to classify skin lesion images. It includes model evaluation, visual explainability through Grad-CAM, and an interactive Streamlit interface.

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

Test-set results:

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Scratch CNN | 50.99% | 42.69% | 33.78% |
| Pretrained ResNet50 | 67.09% | 59.03% | 46.16% |
| Fine-tuned ResNet50 | **73.86%** | 58.52% | **55.54%** |

Fine-tuned ResNet50 achieved the highest overall accuracy and Macro F1 among the three evaluated models.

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
git clone YOUR_GITHUB_REPOSITORY_URL
cd skin-cancer-classifier
```

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow opencv-python streamlit tqdm
```

Download the HAM10000 dataset using the project's dataset download script and ensure the model checkpoint is available.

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

## Limitations

- The dataset has substantial class imbalance.
- Performance varies across diagnostic categories.
- Some classes have relatively few test samples.
- Grad-CAM visualizations are approximate.
- Model predictions may be incorrect, including for potentially serious conditions.

## Disclaimer

**DermaAI is an experimental academic research prototype. It is not a clinically validated diagnostic system.**

Predictions and confidence scores must not be used for medical diagnosis, treatment decisions, or self-assessment. Consult a qualified healthcare professional for medical concerns.

## Author

Developed as a deep learning and computer vision project.