"""Shared configuration for MELORA's HAM10000 experiments."""

from __future__ import annotations

import os
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = Path(
    os.environ.get(
        "MELORA_DATASET_DIR",
        "/Users/pavans/.cache/kagglehub/datasets/"
        "kmader/skin-cancer-mnist-ham10000/versions/2",
    )
).expanduser()
METADATA_FILENAME = "HAM10000_metadata.csv"
KAGGLE_DATASET_ID = "kmader/skin-cancer-mnist-ham10000"

MODEL_DIR = PROJECT_ROOT / "models"
CHECKPOINT_PATHS = {
    "Scratch CNN": MODEL_DIR / "best_cnn.pth",
    "Pretrained ResNet50": MODEL_DIR / "best_resnet50.pth",
    "Fine-tuned ResNet50": MODEL_DIR / "best_resnet50_finetuned.pth",
}

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SPLIT_MANIFEST_PATH = ARTIFACTS_DIR / "splits" / "ham10000_seed42.json"
EVALUATIONS_DIR = ARTIFACTS_DIR / "evaluations"

CLASS_CODES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_TO_INDEX = {code: index for index, code in enumerate(CLASS_CODES)}
INDEX_TO_CLASS = {index: code for code, index in CLASS_TO_INDEX.items()}
CLASS_NAMES = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}
CLASS_DISPLAY_NAMES = tuple(CLASS_NAMES[code] for code in CLASS_CODES)
NUM_CLASSES = len(CLASS_CODES)

IMAGE_SIZE = (224, 224)
INFERENCE_TRANSFORM_VARIANT = "baseline"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRAIN_HORIZONTAL_FLIP_PROBABILITY = 0.5
TRAIN_ROTATION_DEGREES = 15

RANDOM_SEED = 42
SPLIT_TEST_SIZE = 0.20
SPLIT_VALIDATION_SIZE_WITHIN_DEVELOPMENT = 0.20
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 0
DETERMINISTIC_ALGORITHMS = True

# Existing notebook training settings, recorded centrally for reproducibility.
# This phase does not run training or change these baseline values.
CLASS_WEIGHT_SCHEME = "balanced"
CNN_EPOCHS = 5
CNN_LEARNING_RATE = 1e-3
RESNET_HEAD_EPOCHS = 5
RESNET_HEAD_LEARNING_RATE = 1e-3
RESNET_FINETUNE_EPOCHS = 5
RESNET_LAYER4_LEARNING_RATE = 1e-5
RESNET_FC_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
BASELINE_CHECKPOINT_SELECTION = "lowest validation loss"
BASELINE_TRAINING_CONFIG = {
    "cnn": {
        "optimizer": "Adam",
        "learning_rate": CNN_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "epochs": CNN_EPOCHS,
        "class_weight_scheme": CLASS_WEIGHT_SCHEME,
        "checkpoint_selection": BASELINE_CHECKPOINT_SELECTION,
    },
    "resnet50": {
        "optimizer": "Adam",
        "head_learning_rate": RESNET_HEAD_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "epochs": RESNET_HEAD_EPOCHS,
        "class_weight_scheme": CLASS_WEIGHT_SCHEME,
        "checkpoint_selection": BASELINE_CHECKPOINT_SELECTION,
    },
    "resnet50_finetuned": {
        "optimizer": "Adam",
        "layer4_learning_rate": RESNET_LAYER4_LEARNING_RATE,
        "fc_learning_rate": RESNET_FC_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "epochs": RESNET_FINETUNE_EPOCHS,
        "class_weight_scheme": CLASS_WEIGHT_SCHEME,
        "batch_norm_running_statistics": "frozen during training epochs",
        "checkpoint_selection": BASELINE_CHECKPOINT_SELECTION,
    },
}

# Approved Phase 2 screening settings. Screening uses one seed and five epochs;
# follow-up seeds and optimization experiments require review of these results.
SCREENING_EPOCHS = 5
FOCAL_GAMMA = 2.0
COLOR_JITTER_BRIGHTNESS = 0.10
COLOR_JITTER_CONTRAST = 0.10
COLOR_JITTER_SATURATION = 0.05
COLOR_JITTER_HUE = 0.0
ASPECT_PAD_FILL_RGB = tuple(round(channel * 255) for channel in IMAGENET_MEAN)
MINORITY_MONITOR_CODES = ("mel", "akiec", "df")
MINORITY_MAJOR_RECALL_DROP = 0.10
MINORITY_MAJOR_F1_DROP = 0.10


def select_device(preference: str = "auto") -> torch.device:
    """Select a requested available accelerator, or fall back for auto."""
    if preference == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(preference)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available in this runtime")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this runtime")
    return device

