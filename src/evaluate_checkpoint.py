"""Reproducible evaluation of one saved MELORA checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import sklearn
import torch
import torchvision

from src.config import (
    CHECKPOINT_PATHS,
    BASELINE_TRAINING_CONFIG,
    CLASS_CODES,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    EVALUATIONS_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    METADATA_FILENAME,
    NUM_CLASSES,
    RANDOM_SEED,
    SPLIT_MANIFEST_PATH,
    select_device,
)
from src.data import (
    build_dataloaders,
    build_datasets,
    class_weights_from_training_data,
    create_splits,
    ensure_split_manifest,
    load_metadata,
    resolve_dataset_dir,
    set_reproducibility,
    sha256_file,
)
from src.evaluate import evaluate_model
from src.model import SkinCancerCNN
from src.resnet_model import create_resnet50


MODEL_KEYS = {
    "cnn": "Scratch CNN",
    "resnet50": "Pretrained ResNet50",
    "resnet50_finetuned": "Fine-tuned ResNet50",
}


def resolve_device(device_name: str = "auto") -> torch.device:
    return select_device(device_name)


def build_evaluation_context(
    dataset_dir: str | Path | None = None,
    manifest_path: str | Path = SPLIT_MANIFEST_PATH,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = RANDOM_SEED,
    transform_variant: str = "baseline",
):
    metadata = load_metadata(dataset_dir)
    splits = create_splits(metadata, seed=seed)
    metadata_path = resolve_dataset_dir(dataset_dir) / METADATA_FILENAME
    manifest_path = ensure_split_manifest(
        splits, metadata_path, manifest_path, seed=seed
    )
    datasets = build_datasets(splits, transform_variant=transform_variant)
    loaders = build_dataloaders(
        datasets,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )
    weights = class_weights_from_training_data(splits["train"])
    return metadata, splits, datasets, loaders, weights, Path(manifest_path)


def load_checkpoint_model(
    model_key: str,
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, Path]:
    if model_key not in MODEL_KEYS:
        raise ValueError(f"Unknown model key: {model_key}")
    path = Path(checkpoint_path) if checkpoint_path else CHECKPOINT_PATHS[MODEL_KEYS[model_key]]
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    device = device or resolve_device()

    if model_key == "cnn":
        model = SkinCancerCNN(num_classes=NUM_CLASSES)
    else:
        # Complete checkpoints include the backbone; do not fetch ImageNet weights.
        model = create_resnet50(num_classes=NUM_CLASSES, pretrained=False)

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(key, str) for key in state
    ):
        raise TypeError(
            "Expected a state_dict checkpoint. Checkpoint migration is not "
            "performed automatically."
        )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, path


def _state_dict_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def environment_info(device: torch.device) -> dict:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "Pillow": PIL.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(device),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_algorithms_warn_only": True,
        "determinism_note": (
            "Best effort only. MPS and platform libraries may have unsupported "
            "or nondeterministic operations; results are not promised bitwise "
            "identical across devices or software versions."
        ),
    }


def run_checkpoint_evaluation(
    model_key: str,
    checkpoint_path: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    manifest_path: str | Path = SPLIT_MANIFEST_PATH,
    output_dir: str | Path | None = None,
    device_name: str = "auto",
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = RANDOM_SEED,
    transform_variant: str = "baseline",
) -> Path:
    set_reproducibility(seed)
    device = resolve_device(device_name)
    _, splits, datasets, loaders, class_weights, manifest = build_evaluation_context(
        dataset_dir=dataset_dir,
        manifest_path=manifest_path,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        transform_variant=transform_variant,
    )
    model, checkpoint = load_checkpoint_model(model_key, checkpoint_path, device)

    weights_before = _state_dict_sha256(model)
    results = evaluate_model(model, loaders["test"], device, CLASS_DISPLAY_NAMES)
    weights_after = _state_dict_sha256(model)
    if weights_before != weights_after:
        raise RuntimeError("Model state changed during evaluation")

    run_dir = Path(output_dir) if output_dir else EVALUATIONS_DIR / (
        f"{model_key}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    per_class = {
        name: {
            "precision": float(results["report"][name]["precision"]),
            "recall": float(results["report"][name]["recall"]),
            "f1": float(results["report"][name]["f1-score"]),
            "support": int(results["report"][name]["support"]),
        }
        for name in CLASS_DISPLAY_NAMES
    }
    metrics = {
        "accuracy": float(results["accuracy"]),
        "balanced_accuracy": float(results["balanced_accuracy"]),
        "macro_f1": float(results["macro_f1"]),
        "weighted_f1": float(results["weighted_f1"]),
        "per_class": per_class,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    matrix = pd.DataFrame(
        results["confusion_matrix"],
        index=CLASS_DISPLAY_NAMES,
        columns=CLASS_DISPLAY_NAMES,
    )
    matrix.index.name = "true_label"
    matrix.to_csv(run_dir / "confusion_matrix.csv")

    test_frame = splits["test"].reset_index(drop=True)
    predictions = results["predictions"]
    labels = results["labels"]
    probabilities = results["probabilities"]
    prediction_frame = pd.DataFrame(
        {
            "image_id": test_frame["image_id"].astype(str),
            "lesion_id": test_frame["lesion_id"].astype(str),
            "true_index": labels,
            "true_code": [CLASS_CODES[int(index)] for index in labels],
            "true_class": [CLASS_NAMES[CLASS_CODES[int(index)]] for index in labels],
            "predicted_index": predictions,
            "predicted_code": [CLASS_CODES[int(index)] for index in predictions],
            "predicted_class": [
                CLASS_NAMES[CLASS_CODES[int(index)]] for index in predictions
            ],
        }
    )
    for index, code in enumerate(CLASS_CODES):
        prediction_frame[f"score_{code}"] = probabilities[:, index]
    prediction_frame.to_csv(run_dir / "predictions.csv", index=False)

    run_metadata = {
        "model_key": model_key,
        "model_name": MODEL_KEYS[model_key],
        "architecture": "SkinCancerCNN" if model_key == "cnn" else "torchvision ResNet50",
        "checkpoint_filename": checkpoint.name,
        "checkpoint_sha256": sha256_file(checkpoint),
        "evaluated_state_dict_sha256_before": weights_before,
        "evaluated_state_dict_sha256_after": weights_after,
        "split_manifest": str(manifest),
        "split_manifest_sha256": sha256_file(manifest),
        "split_method": "sequential GroupShuffleSplit by lesion_id, random_state=42 twice",
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "class_weights_from_training_split_only": class_weights,
        "configuration": {
            "seed": seed,
            "class_codes_in_index_order": list(CLASS_CODES),
            "image_size": list(IMAGE_SIZE),
            "normalization_mean": list(IMAGENET_MEAN),
            "normalization_std": list(IMAGENET_STD),
            "resize": "Resize((224, 224)); direct square resize",
            "test_transform": f"{transform_variant} preprocessing; deterministic",
            "transform_variant": transform_variant,
            "training_transform_reference": (
                "Resize, RandomHorizontalFlip(p=0.5), RandomRotation(15), "
                "ToTensor, ImageNet Normalize"
            ),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "test_shuffle": False,
        },
        "recorded_baseline_training_configuration": BASELINE_TRAINING_CONFIG[model_key],
        "legacy_checkpoint_provenance_note": (
            "The checkpoint is a state_dict without embedded training metadata; "
            "the recorded notebook recipe is reference context, not verified provenance."
        ),
        "environment": environment_info(device),
        "evaluation_does_not_update_model_state": weights_before == weights_after,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_KEYS), required=True)
    parser.add_argument("--checkpoint", help="Override the configured checkpoint path")
    parser.add_argument("--dataset-dir", help="HAM10000 directory (or set MELORA_DATASET_DIR)")
    parser.add_argument("--manifest", default=str(SPLIT_MANIFEST_PATH))
    parser.add_argument("--output-dir", help="New output directory; it must not already exist")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--transform-variant",
        choices=("baseline", "color_jitter", "aspect_pad"),
        default="baseline",
        help="Use the matching preprocessing variant for finalized checkpoint evaluation",
    )
    args = parser.parse_args()
    run_dir = run_checkpoint_evaluation(
        model_key=args.model,
        checkpoint_path=args.checkpoint,
        dataset_dir=args.dataset_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=RANDOM_SEED,
        transform_variant=args.transform_variant,
    )
    print(f"Evaluation outputs: {run_dir}")


if __name__ == "__main__":
    main()

