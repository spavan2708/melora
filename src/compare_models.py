"""Evaluate all saved baseline checkpoints on the same fixed test loader."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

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
    RANDOM_SEED,
    SPLIT_MANIFEST_PATH,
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
from src.evaluate_checkpoint import (
    MODEL_KEYS,
    _state_dict_sha256,
    environment_info,
    load_checkpoint_model,
    resolve_device,
)


def compare_models(test_loader, device, class_names=None, project_root=None):
    """Compare the three baseline checkpoints using exactly one test loader."""
    del project_root  # Paths are centralized in src.config.
    class_names = class_names or CLASS_DISPLAY_NAMES
    results = {}
    for model_key, display_name in MODEL_KEYS.items():
        model, _ = load_checkpoint_model(model_key, device=device)
        before = _state_dict_sha256(model)
        result = evaluate_model(model, test_loader, device, class_names)
        after = _state_dict_sha256(model)
        if before != after:
            raise RuntimeError(f"Evaluation changed model state for {display_name}")
        result["_state_dict_sha256_before"] = before
        result["_state_dict_sha256_after"] = after
        results[display_name] = result

    comparison = pd.DataFrame(
        {
            name: {
                "Accuracy": result["accuracy"],
                "Balanced Accuracy": result["balanced_accuracy"],
                "Macro F1": result["macro_f1"],
                "Weighted F1": result["weighted_f1"],
                **{
                    f"{class_name} Precision": result["report"][class_name]["precision"]
                    for class_name in class_names
                },
                **{
                    f"{class_name} Recall": result["report"][class_name]["recall"]
                    for class_name in class_names
                },
                **{
                    f"{class_name} F1": result["report"][class_name]["f1-score"]
                    for class_name in class_names
                },
            }
            for name, result in results.items()
        }
    ).T
    return comparison, results


def run_comparison(
    dataset_dir=None,
    manifest_path=SPLIT_MANIFEST_PATH,
    output_dir=None,
    device_name="auto",
    batch_size=32,
    num_workers=0,
    seed=RANDOM_SEED,
    transform_variant="baseline",
):
    set_reproducibility(seed)
    device = resolve_device(device_name)
    metadata = load_metadata(dataset_dir)
    splits = create_splits(metadata, seed=seed)
    class_weights = class_weights_from_training_data(splits["train"])
    metadata_path = resolve_dataset_dir(dataset_dir) / METADATA_FILENAME
    manifest = ensure_split_manifest(splits, metadata_path, manifest_path, seed)
    datasets = build_datasets(splits, transform_variant=transform_variant)
    loaders = build_dataloaders(
        datasets, batch_size=batch_size, num_workers=num_workers, seed=seed
    )
    comparison, results = compare_models(
        loaders["test"], device, CLASS_DISPLAY_NAMES
    )

    root = Path(output_dir) if output_dir else EVALUATIONS_DIR / (
        f"model_comparison_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    root.mkdir(parents=True, exist_ok=False)
    comparison.to_csv(root / "comparison.csv")

    detailed = {}
    for model_key, name in MODEL_KEYS.items():
        result = results[name]
        checkpoint_path = CHECKPOINT_PATHS[name]
        model_dir = root / model_key
        model_dir.mkdir()
        per_class = {
            class_name: {
                "precision": float(result["report"][class_name]["precision"]),
                "recall": float(result["report"][class_name]["recall"]),
                "f1": float(result["report"][class_name]["f1-score"]),
                "support": int(result["report"][class_name]["support"]),
            }
            for class_name in CLASS_DISPLAY_NAMES
        }
        detailed[name] = {
            "accuracy": float(result["accuracy"]),
            "balanced_accuracy": float(result["balanced_accuracy"]),
            "macro_f1": float(result["macro_f1"]),
            "weighted_f1": float(result["weighted_f1"]),
            "per_class": per_class,
        }
        pd.DataFrame(
            result["confusion_matrix"],
            index=CLASS_DISPLAY_NAMES,
            columns=CLASS_DISPLAY_NAMES,
        ).rename_axis("true_label").to_csv(model_dir / "confusion_matrix.csv")

        test_frame = splits["test"].reset_index(drop=True)
        pred = result["predictions"]
        true = result["labels"]
        probs = result["probabilities"]
        predictions = pd.DataFrame(
            {
                "image_id": test_frame["image_id"].astype(str),
                "lesion_id": test_frame["lesion_id"].astype(str),
                "true_index": true,
                "true_code": [CLASS_CODES[int(i)] for i in true],
                "true_class": [CLASS_NAMES[CLASS_CODES[int(i)]] for i in true],
                "predicted_index": pred,
                "predicted_code": [CLASS_CODES[int(i)] for i in pred],
                "predicted_class": [CLASS_NAMES[CLASS_CODES[int(i)]] for i in pred],
            }
        )
        for index, code in enumerate(CLASS_CODES):
            predictions[f"score_{code}"] = probs[:, index]
        predictions.to_csv(model_dir / "predictions.csv", index=False)

        metadata_record = {
            "model_key": model_key,
            "model_name": name,
            "checkpoint_filename": checkpoint_path.name,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "evaluated_state_dict_sha256_before": result["_state_dict_sha256_before"],
            "evaluated_state_dict_sha256_after": result["_state_dict_sha256_after"],
            "split_manifest_sha256": sha256_file(manifest),
            "split_method": "sequential GroupShuffleSplit by lesion_id, random_state=42 twice",
            "configuration": {
                "seed": seed,
                "class_codes_in_index_order": list(CLASS_CODES),
                "image_size": list(IMAGE_SIZE),
                "normalization_mean": list(IMAGENET_MEAN),
                "normalization_std": list(IMAGENET_STD),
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
            "class_weights_computed_from_training_split_only": class_weights,
            "legacy_checkpoint_provenance_note": (
                "The checkpoint is a state_dict without embedded training metadata; "
                "the recorded notebook recipe is reference context, not verified provenance."
            ),
            "environment": environment_info(device),
        }
        (model_dir / "run_metadata.json").write_text(
            json.dumps(metadata_record, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    (root / "metrics.json").write_text(
        json.dumps(detailed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return root, comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="Apply the same deterministic preprocessing variant to all test images",
    )
    args = parser.parse_args()
    output, comparison = run_comparison(
        dataset_dir=args.dataset_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=RANDOM_SEED,
        transform_variant=args.transform_variant,
    )
    print(comparison[["Accuracy", "Balanced Accuracy", "Macro F1", "Weighted F1"]])
    print(f"Comparison outputs: {output}")


if __name__ == "__main__":
    main()
