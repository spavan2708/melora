"""Run the approved Phase 2 E0-E4 screening sequentially on train/validation."""

from __future__ import annotations

import argparse
import json
import logging
import math
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from src.config import (
    CHECKPOINT_PATHS,
    ASPECT_PAD_FILL_RGB,
    CLASS_CODES,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    COLOR_JITTER_BRIGHTNESS,
    COLOR_JITTER_CONTRAST,
    COLOR_JITTER_HUE,
    COLOR_JITTER_SATURATION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    FOCAL_GAMMA,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    MINORITY_MAJOR_F1_DROP,
    MINORITY_MAJOR_RECALL_DROP,
    MINORITY_MONITOR_CODES,
    RANDOM_SEED,
    RESNET_FC_LEARNING_RATE,
    RESNET_LAYER4_LEARNING_RATE,
    SCREENING_EPOCHS,
    SPLIT_MANIFEST_PATH,
    TRAIN_HORIZONTAL_FLIP_PROBABILITY,
    TRAIN_ROTATION_DEGREES,
    WEIGHT_DECAY,
    PROJECT_ROOT,
    select_device,
)
from src.data import (
    HAM10000Dataset,
    build_class_balanced_sampler,
    build_dataloaders,
    build_transform,
    class_weights_from_training_data,
    build_power_weighted_sampler,
    create_splits,
    ensure_split_manifest,
    load_metadata,
    resolve_dataset_dir,
    set_reproducibility,
    sha256_file,
)
from src.evaluate_checkpoint import _state_dict_sha256, environment_info, load_checkpoint_model


SCREENING_EXPERIMENTS = (
    {
        "id": "E0_baseline",
        "title": "Weighted cross entropy with existing augmentation",
        "variable": "control",
        "transform": "baseline",
        "loss": "weighted_cross_entropy",
        "sampler": "shuffle",
    },
    {
        "id": "E1_balanced_sampler",
        "title": "Unweighted cross entropy with inverse-frequency sampling",
        "variable": "imbalance_strategy",
        "transform": "baseline",
        "loss": "cross_entropy",
        "sampler": "class_balanced_replacement",
    },
    {
        "id": "E2_focal_loss",
        "title": "Alpha-balanced focal loss without class sampler",
        "variable": "imbalance_loss",
        "transform": "baseline",
        "loss": "alpha_focal",
        "sampler": "shuffle",
    },
    {
        "id": "E3_mild_color_jitter",
        "title": "Weighted cross entropy with mild color jitter",
        "variable": "training_augmentation",
        "transform": "color_jitter",
        "loss": "weighted_cross_entropy",
        "sampler": "shuffle",
    },
    {
        "id": "E4_aspect_pad",
        "title": "Weighted cross entropy with aspect-preserving resize and pad",
        "variable": "preprocessing",
        "transform": "aspect_pad",
        "loss": "weighted_cross_entropy",
        "sampler": "shuffle",
    },
)


def _json_write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _make_logger(log_path: Path, logger_name: str) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def _loss_for(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_name: str,
    class_weight_tensor: torch.Tensor,
) -> torch.Tensor:
    if loss_name == "weighted_cross_entropy":
        return F.cross_entropy(logits, labels, weight=class_weight_tensor)
    if loss_name == "cross_entropy":
        return F.cross_entropy(logits, labels)
    if loss_name == "alpha_focal":
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        alpha = class_weight_tensor[labels]
        per_item = -alpha * (1.0 - pt).pow(FOCAL_GAMMA) * log_pt
        # Match CrossEntropyLoss(weight=..., reduction="mean") normalization.
        return per_item.sum() / alpha.sum().clamp_min(torch.finfo(alpha.dtype).eps)
    raise ValueError(f"Unknown loss: {loss_name}")


def _set_finetune_scope(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def _set_batchnorm_running_stats_frozen(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def _epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_name: str,
    class_weight_tensor: torch.Tensor,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    training = optimizer is not None
    if training:
        model.train()
        _set_batchnorm_running_stats_frozen(model)
    else:
        model.eval()

    losses: list[float] = []
    predictions: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = _loss_for(logits, labels, loss_name, class_weight_tensor)
            if training:
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach().item()) * len(labels))
            predictions.append(logits.detach().argmax(dim=1).cpu().numpy())
            labels_all.append(labels.detach().cpu().numpy())

    y_true = np.concatenate(labels_all)
    y_pred = np.concatenate(predictions)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_CODES))),
        target_names=CLASS_DISPLAY_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "loss": float(sum(losses) / len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=list(range(len(CLASS_CODES))),
                     average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(CLASS_CODES)))
        ).astype(int).tolist(),
        "macro_precision": float(
            report["macro avg"]["precision"]
        ),
        "macro_recall": float(
            report["macro avg"]["recall"]
        ),
        "weighted_f1": float(
            report["weighted avg"]["f1-score"]
        ),
        "per_class": {
            code: {
                "precision": float(report[CLASS_NAMES[code]]["precision"]),
                "recall": float(report[CLASS_NAMES[code]]["recall"]),
                "f1": float(report[CLASS_NAMES[code]]["f1-score"]),
                "support": int(report[CLASS_NAMES[code]]["support"]),
            }
            for code in CLASS_CODES
        },
        "support": int(len(y_true)),
    }


def _flatten_epoch(record: dict) -> dict:
    row = {key: value for key, value in record.items() if key not in {"train", "validation"}}
    for split_name in ("train", "validation"):
        metrics = record[split_name]
        for metric in (
            "loss", "accuracy", "balanced_accuracy", "macro_precision",
            "macro_recall", "macro_f1", "weighted_f1",
        ):
            row[f"{split_name}_{metric}"] = metrics[metric]
        for code, per_class in metrics["per_class"].items():
            for metric in ("precision", "recall", "f1", "support"):
                row[f"{split_name}_{code}_{metric}"] = per_class[metric]
    return row


def _regression_flags(candidate: dict, baseline: dict) -> list[dict]:
    flags = []
    for code in MINORITY_MONITOR_CODES:
        base = baseline["per_class"][code]
        current = candidate["per_class"][code]
        recall_drop = base["recall"] - current["recall"]
        f1_drop = base["f1"] - current["f1"]
        lost_true_positives = round(recall_drop * base["support"])
        if lost_true_positives >= 1:
            flags.append({
                "class_code": code,
                "metric": "recall",
                "baseline": base["recall"],
                "candidate": current["recall"],
                "drop_percentage_points": recall_drop * 100,
                "lost_validation_true_positives": lost_true_positives,
                "major": recall_drop >= MINORITY_MAJOR_RECALL_DROP,
            })
        if f1_drop >= MINORITY_MAJOR_F1_DROP:
            flags.append({
                "class_code": code,
                "metric": "f1",
                "baseline": base["f1"],
                "candidate": current["f1"],
                "drop_percentage_points": f1_drop * 100,
                "major": True,
            })
    return flags


def _save_history(experiment_dir: Path, history: list[dict]) -> None:
    _json_write(experiment_dir / "history.json", history)
    rows = [_flatten_epoch(row) for row in history]
    pd.DataFrame(rows).to_csv(experiment_dir / "history.csv", index=False)


def _experiment_config(spec: dict, seed: int, class_weights: dict, sampler_spec: dict) -> dict:
    return {
        "experiment_id": spec["id"],
        "title": spec["title"],
        "designated_variable": spec["variable"],
        "model": "torchvision ResNet50",
        "initial_checkpoint": str(CHECKPOINT_PATHS["Pretrained ResNet50"]),
        "initial_checkpoint_sha256": sha256_file(CHECKPOINT_PATHS["Pretrained ResNet50"]),
        "initial_state_dict_sha256": None,
        "class_codes_in_index_order": list(CLASS_CODES),
        "seed": seed,
        "split_manifest": str(SPLIT_MANIFEST_PATH),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST_PATH),
        "epochs": SCREENING_EPOCHS,
        "batch_size": DEFAULT_BATCH_SIZE,
        "num_workers": DEFAULT_NUM_WORKERS,
        "optimizer": "Adam",
        "weight_decay": WEIGHT_DECAY,
        "learning_rates": {
            "layer4": RESNET_LAYER4_LEARNING_RATE,
            "fc": RESNET_FC_LEARNING_RATE,
        },
        "trainable_scope": ["layer4", "fc"],
        "batchnorm_running_statistics": "frozen; BN affine parameters remain trainable in layer4",
        "scheduler": None,
        "class_weights_computed_from_training_split_only": class_weights,
        "loss": spec["loss"],
        "focal_gamma": FOCAL_GAMMA if spec["loss"] == "alpha_focal" else None,
        "focal_alpha": class_weights if spec["loss"] == "alpha_focal" else None,
        "sampler": sampler_spec,
        "transform_variant": spec["transform"],
        "baseline_transform": {
            "resize": "direct Resize((224, 224))",
            "horizontal_flip_probability": TRAIN_HORIZONTAL_FLIP_PROBABILITY,
            "rotation_degrees": TRAIN_ROTATION_DEGREES,
            "normalization_mean": list(IMAGENET_MEAN),
            "normalization_std": list(IMAGENET_STD),
        },
        "color_jitter": (
            {
                "brightness": COLOR_JITTER_BRIGHTNESS,
                "contrast": COLOR_JITTER_CONTRAST,
                "saturation": COLOR_JITTER_SATURATION,
                "hue": COLOR_JITTER_HUE,
                "training_only": True,
            }
            if spec["transform"] == "color_jitter"
            else None
        ),
        "aspect_preserving_padding": (
            {
                "strategy": "scale longest edge to 224; center-pad to 224x224",
                "rgb_fill": list(ASPECT_PAD_FILL_RGB),
                "normalized_fill_approximately": [0.0, 0.0, 0.0],
                "rotation_fill_uses_same_rgb_value": True,
                "applied_to": ["training", "validation"],
                "if_selected_for_final_use": ["training", "validation", "testing", "inference"],
            }
            if spec["transform"] == "aspect_pad"
            else None
        ),
        "selection": {
            "primary": "validation macro F1",
            "tie_breaker": "validation balanced accuracy",
            "test_split_used": False,
        },
        "training_metric_note": (
            "Metrics are accumulated over optimizer batches. E1 metrics reflect "
            "the sampled-with-replacement training stream."
        ),
    }


def run_one_experiment(
    spec: dict,
    output_dir: Path,
    splits: dict[str, pd.DataFrame],
    class_weights: dict[str, float],
    seed: int,
    device: torch.device,
    initial_checkpoint_sha256: str,
    expected_initial_state_sha256: str,
    baseline_validation: dict | None,
) -> tuple[dict, dict]:
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = _make_logger(output_dir / "training.log", spec["id"])
    start_time = datetime.now(timezone.utc).isoformat()
    if spec["sampler"] == "class_balanced_replacement":
        sampler_spec = {
            "type": "WeightedRandomSampler",
            "per_image_weight": "1 / training class count",
            "num_samples": len(splits["train"]),
            "replacement": True,
            "criterion_is_unweighted": True,
        }
    elif spec["sampler"] == "power_weighted_replacement":
        class_counts = splits["train"]["dx"].value_counts().to_dict()
        masses = {
            code: float(class_counts[code]) ** (1.0 - float(spec["sampler_exponent"]))
            for code in CLASS_CODES
        }
        mass_total = sum(masses.values())
        sampler_spec = {
            "type": "WeightedRandomSampler",
            "class_count_power": float(spec["sampler_exponent"]),
            "per_image_weight": "training class count ** (-class_count_power)",
            "num_samples": len(splits["train"]),
            "replacement": True,
            "criterion_is_unweighted": spec["loss"] == "cross_entropy",
            "expected_draw_probability_by_class": {
                code: masses[code] / mass_total for code in CLASS_CODES
            },
            "expected_draw_count_by_class": {
                code: len(splits["train"]) * masses[code] / mass_total
                for code in CLASS_CODES
            },
        }
    else:
        sampler_spec = {"type": "RandomSampler", "shuffle": True}
    config = _experiment_config(spec, seed, class_weights, sampler_spec)
    config["initial_state_dict_sha256"] = expected_initial_state_sha256
    _json_write(output_dir / "config.json", config)
    metadata = {
        "schema_version": 1,
        "experiment_id": spec["id"],
        "title": spec["title"],
        "status": "running",
        "started_utc": start_time,
        "device": str(device),
        "environment": environment_info(device),
        "initial_checkpoint_path": str(CHECKPOINT_PATHS["Pretrained ResNet50"]),
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "initial_state_dict_sha256": expected_initial_state_sha256,
        "split_manifest_path": str(SPLIT_MANIFEST_PATH),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST_PATH),
        "test_split_used": False,
    }
    _json_write(output_dir / "metadata.json", metadata)

    try:
        if sha256_file(CHECKPOINT_PATHS["Pretrained ResNet50"]) != initial_checkpoint_sha256:
            raise RuntimeError("Common initial checkpoint changed during the screen")

        set_reproducibility(seed)
        model, checkpoint_path = load_checkpoint_model(
            "resnet50", device=device
        )
        initial_state_hash = _state_dict_sha256(model)
        if initial_state_hash != expected_initial_state_sha256:
            raise RuntimeError(
                "Loaded initial model state differs from the preflight state hash"
            )
        config["initial_state_dict_sha256"] = initial_state_hash
        _json_write(output_dir / "config.json", config)
        _set_finetune_scope(model)

        train_dataset = HAM10000Dataset(
            splits["train"],
            build_transform(training=True, variant=spec["transform"]),
        )
        val_dataset = HAM10000Dataset(
            splits["validation"],
            build_transform(training=False, variant=spec["transform"]),
        )
        if spec["sampler"] == "class_balanced_replacement":
            sampler = build_class_balanced_sampler(splits["train"], seed=seed)
        elif spec["sampler"] == "power_weighted_replacement":
            sampler = build_power_weighted_sampler(
                splits["train"], class_count_power=spec["sampler_exponent"], seed=seed
            )
        else:
            sampler = None
        loaders = build_dataloaders(
            {"train": train_dataset, "validation": val_dataset},
            batch_size=DEFAULT_BATCH_SIZE,
            num_workers=DEFAULT_NUM_WORKERS,
            seed=seed,
            train_sampler=sampler,
        )

        weight_tensor = torch.tensor(
            [class_weights[code] for code in CLASS_CODES],
            dtype=torch.float32,
            device=device,
        )
        optimizer = torch.optim.Adam(
            [
                {"params": model.layer4.parameters(), "lr": RESNET_LAYER4_LEARNING_RATE},
                {"params": model.fc.parameters(), "lr": RESNET_FC_LEARNING_RATE},
            ],
            weight_decay=WEIGHT_DECAY,
        )

        metadata["initial_checkpoint_path"] = str(checkpoint_path)
        metadata["initial_state_dict_sha256"] = initial_state_hash
        _json_write(output_dir / "metadata.json", metadata)
        logger.info("Starting %s on %s", spec["id"], device)
        logger.info("Initial state hash: %s", initial_state_hash)

        history = []
        best_checkpoint_key = (-math.inf, -math.inf)
        best_validation = None
        best_epoch = None
        for epoch_index in range(SCREENING_EPOCHS):
            train_metrics = _epoch(
                model,
                loaders["train"],
                device,
                spec["loss"],
                weight_tensor,
                optimizer=optimizer,
            )
            validation_metrics = _epoch(
                model,
                loaders["validation"],
                device,
                spec["loss"],
                weight_tensor,
            )
            record = {
                "epoch": epoch_index + 1,
                "train": train_metrics,
                "validation": validation_metrics,
                "learning_rates": {
                    "layer4": optimizer.param_groups[0]["lr"],
                    "fc": optimizer.param_groups[1]["lr"],
                },
            }
            history.append(record)
            _save_history(output_dir, history)

            candidate_key = (
                validation_metrics["macro_f1"],
                validation_metrics["balanced_accuracy"],
            )
            if candidate_key > best_checkpoint_key:
                best_checkpoint_key = candidate_key
                best_validation = validation_metrics
                best_epoch = epoch_index + 1
                torch.save(
                    model.state_dict(),
                    output_dir / "best_checkpoint.pth",
                )

            logger.info(
                "epoch %d/%d train loss=%.5f acc=%.4f bal_acc=%.4f macro_f1=%.4f | "
                "val loss=%.5f acc=%.4f bal_acc=%.4f macro_f1=%.4f",
                epoch_index + 1,
                SCREENING_EPOCHS,
                train_metrics["loss"],
                train_metrics["accuracy"],
                train_metrics["balanced_accuracy"],
                train_metrics["macro_f1"],
                validation_metrics["loss"],
                validation_metrics["accuracy"],
                validation_metrics["balanced_accuracy"],
                validation_metrics["macro_f1"],
            )

        regression_flags = (
            _regression_flags(best_validation, baseline_validation)
            if baseline_validation is not None
            else []
        )
        _json_write(
            output_dir / "regression_flags.json",
            {
                "reference_experiment": "E0_baseline",
                "flags": regression_flags,
                "interpretation": (
                    "Screening warnings only, not statistical significance. "
                    "A recall flag means at least one fewer validation true positive."
                ),
            },
        )
        metadata.update(
            {
                "status": "completed",
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "best_epoch": best_epoch,
                "best_validation_metrics": best_validation,
                "minority_regression_flags": regression_flags,
            }
        )
        _json_write(output_dir / "metadata.json", metadata)
        logger.info("Completed %s; best epoch %s", spec["id"], best_epoch)
        return metadata, best_validation
    except Exception as exc:
        failure = {
            "experiment_id": spec["id"],
            "failed_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        _json_write(output_dir / "failure.json", failure)
        try:
            metadata.update(
                {
                    "status": "failed",
                    "failed_utc": failure["failed_utc"],
                    "failure_file": str(output_dir / "failure.json"),
                }
            )
            _json_write(output_dir / "metadata.json", metadata)
        except Exception:
            pass
        logger.exception("Experiment %s failed; logs retained in %s", spec["id"], output_dir)
        raise
    finally:
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def _write_screen_summary(root: Path, summary: list[dict]) -> None:
    _json_write(root / "screen_summary.json", summary)
    if summary:
        pd.DataFrame(
            [
                {
                    "experiment_id": item["experiment_id"],
                    "status": item["status"],
                    "best_epoch": item.get("best_epoch"),
                    "validation_macro_f1": item.get("validation_macro_f1"),
                    "validation_balanced_accuracy": item.get("validation_balanced_accuracy"),
                    "validation_melanoma_recall": item.get("validation_melanoma_recall"),
                    "validation_akiec_recall": item.get("validation_akiec_recall"),
                    "validation_df_recall": item.get("validation_df_recall"),
                    "regression_flags": json.dumps(item.get("minority_regression_flags", [])),
                }
                for item in summary
            ]
        ).to_csv(root / "screen_summary.csv", index=False)


def run_screen(
    dataset_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    device_name: str = "auto",
    seed: int = RANDOM_SEED,
        experiment_ids: tuple[str, ...] | list[str] | None = None,
        experiment_specs: tuple[dict, ...] | list[dict] | None = None,
) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(output_root) if output_root else PROJECT_ROOT / "models" / "experiments" / f"phase2_screen_{timestamp}"
    root.mkdir(parents=True, exist_ok=False)
    if experiment_specs is not None and experiment_ids is not None:
        raise ValueError("Pass either experiment_specs or experiment_ids, not both")
    selected_experiments = SCREENING_EXPERIMENTS
    if experiment_specs is not None:
        selected_experiments = tuple(experiment_specs)
        required = {"id", "title", "variable", "transform", "loss", "sampler"}
        for item in selected_experiments:
            if required.difference(item):
                raise ValueError(f"Custom experiment is missing keys: {sorted(required.difference(item))}")
        if not selected_experiments:
            raise ValueError("At least one custom experiment is required")
        if len({item["id"] for item in selected_experiments}) != len(selected_experiments):
            raise ValueError("Experiment IDs must not be repeated")
    elif experiment_ids is not None:
        requested = tuple(experiment_ids)
        by_id = {item["id"]: item for item in SCREENING_EXPERIMENTS}
        unknown = sorted(set(requested) - set(by_id))
        if unknown:
            raise ValueError(f"Unknown experiment IDs: {unknown}")
        selected_experiments = tuple(by_id[item] for item in requested)
        if not selected_experiments or selected_experiments[0]["id"] != "E0_baseline":
            raise ValueError("Selected experiment sequence must begin with E0_baseline")
        if len({item["id"] for item in selected_experiments}) != len(selected_experiments):
            raise ValueError("Experiment IDs must not be repeated")
    logger = _make_logger(root / "screen.log", "phase2_screen")
    screen_metadata = {
        "status": "preparing",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "requested_device": device_name,
        "seed": seed,
        "experiments_in_order": [item["id"] for item in selected_experiments],
        "test_split_used": False,
    }
    _json_write(root / "screen_metadata.json", screen_metadata)
    summary = []

    try:
        device = select_device(device_name)
        screen_metadata["device"] = str(device)
        set_reproducibility(seed)
        dataset_root = resolve_dataset_dir(dataset_dir)
        metadata_frame = load_metadata(dataset_root)
        splits = create_splits(metadata_frame)
        manifest_path = ensure_split_manifest(
            splits,
            dataset_root / "HAM10000_metadata.csv",
            SPLIT_MANIFEST_PATH,
        )
        manifest_hash = sha256_file(manifest_path)
        class_weights = class_weights_from_training_data(splits["train"])
        checkpoint_path = CHECKPOINT_PATHS["Pretrained ResNet50"]
        checkpoint_hash = sha256_file(checkpoint_path)

        # Preflight the common initialization and verify it is a trained
        # seven-class ResNet50 head before any experiment starts.
        model, _ = load_checkpoint_model("resnet50", device=torch.device("cpu"))
        initial_state_hash = _state_dict_sha256(model)
        if model.fc.out_features != len(CLASS_CODES):
            raise ValueError("Common initialization does not have seven class outputs")
        if not torch.isfinite(model.fc.weight).all() or not torch.isfinite(model.fc.bias).all():
            raise ValueError("Common checkpoint classifier head contains non-finite values")
        del model

        screen_metadata.update(
            {
                "status": "running",
                "dataset_root": str(dataset_root),
                "split_manifest_path": str(manifest_path),
                "split_manifest_sha256": manifest_hash,
                "split_sizes": {name: len(splits[name]) for name in ("train", "validation", "test")},
                "initial_checkpoint_path": str(checkpoint_path),
                "initial_checkpoint_sha256": checkpoint_hash,
                "initial_state_dict_sha256": initial_state_hash,
                "environment": environment_info(device),
                "test_split_used": False,
            }
        )
        _json_write(root / "screen_metadata.json", screen_metadata)
        logger.info("Screening on %s; common checkpoint %s", device, checkpoint_path)
        logger.info("Initial checkpoint SHA256: %s", checkpoint_hash)
        logger.info("Split manifest SHA256: %s", manifest_hash)

        baseline_validation = None
        for spec in selected_experiments:
            experiment_dir = root / spec["id"]
            logger.info("Starting next experiment sequentially: %s", spec["id"])
            result_metadata, best_metrics = run_one_experiment(
                spec=spec,
                output_dir=experiment_dir,
                splits=splits,
                class_weights=class_weights,
                seed=seed,
                device=device,
                initial_checkpoint_sha256=checkpoint_hash,
                expected_initial_state_sha256=initial_state_hash,
                baseline_validation=baseline_validation,
            )
            if spec["id"] == "E0_baseline":
                baseline_validation = best_metrics
                _json_write(root / "E0_baseline_validation_reference.json", baseline_validation)
            summary_item = {
                "experiment_id": spec["id"],
                "title": spec["title"],
                "status": "completed",
                "output_dir": str(experiment_dir),
                "best_epoch": result_metadata["best_epoch"],
                "validation_macro_f1": best_metrics["macro_f1"],
                "validation_balanced_accuracy": best_metrics["balanced_accuracy"],
                "validation_melanoma_recall": best_metrics["per_class"]["mel"]["recall"],
                "validation_akiec_recall": best_metrics["per_class"]["akiec"]["recall"],
                "validation_df_recall": best_metrics["per_class"]["df"]["recall"],
                "minority_regression_flags": result_metadata.get("minority_regression_flags", []),
            }
            summary.append(summary_item)
            _write_screen_summary(root, summary)

        screen_metadata.update(
            {
                "status": "completed",
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "completed_experiments": [item["experiment_id"] for item in summary],
            }
        )
        _json_write(root / "screen_metadata.json", screen_metadata)
        logger.info(
        "All selected experiments completed sequentially: %s", root
        )
        return root
    except Exception as exc:
        failure = {
            "failed_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "completed_experiments": [item["experiment_id"] for item in summary],
        }
        _json_write(root / "screen_failure.json", failure)
        screen_metadata.update(
            {
                "status": "failed",
                "failed_utc": failure["failed_utc"],
                "failure_file": str(root / "screen_failure.json"),
                "completed_experiments": failure["completed_experiments"],
            }
        )
        _json_write(root / "screen_metadata.json", screen_metadata)
        logger.exception("Screening failed; completed outputs and logs preserved in %s", root)
        raise
    finally:
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", help="HAM10000 root (or MELORA_DATASET_DIR)")
    parser.add_argument("--output-root", help="New root directory; must not already exist")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[item["id"] for item in SCREENING_EXPERIMENTS],
        help="Optional ordered subset; when provided, it must start with E0_baseline.",
    )
    args = parser.parse_args()
    output = run_screen(
        dataset_dir=args.dataset_dir,
        output_root=args.output_root,
        device_name=args.device,
        seed=args.seed,
        experiment_ids=args.experiments,
    )
    print(f"Sequential experiment outputs: {output}")


if __name__ == "__main__":
    main()

