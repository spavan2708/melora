"""Run the approved E0/E1/E3 random-seed repeatability study."""

from __future__ import annotations

import argparse
import json
import statistics
import traceback
from datetime import datetime, timezone
from pathlib import Path

from src.config import (
    CHECKPOINT_PATHS,
    CLASS_CODES,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLIT_MANIFEST_PATH,
    select_device,
)
from src.data import (
    class_weights_from_training_data,
    create_splits,
    ensure_split_manifest,
    load_metadata,
    resolve_dataset_dir,
    sha256_file,
)
from src.evaluate_checkpoint import _state_dict_sha256, load_checkpoint_model
from src.train_experiment import (
    SCREENING_EXPERIMENTS,
    _experiment_config,
    _json_write,
    run_screen,
)

EXPERIMENT_IDS = ("E0_baseline", "E1_balanced_sampler", "E3_mild_color_jitter")
SEEDS = (21, 42, 84)
SEED42_ROOT = PROJECT_ROOT / "models/experiments/phase2_screen_20261205T115811Z"


def _sampler_spec(spec: dict, train_size: int) -> dict:
    if spec["sampler"] == "class_balanced_replacement":
        return {
            "type": "WeightedRandomSampler",
            "per_image_weight": "1 / training class count",
            "num_samples": train_size,
            "replacement": True,
            "criterion_is_unweighted": True,
        }
    return {"type": "RandomSampler", "shuffle": True}


def _seed42_references(dataset_dir: str | Path | None) -> dict:
    dataset_root = resolve_dataset_dir(dataset_dir)
    metadata_frame = load_metadata(dataset_root)
    splits = create_splits(metadata_frame)
    manifest_path = ensure_split_manifest(
        splits,
        dataset_root / "HAM10000_metadata.csv",
        SPLIT_MANIFEST_PATH,
    )
    class_weights = class_weights_from_training_data(splits["train"])
    checkpoint_hash = sha256_file(CHECKPOINT_PATHS["Pretrained ResNet50"])
    model, _ = load_checkpoint_model("resnet50", device=select_device("cpu"))
    initial_state_hash = _state_dict_sha256(model)
    del model
    split_hash = sha256_file(manifest_path)

    references = {}
    for experiment_id in EXPERIMENT_IDS:
        spec = next(item for item in SCREENING_EXPERIMENTS if item["id"] == experiment_id)
        directory = SEED42_ROOT / experiment_id
        config_path = directory / "config.json"
        metadata_path = directory / "metadata.json"
        history_path = directory / "history.json"
        checkpoint_path = directory / "best_checkpoint.pth"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        expected_config = _experiment_config(
            spec,
            RANDOM_SEED,
            class_weights,
            _sampler_spec(spec, len(splits["train"])),
        )
        expected_config["initial_state_dict_sha256"] = initial_state_hash
        if config != expected_config:
            raise ValueError(f"Seed 42 {experiment_id} config does not match this run")
        if metadata.get("status") != "completed" or metadata.get("test_split_used") is not False:
            raise ValueError(f"Seed 42 {experiment_id} is incomplete or accessed test data")
        if metadata.get("initial_checkpoint_sha256") != checkpoint_hash:
            raise ValueError(f"Seed 42 {experiment_id} initial checkpoint hash differs")
        if metadata.get("initial_state_dict_sha256") != initial_state_hash:
            raise ValueError(f"Seed 42 {experiment_id} initial state hash differs")
        if metadata.get("split_manifest_sha256") != split_hash:
            raise ValueError(f"Seed 42 {experiment_id} split manifest hash differs")
        if len(history) != config["epochs"] or not checkpoint_path.is_file():
            raise ValueError(f"Seed 42 {experiment_id} history/checkpoint is incomplete")
        references[experiment_id] = {
            "seed": RANDOM_SEED,
            "experiment_id": experiment_id,
            "reused": True,
            "output_dir": str(directory),
            "config_sha256": sha256_file(config_path),
            "initial_checkpoint_sha256": checkpoint_hash,
            "initial_state_dict_sha256": initial_state_hash,
            "split_manifest_sha256": split_hash,
            "best_checkpoint_sha256": sha256_file(checkpoint_path),
            "metadata": metadata,
            "history": history,
        }
    return references


def _metric_summary(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "std_sample": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _collect_seed_result(seed: int, experiment_id: str, reference: dict) -> dict:
    if reference.get("reused"):
        metadata = reference["metadata"]
        history = reference["history"]
        output_dir = Path(reference["output_dir"])
    else:
        output_dir = Path(reference["output_dir"]) / experiment_id
        metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
        history = json.loads((output_dir / "history.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "completed" or metadata.get("test_split_used") is not False:
        raise ValueError(f"{seed}/{experiment_id} incomplete or used test split")
    best = metadata["best_validation_metrics"]
    class_metrics = {}
    for code in CLASS_CODES:
        values = best["per_class"][code]
        support = int(values["support"])
        tp = round(values["recall"] * support)
        class_metrics[code] = {
            **values,
            "true_positives": tp,
            "false_negatives": support - tp,
        }
    return {
        "seed": seed,
        "experiment_id": experiment_id,
        "reused_seed42": bool(reference.get("reused")),
        "output_dir": str(output_dir),
        "best_epoch": metadata["best_epoch"],
        "best_checkpoint_sha256": reference.get("best_checkpoint_sha256")
        or sha256_file(output_dir / "best_checkpoint.pth"),
        "metrics": {
            "accuracy": best["accuracy"],
            "balanced_accuracy": best["balanced_accuracy"],
            "macro_f1": best["macro_f1"],
            "per_class": class_metrics,
        },
        "per_epoch_losses": [
            {
                "epoch": record["epoch"],
                "train_loss": record["train"]["loss"],
                "validation_loss": record["validation"]["loss"],
                "train_accuracy": record["train"]["accuracy"],
                "validation_accuracy": record["validation"]["accuracy"],
                "train_balanced_accuracy": record["train"]["balanced_accuracy"],
                "validation_balanced_accuracy": record["validation"]["balanced_accuracy"],
                "train_macro_f1": record["train"]["macro_f1"],
                "validation_macro_f1": record["validation"]["macro_f1"],
            }
            for record in history
        ],
    }


def _build_report(results: dict[str, list[dict]]) -> dict:
    report: dict = {"experiments": {}}
    for experiment_id, seed_results in results.items():
        scalar_keys = ("accuracy", "balanced_accuracy", "macro_f1")
        aggregate = {
            key: _metric_summary([item["metrics"][key] for item in seed_results])
            for key in scalar_keys
        }
        per_class = {}
        for code in CLASS_CODES:
            per_class[code] = {
                metric: _metric_summary(
                    [item["metrics"]["per_class"][code][metric] for item in seed_results]
                )
                for metric in ("precision", "recall", "f1", "true_positives")
            }
            per_class[code]["support"] = seed_results[0]["metrics"]["per_class"][code]["support"]
        epoch_count = len(seed_results[0]["per_epoch_losses"])
        epoch_aggregate = []
        for epoch_idx in range(epoch_count):
            epoch_aggregate.append({
                "epoch": epoch_idx + 1,
                **{
                    metric: _metric_summary(
                        [item["per_epoch_losses"][epoch_idx][metric] for item in seed_results]
                    )
                    for metric in (
                        "train_loss", "validation_loss", "train_accuracy", "validation_accuracy",
                        "train_balanced_accuracy", "validation_balanced_accuracy",
                        "train_macro_f1", "validation_macro_f1",
                    )
                },
            })
        report["experiments"][experiment_id] = {
            "seeds": seed_results,
            "aggregate": aggregate,
            "per_class": per_class,
            "per_epoch_mean_and_std": epoch_aggregate,
            "seed_sensitivity": {
                metric: {
                    "range": aggregate[metric]["max"] - aggregate[metric]["min"],
                    "std_sample": aggregate[metric]["std_sample"],
                }
                for metric in scalar_keys
            },
        }

    by_seed = {seed: {item["experiment_id"]: item for items in results.values() for item in items if item["seed"] == seed} for seed in SEEDS}
    contrasts = {}
    for candidate_id, codes in (("E1_balanced_sampler", ("df",)), ("E3_mild_color_jitter", ("akiec", "mel"))):
        comparisons = {}
        for code in codes:
            comparisons[code] = []
            for seed in SEEDS:
                candidate = by_seed[seed][candidate_id]["metrics"]["per_class"][code]
                baseline = by_seed[seed]["E0_baseline"]["metrics"]["per_class"][code]
                comparisons[code].append({
                    "seed": seed,
                    "baseline_recall": baseline["recall"],
                    "candidate_recall": candidate["recall"],
                    "recall_difference": candidate["recall"] - baseline["recall"],
                    "baseline_true_positives": baseline["true_positives"],
                    "candidate_true_positives": candidate["true_positives"],
                    "support": candidate["support"],
                })
        contrasts[candidate_id] = comparisons
    report["paired_minority_recall_comparisons"] = contrasts
    report["interpretation_note"] = (
        "Three-seed descriptive comparison only; mean and sample standard deviation do not "
        "establish statistical significance. All metrics are validation-only."
    )
    return report


def _write_markdown_report(path: Path, report: dict) -> None:
    lines = [
        "# Phase 2 seed repeatability report",
        "",
        "Validation-only results. No test metrics were accessed. Three seeds are descriptive and do not establish statistical significance.",
        "",
        "## Aggregate metrics (mean ± sample SD)",
        "",
        "| Experiment | Accuracy | Balanced accuracy | Macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for experiment_id, item in report["experiments"].items():
        a = item["aggregate"]
        lines.append(
            f"| {experiment_id} | {a['accuracy']['mean']:.4f} ± {a['accuracy']['std_sample']:.4f} "
            f"| {a['balanced_accuracy']['mean']:.4f} ± {a['balanced_accuracy']['std_sample']:.4f} "
            f"| {a['macro_f1']['mean']:.4f} ± {a['macro_f1']['std_sample']:.4f} |"
        )
    lines += ["", "## Per-seed class precision / recall / F1 and true positives", ""]
    for experiment_id, item in report["experiments"].items():
        lines += [f"### {experiment_id}", "", "| Seed | Class | Precision | Recall | F1 | True positives / support |", "|---:|---|---:|---:|---:|---:|"]
        for seed_item in item["seeds"]:
            for code in CLASS_CODES:
                values = seed_item["metrics"]["per_class"][code]
                lines.append(
                    f"| {seed_item['seed']} | {code} | {values['precision']:.4f} | "
                    f"{values['recall']:.4f} | {values['f1']:.4f} | "
                    f"{values['true_positives']} / {values['support']} |"
                )
        lines.append("")
    lines += ["## Paired minority-class recall comparisons", ""]
    for experiment_id, classes in report["paired_minority_recall_comparisons"].items():
        lines += [f"### {experiment_id} vs E0", "", "| Class | Seed | E0 recall (TP) | Candidate recall (TP) | Difference |", "|---|---:|---:|---:|---:|"]
        for code, comparisons in classes.items():
            for row in comparisons:
                lines.append(
                    f"| {code} | {row['seed']} | {row['baseline_recall']:.4f} "
                    f"({row['baseline_true_positives']}/{row['support']}) | "
                    f"{row['candidate_recall']:.4f} ({row['candidate_true_positives']}/{row['support']}) | "
                    f"{row['recall_difference']:+.4f} |"
                )
        lines.append("")
    lines += ["## Per-epoch metrics", "", "Per-seed training and validation losses, accuracy, balanced accuracy, and macro F1 are in `seed_repeat_report.json` and each run's `history.csv` / `history.json`.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_repeats(
    dataset_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    device_name: str = "mps",
    seed42_root: str | Path = SEED42_ROOT,
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(output_root) if output_root else PROJECT_ROOT / "models/experiments" / f"phase2_seed_repeats_{stamp}"
    root.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "preparing",
        "seeds": list(SEEDS),
        "experiments": list(EXPERIMENT_IDS),
        "test_split_used": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "seed42_source": str(seed42_root),
    }
    _json_write(root / "repeat_metadata.json", metadata)
    try:
        references = _seed42_references(dataset_dir)
        _json_write(root / "seed_42_reused_results.json", references)
        metadata["split_manifest_sha256"] = next(iter(references.values()))["split_manifest_sha256"]
        metadata["initial_checkpoint_sha256"] = next(iter(references.values()))["initial_checkpoint_sha256"]
        metadata["initial_state_dict_sha256"] = next(iter(references.values()))["initial_state_dict_sha256"]
        metadata["status"] = "running"
        _json_write(root / "repeat_metadata.json", metadata)

        run_roots = {42: {"output_dir": str(seed42_root), "reused": True}}
        for seed in (21, 84):
            seed_root = root / f"seed_{seed}"
            run_screen(
                dataset_dir=dataset_dir,
                output_root=seed_root,
                device_name=device_name,
                seed=seed,
                experiment_ids=EXPERIMENT_IDS,
            )
            run_roots[seed] = {"output_dir": str(seed_root), "reused": False}

        results = {}
        for experiment_id in EXPERIMENT_IDS:
            results[experiment_id] = []
            for seed in SEEDS:
                ref = references[experiment_id] if seed == 42 else {
                    "output_dir": run_roots[seed]["output_dir"],
                    "reused": False,
                }
                results[experiment_id].append(_collect_seed_result(seed, experiment_id, ref))
        report = _build_report(results)
        report["seeds"] = list(SEEDS)
        report["experiment_ids"] = list(EXPERIMENT_IDS)
        report["split_manifest_sha256"] = metadata["split_manifest_sha256"]
        report["initial_checkpoint_sha256"] = metadata["initial_checkpoint_sha256"]
        report["initial_state_dict_sha256"] = metadata["initial_state_dict_sha256"]
        _json_write(root / "seed_repeat_report.json", report)
        _write_markdown_report(root / "seed_repeat_report.md", report)
        metadata.update({
            "status": "completed",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "run_roots": run_roots,
            "report_json": str(root / "seed_repeat_report.json"),
            "report_markdown": str(root / "seed_repeat_report.md"),
        })
        _json_write(root / "repeat_metadata.json", metadata)
        return root
    except Exception as exc:
        metadata.update({
            "status": "failed",
            "failed_utc": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })
        _json_write(root / "repeat_metadata.json", metadata)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", help="HAM10000 root or MELORA_DATASET_DIR")
    parser.add_argument("--output-root", help="New experiment root; must not already exist")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--seed42-root", default=str(SEED42_ROOT))
    args = parser.parse_args()
    output = run_repeats(args.dataset_dir, args.output_root, args.device, args.seed42_root)
    print(f"Seed repeatability outputs: {output}")


if __name__ == "__main__":
    main()
