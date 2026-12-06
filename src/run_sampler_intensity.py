"""Run the approved Phase 4 sampler intensity sweep on train/validation only."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import traceback
from datetime import datetime, timezone
from pathlib import Path

from src.config import (
    CHECKPOINT_PATHS, CLASS_CODES, CLASS_NAMES, PROJECT_ROOT,
    SPLIT_MANIFEST_PATH, select_device,
)
from src.data import (
    class_weights_from_training_data, create_splits, ensure_split_manifest,
    load_metadata, resolve_dataset_dir, sha256_file,
)
from src.evaluate_checkpoint import _state_dict_sha256, load_checkpoint_model
from src.train_experiment import (
    _experiment_config, _json_write, run_screen,
)

SEEDS = (21, 42, 84)
POWERS = (0.0, 0.5, 0.75, 1.0)
REPEAT_ROOT = PROJECT_ROOT / "models/experiments/phase2_seed_repeats_20261205T160038Z"
SELECTION_METRICS = (
    "loss", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
    "macro_f1", "weighted_f1",
)


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sampler_spec(power: float, n: int) -> dict:
    return {
        "type": "WeightedRandomSampler",
        "class_count_power": power,
        "per_image_weight": "training class count ** (-class_count_power)",
        "num_samples": n,
        "replacement": True,
        "criterion_is_unweighted": True,
    }


def _verify_and_copy_reference(root: Path, seeds: tuple[int, ...], splits: dict,
                               class_weights: dict, split_hash: str,
                               checkpoint_hash: str, state_hash: str) -> dict:
    refs = {}
    for seed in seeds:
        if seed == 42:
            phase2 = PROJECT_ROOT / "models/experiments/phase2_screen_20261205T115811Z"
            source_root = phase2
        else:
            source_root = REPEAT_ROOT / f"seed_{seed}"
        for exp_id in ("E0_baseline", "E1_balanced_sampler"):
            source = source_root / exp_id
            config, meta, hist = (_json(source / x) for x in
                                  ("config.json", "metadata.json", "history.json"))
            ckpt = source / "best_checkpoint.pth"
            if not ckpt.is_file() or meta.get("status") != "completed":
                raise ValueError(f"Reference {seed}/{exp_id} is incomplete")
            if meta.get("test_split_used") is not False:
                raise ValueError(f"Reference {seed}/{exp_id} reports test use")
            expected_id = exp_id
            expected_loss = "weighted_cross_entropy" if exp_id == "E0_baseline" else "cross_entropy"
            expected_sampler = ({"type": "RandomSampler", "shuffle": True}
                                if exp_id == "E0_baseline" else {
                                    "type": "WeightedRandomSampler",
                                    "per_image_weight": "1 / training class count",
                                    "num_samples": len(splits["train"]),
                                    "replacement": True,
                                    "criterion_is_unweighted": True,
                                })
            # Reconstruct Phase 2's complete expected configuration.
            spec = {
                "id": expected_id,
                "title": config["title"],
                "variable": config["designated_variable"],
                "transform": "baseline",
                "loss": expected_loss,
                "sampler": "shuffle" if exp_id == "E0_baseline" else "class_balanced_replacement",
            }
            expected = _experiment_config(spec, seed, class_weights, expected_sampler)
            expected["initial_state_dict_sha256"] = state_hash
            if config != expected:
                raise ValueError(f"Reference config mismatch for {seed}/{exp_id}")
            if meta.get("initial_checkpoint_sha256") != checkpoint_hash:
                raise ValueError(f"Reference checkpoint provenance mismatch for {seed}/{exp_id}")
            if meta.get("initial_state_dict_sha256") != state_hash:
                raise ValueError(f"Reference initial state mismatch for {seed}/{exp_id}")
            if meta.get("split_manifest_sha256") != split_hash:
                raise ValueError(f"Reference split mismatch for {seed}/{exp_id}")
            if len(hist) != config["epochs"]:
                raise ValueError(f"Reference history incomplete for {seed}/{exp_id}")
            dest = root / "references" / exp_id / f"seed_{seed}"
            dest.mkdir(parents=True, exist_ok=False)
            for name in ("config.json", "metadata.json", "history.json", "history.csv", "best_checkpoint.pth"):
                shutil.copy2(source / name, dest / name)
            refs[(seed, exp_id)] = dest
    return refs


def _extract_metrics(metrics: dict) -> dict:
    output = {key: metrics[key] for key in SELECTION_METRICS if key in metrics}
    output["per_class"] = {}
    for code in CLASS_CODES:
        row = dict(metrics["per_class"][code])
        row["true_positives"] = int(round(row["recall"] * row["support"]))
        row["false_negatives"] = int(row["support"] - row["true_positives"])
        output["per_class"][code] = row
    # Phase 2 E0/E1 summaries predate aggregate precision/recall/F1 fields.
    # Reconstruct only metrics exactly defined by their saved per-class values;
    # record derivation so these values cannot be mistaken for persisted fields.
    derived = {}
    per_class = output["per_class"]
    total_support = sum(row["support"] for row in per_class.values())
    derivations = {
        "macro_precision": (
            sum(row["precision"] for row in per_class.values()) / len(CLASS_CODES),
            "arithmetic mean of saved per-class precision",
        ),
        "macro_recall": (
            sum(row["recall"] for row in per_class.values()) / len(CLASS_CODES),
            "arithmetic mean of saved per-class recall",
        ),
        "weighted_f1": (
            sum(row["f1"] * row["support"] for row in per_class.values()) / total_support,
            "support-weighted mean of saved per-class F1",
        ),
    }
    for key, (value, formula) in derivations.items():
        if key not in output:
            output[key] = value
            derived[key] = {"formula": formula, "source": "saved per_class metrics"}
    for key in SELECTION_METRICS:
        output.setdefault(key, None)
    output["derived_metrics"] = derived
    # Earlier Phase 2 runs predate persisted confusion matrices. Newly run
    # Phase 4 histories include them; retain null for historical references.
    output["confusion_matrix"] = metrics.get("confusion_matrix")
    return output


def _run_record(seed: int, experiment_id: str, output_dir: Path, reused: bool) -> dict:
    meta, history = _json(output_dir / "metadata.json"), _json(output_dir / "history.json")
    config = _json(output_dir / "config.json")
    if meta.get("status") != "completed" or meta.get("test_split_used") is not False:
        raise ValueError(f"Run {seed}/{experiment_id} is incomplete or used test data")
    selected = meta["best_validation_metrics"]
    return {
        "seed": seed, "experiment_id": experiment_id, "reused": reused,
        "output_dir": str(output_dir), "config": config,
        "config_sha256": sha256_file(output_dir / "config.json"),
        "checkpoint_sha256": sha256_file(output_dir / "best_checkpoint.pth"),
        "best_epoch": meta["best_epoch"],
        "metrics": _extract_metrics(selected),
        "provenance": {
            "metadata_path": str(output_dir / "metadata.json"),
            "config_path": str(output_dir / "config.json"),
            "checkpoint_path": str(output_dir / "best_checkpoint.pth"),
            "metadata_sha256": sha256_file(output_dir / "metadata.json"),
            "config_sha256": sha256_file(output_dir / "config.json"),
            "checkpoint_sha256": sha256_file(output_dir / "best_checkpoint.pth"),
            "initial_checkpoint_sha256": meta.get("initial_checkpoint_sha256"),
            "initial_state_dict_sha256": meta.get("initial_state_dict_sha256"),
            "split_manifest_sha256": meta.get("split_manifest_sha256"),
            "environment": meta.get("environment"),
            "device": meta.get("device"),
            "test_split_used": meta.get("test_split_used"),
        },
        "per_epoch": [{
            "epoch": row["epoch"],
            **{f"train_{k}": row["train"][k] for k in SELECTION_METRICS if k in row["train"]},
            **{f"validation_{k}": row["validation"][k] for k in SELECTION_METRICS if k in row["validation"]},
            "validation_per_class": row["validation"]["per_class"],
            "validation_confusion_matrix": row["validation"].get("confusion_matrix"),
        } for row in history],
    }


def _mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values),
            "std_sample": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values)}


def _consolidate(root: Path, records: list[dict], refs: dict, split_hash: str,
                 checkpoint_hash: str, state_hash: str) -> dict:
    for seed in SEEDS:
        for exp_id in ("E0_baseline", "E1_balanced_sampler"):
            records.append(_run_record(seed, exp_id, refs[(seed, exp_id)], True))
    report = {
        "status": "completed", "seeds": list(SEEDS), "powers": list(POWERS),
        "split_manifest_sha256": split_hash,
        "initial_checkpoint_sha256": checkpoint_hash,
        "initial_state_dict_sha256": state_hash,
        "test_split_used": False,
        "interpretation": "Validation-only descriptive results; three seeds do not establish statistical significance.",
        "metric_schema_notes": {
            "macro_precision": "Persisted for the nine Phase 4 runs; reconstructed as the arithmetic mean of saved per-class precision for E0/E1 references, which predate the aggregate field.",
            "macro_recall": "Persisted for the nine Phase 4 runs; reconstructed as the arithmetic mean of saved per-class recall for E0/E1 references.",
            "weighted_f1": "Persisted for the nine Phase 4 runs; reconstructed as the support-weighted mean of saved per-class F1 for E0/E1 references.",
            "reference_confusion_matrices": "Unavailable: copied Phase 2 E0/E1 selected-epoch summaries and histories contain no confusion matrix. They are represented as null; no matrix was inferred.",
        },
        "runs": sorted(records, key=lambda x: (x["experiment_id"], x["seed"])),
        "aggregates": {}, "paired_to_E0": {}, "paired_to_E1": {},
    }
    grouped = {}
    for r in report["runs"]:
        grouped.setdefault(r["experiment_id"], []).append(r)
    expected_ids = {f"alpha_{power:.2f}" for power in (0.0, 0.5, 0.75)}
    phase4_runs = [r for r in report["runs"] if r["experiment_id"] in expected_ids]
    phase4_pairs = [(r["experiment_id"], r["seed"]) for r in phase4_runs]
    expected_pairs = {(f"alpha_{power:.2f}", seed)
                      for power in (0.0, 0.5, 0.75) for seed in SEEDS}
    if len(phase4_runs) != 9 or len(set(phase4_pairs)) != 9 or set(phase4_pairs) != expected_pairs:
        raise ValueError("Expected each of the nine Phase 4 runs exactly once")
    for exp_id, runs in grouped.items():
        report["aggregates"][exp_id] = {
            "metrics": {k: _mean_sd([r["metrics"][k] for r in runs]) for k in SELECTION_METRICS},
            "per_class": {
                code: {metric: _mean_sd([r["metrics"]["per_class"][code][metric] for r in runs])
                       for metric in ("precision", "recall", "f1", "true_positives")}
                      | {"support": runs[0]["metrics"]["per_class"][code]["support"]}
                for code in CLASS_CODES
            },
        }
    for exp_id, runs in grouped.items():
        if exp_id == "E0_baseline":
            continue
        paired = []
        for run in runs:
            base = next(r for r in grouped["E0_baseline"] if r["seed"] == run["seed"])
            paired.append({"seed": run["seed"], "delta_macro_f1": run["metrics"]["macro_f1"] - base["metrics"]["macro_f1"],
                           "delta_balanced_accuracy": run["metrics"]["balanced_accuracy"] - base["metrics"]["balanced_accuracy"],
                           "minority": {code: {
                               "recall_delta": run["metrics"]["per_class"][code]["recall"] - base["metrics"]["per_class"][code]["recall"],
                               "tp_delta": run["metrics"]["per_class"][code]["true_positives"] - base["metrics"]["per_class"][code]["true_positives"],
                               "candidate_tp": run["metrics"]["per_class"][code]["true_positives"],
                               "baseline_tp": base["metrics"]["per_class"][code]["true_positives"],
                               "support": run["metrics"]["per_class"][code]["support"],
                           } for code in ("akiec", "df", "mel")}})
        report["paired_to_E0"][exp_id] = paired
    for exp_id, runs in grouped.items():
        if not exp_id.startswith("alpha_"):
            continue
        paired = []
        for run in runs:
            reference = next(r for r in grouped["E1_balanced_sampler"] if r["seed"] == run["seed"])
            paired.append({
                "seed": run["seed"],
                "delta_macro_f1": run["metrics"]["macro_f1"] - reference["metrics"]["macro_f1"],
                "delta_balanced_accuracy": run["metrics"]["balanced_accuracy"] - reference["metrics"]["balanced_accuracy"],
            })
        report["paired_to_E1"][exp_id] = paired
    return report


def _markdown(report: dict) -> str:
    lines = ["# Phase 4 — sampler intensity sweep", "",
             "Validation-only results. The fixed test split was not accessed. Three-seed summaries are descriptive, not evidence of statistical significance.", "",
             "## Aggregate metrics (mean ± sample SD)", "",
             "| Candidate | Loss | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, agg in report["aggregates"].items():
        def cell(key):
            item = agg["metrics"][key]
            return f"{item['mean']:.4f} ± {item['std_sample']:.4f}"
        lines.append(f"| {name} | " + " | ".join(cell(k) for k in SELECTION_METRICS) + " |")
    lines += ["", "## Minority-class recall and true positives", "",
              "TP values are from the fixed validation split; their support is identical across runs.", "",
              "| Candidate | Seed | AKIEC TP / support (recall) | DF TP / support (recall) | Melanoma TP / support (recall) | Δ macro F1 vs E0 | Δ balanced accuracy vs E0 | Δ macro F1 vs E1 | Δ balanced accuracy vs E1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by_seed = {(r["experiment_id"], r["seed"]): r for r in report["runs"]}
    for exp_id in report["aggregates"]:
        if exp_id == "E0_baseline":
            continue
        for seed in SEEDS:
            run, base = by_seed[(exp_id, seed)], by_seed[("E0_baseline", seed)]
            e1 = by_seed[("E1_balanced_sampler", seed)]
            vals = []
            for code in ("akiec", "df", "mel"):
                c = run["metrics"]["per_class"][code]
                vals.append(f"{c['true_positives']}/{c['support']} ({c['recall']:.3f})")
            lines.append(f"| {exp_id} | {seed} | " + " | ".join(vals) +
                         f" | {run['metrics']['macro_f1']-base['metrics']['macro_f1']:+.4f} | {run['metrics']['balanced_accuracy']-base['metrics']['balanced_accuracy']:+.4f} | {run['metrics']['macro_f1']-e1['metrics']['macro_f1']:+.4f} | {run['metrics']['balanced_accuracy']-e1['metrics']['balanced_accuracy']:+.4f} |")
    lines += ["", "## Per-class metrics (mean ± sample SD)", ""]
    for exp_id, agg in report["aggregates"].items():
        lines += [f"### {exp_id}", "", "| Class | Precision | Recall | F1 | TP | Support |", "|---|---:|---:|---:|---:|---:|"]
        for code in CLASS_CODES:
            c = agg["per_class"][code]
            fmt = lambda k: f"{c[k]['mean']:.4f} ± {c[k]['std_sample']:.4f}"
            tp = c["true_positives"]
            lines.append(f"| {code} — {CLASS_NAMES[code]} | {fmt('precision')} | {fmt('recall')} | {fmt('f1')} | {tp['mean']:.1f} ± {tp['std_sample']:.1f} | {c['support']} |")
        lines.append("")
    lines += ["## Per-seed validation metrics", "",
              "| Experiment | Seed | Loss | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Best epoch |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run in report["runs"]:
        m = run["metrics"]
        values = ["unavailable" if m.get(k) is None else f"{m[k]:.6f}" for k in SELECTION_METRICS]
        lines.append(f"| {run['experiment_id']} | {run['seed']} | " + " | ".join(values) + f" | {run['best_epoch']} |")
    lines += ["", "## Confusion matrices", "",
              "Rows are true classes and columns are predicted classes, in configured class order: " + ", ".join(CLASS_CODES) + ". Matrices are for each run's selected validation epoch. `Unavailable` means no matrix was saved in the historical reference artifacts; none was inferred.", ""]
    for run in report["runs"]:
        matrix = run["metrics"].get("confusion_matrix")
        lines += [f"### {run['experiment_id']} — seed {run['seed']}", ""]
        if matrix is None:
            lines += ["Unavailable in the saved Phase 2 reference records.", ""]
        else:
            lines += ["```text", "true\\pred " + " ".join(CLASS_CODES)]
            lines += [code + " " + " ".join(str(value) for value in row)
                      for code, row in zip(CLASS_CODES, matrix)]
            lines += ["```", ""]
    lines += ["## Checkpoint and provenance hashes", "",
              "| Experiment | Seed | Best checkpoint SHA256 | Config SHA256 | Metadata SHA256 | Split SHA256 | Initial checkpoint SHA256 | Initial state SHA256 | Test used |",
              "|---|---:|---|---|---|---|---|---|---|"]
    for run in report["runs"]:
        p = run["provenance"]
        lines.append(f"| {run['experiment_id']} | {run['seed']} | `{p['checkpoint_sha256']}` | `{p['config_sha256']}` | `{p['metadata_sha256']}` | `{p['split_manifest_sha256']}` | `{p['initial_checkpoint_sha256']}` | `{p['initial_state_dict_sha256']}` | {p['test_split_used']} |")
    lines += ["", "## Metric schema notes", ""]
    for key, note in report["metric_schema_notes"].items():
        lines.append(f"- **{key}:** {note}")
    lines += ["", "## Per-epoch histories", "", "Complete per-seed training and validation histories, class metrics, and confusion matrices are recorded in `phase4_report.json` and individual run `history.json` files.", "",
              "## Interpretation and guardrails", "",
              "Compare each sampler setting with the same-seed E0 reference. Macro F1 is primary and balanced accuracy is the tie-breaker, but a gain is not a sufficient basis for selection if balanced accuracy regresses or AKIEC, DF, or melanoma recall falls. Any recall reduction is visible in the paired table; reductions of at least 10 percentage points should be treated as major. Three seeds do not establish statistical significance.", ""]
    return "\n".join(lines)


def _checkpoint_inventory(root: Path) -> dict[str, str]:
    paths = list(CHECKPOINT_PATHS.values()) + list(root.rglob("*.pth"))
    return {str(path.resolve()): sha256_file(path) for path in sorted(set(paths)) if path.is_file()}


def _validate_saved_run(output_dir: Path, expected_seed: int, expected_id: str,
                        require_confusion: bool) -> None:
    config = _json(output_dir / "config.json")
    metadata = _json(output_dir / "metadata.json")
    history = _json(output_dir / "history.json")
    checkpoint = output_dir / "best_checkpoint.pth"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError(f"Missing or empty checkpoint: {checkpoint}")
    if config.get("seed") != expected_seed or config.get("experiment_id") != expected_id:
        raise ValueError(f"Configuration identity mismatch: {output_dir}")
    if metadata.get("status") != "completed" or metadata.get("test_split_used") is not False:
        raise ValueError(f"Run is incomplete or reports test use: {output_dir}")
    if not isinstance(metadata.get("best_epoch"), int) or not (1 <= metadata["best_epoch"] <= len(history)):
        raise ValueError(f"Selected epoch missing/out of range: {output_dir}")
    if len(history) != config.get("epochs"):
        raise ValueError(f"Per-epoch history count differs from config: {output_dir}")
    selected = metadata.get("best_validation_metrics")
    if not isinstance(selected, dict) or not isinstance(selected.get("per_class"), dict):
        raise ValueError(f"Selected validation metrics missing: {output_dir}")
    if not {"accuracy", "balanced_accuracy", "macro_f1"}.issubset(selected):
        raise ValueError(f"Required saved validation metrics missing: {output_dir}")
    selected_epoch = history[metadata["best_epoch"] - 1]
    if selected_epoch.get("validation", {}).get("macro_f1") != selected.get("macro_f1"):
        raise ValueError(f"Selected epoch and selected validation metrics disagree: {output_dir}")
    for record in history:
        for split_name in ("train", "validation"):
            metrics = record.get(split_name, {})
            if not {"loss", "accuracy", "balanced_accuracy", "macro_f1", "per_class"}.issubset(metrics):
                raise ValueError(f"Per-epoch {split_name} metrics missing: {output_dir}")
        val_cm = record["validation"].get("confusion_matrix")
        if require_confusion and (not isinstance(val_cm, list) or len(val_cm) != len(CLASS_CODES)
                                  or any(not isinstance(row, list) or len(row) != len(CLASS_CODES) for row in val_cm)):
            raise ValueError(f"Validation confusion matrix missing or malformed: {output_dir}")
    for code in CLASS_CODES:
        if not {"precision", "recall", "f1", "support"}.issubset(selected["per_class"].get(code, {})):
            raise ValueError(f"Selected per-class metrics missing for {code}: {output_dir}")
    if require_confusion:
        cm = selected.get("confusion_matrix")
        if not isinstance(cm, list) or len(cm) != len(CLASS_CODES) or any(len(row) != len(CLASS_CODES) for row in cm):
            raise ValueError(f"Selected validation confusion matrix missing: {output_dir}")


def consolidate_existing(root: str | Path) -> tuple[Path, Path]:
    """Read saved run records only and consolidate without training or data loading."""
    root = Path(root).resolve()
    before_hashes = _checkpoint_inventory(root)
    records = []
    phase4_dirs = []
    for power in (0.0, 0.5, 0.75):
        for seed in SEEDS:
            exp_id = f"alpha_{power:.2f}"
            run_dir = root / exp_id / f"seed_{seed}"
            _validate_saved_run(run_dir, seed, exp_id, require_confusion=True)
            phase4_dirs.append(run_dir)
            records.append(_run_record(seed, exp_id, run_dir, False))
    if len(records) != 9 or len({(r["experiment_id"], r["seed"]) for r in records}) != 9:
        raise ValueError("Phase 4 directory must contain exactly nine distinct runs")

    refs = {}
    for exp_id in ("E0_baseline", "E1_balanced_sampler"):
        for seed in SEEDS:
            ref_dir = root / "references" / exp_id / f"seed_{seed}"
            _validate_saved_run(ref_dir, seed, exp_id, require_confusion=False)
            refs[(seed, exp_id)] = ref_dir

    all_meta = [_json(d / "metadata.json") for d in phase4_dirs]
    split_hashes = {m.get("split_manifest_sha256") for m in all_meta}
    init_hashes = {m.get("initial_checkpoint_sha256") for m in all_meta}
    state_hashes = {m.get("initial_state_dict_sha256") for m in all_meta}
    if len(split_hashes) != 1 or len(init_hashes) != 1 or len(state_hashes) != 1:
        raise ValueError("Phase 4 run provenance hashes do not agree")
    split_hash = next(iter(split_hashes))
    init_hash = next(iter(init_hashes))
    state_hash = next(iter(state_hashes))
    report = _consolidate(root, records, refs, split_hash, init_hash, state_hash)
    report["integrity_checks"] = {
        "phase4_run_count": len(records),
        "phase4_run_pairs_unique": True,
        "all_nine_phase4_runs_represented_once": True,
        "all_phase4_runs_completed": True,
        "all_phase4_runs_have_selected_checkpoint_history_metrics_and_confusion_matrices": True,
        "all_runs_report_test_split_used_false": True,
        "checkpoint_sha256_inventory_before_consolidation": before_hashes,
    }
    json_path = root / "phase4_report.json"
    markdown_path = root / "phase4_report.md"
    _json_write(json_path, report)
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    after_hashes = _checkpoint_inventory(root)
    unchanged = before_hashes == after_hashes
    report["integrity_checks"]["checkpoint_sha256_inventory_after_consolidation"] = after_hashes
    report["integrity_checks"]["all_original_and_phase4_checkpoints_unchanged"] = unchanged
    if not unchanged:
        raise RuntimeError("Checkpoint hash inventory changed during report consolidation")
    _json_write(json_path, report)
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def run_phase4(dataset_dir=None, output_root=None, device_name="mps", pilot_only=False) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(output_root) if output_root else PROJECT_ROOT / "models/experiments" / f"phase4_sampler_intensity_{stamp}"
    root.mkdir(parents=True, exist_ok=False)
    state = {"status": "preparing", "seeds": list(SEEDS), "powers": list(POWERS),
             "pilot": {"power": 0.5, "seed": 21}, "device_requested": device_name,
             "test_split_used": False, "started_utc": datetime.now(timezone.utc).isoformat()}
    _json_write(root / "phase4_metadata.json", state)
    try:
        device = select_device(device_name)
        dataset_root = resolve_dataset_dir(dataset_dir)
        splits = create_splits(load_metadata(dataset_root))
        manifest = ensure_split_manifest(splits, dataset_root / "HAM10000_metadata.csv", SPLIT_MANIFEST_PATH)
        split_hash = sha256_file(manifest)
        if split_hash != "58aa745a6e6500262850e6272e89facd6ff3f65377db6527b143497472ca2058":
            raise ValueError("The fixed Phase 1/2 split manifest hash changed")
        class_weights = class_weights_from_training_data(splits["train"])
        checkpoint = CHECKPOINT_PATHS["Pretrained ResNet50"]
        checkpoint_hash = sha256_file(checkpoint)
        model, _ = load_checkpoint_model("resnet50", device=select_device("cpu"))
        state_hash = _state_dict_sha256(model)
        del model
        if checkpoint_hash != "2e5b4e3df16aa314f558e7535d42417137c2b9ab6e389439ebab6ca2053f4981":
            raise ValueError("The approved common initialization checkpoint hash changed")
        if state_hash != "e2ca79b0958611e06ba252a52a3d88f165529492de33a716e220e3af11bc6196":
            raise ValueError("The approved common initialization state hash changed")
        refs = _verify_and_copy_reference(root, SEEDS, splits, class_weights, split_hash,
                                           checkpoint_hash, state_hash)
        state.update({"status": "running", "device": str(device), "dataset_root": str(dataset_root),
                      "split_manifest_sha256": split_hash, "initial_checkpoint_sha256": checkpoint_hash,
                      "initial_state_dict_sha256": state_hash,
                      "split_sizes": {k: len(splits[k]) for k in ("train", "validation", "test")},
                      "test_data_loaded": False})
        _json_write(root / "phase4_metadata.json", state)
        records = []
        # Pilot first: intermediate strength, first required seed.
        schedule = [(0.5, 21)]
        if not pilot_only:
            schedule += [(p, s) for p in (0.0, 0.5, 0.75) for s in SEEDS if (p, s) != (0.5, 21)]
        for power, seed in schedule:
            exp_id = f"alpha_{power:.2f}"
            spec = {"id": exp_id, "title": f"Unweighted cross entropy with sampler power {power:.2f}",
                    "variable": "sampler_intensity", "transform": "baseline", "loss": "cross_entropy",
                    "sampler": "power_weighted_replacement", "sampler_exponent": power}
            run_dir = root / exp_id / f"seed_{seed}"
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            # run_screen creates its output root exclusively; one run per invocation preserves strict sequential order.
            screen_root = run_dir / "runner"
            run_screen(dataset_dir=dataset_root, output_root=screen_root, device_name=device_name,
                       seed=seed, experiment_specs=[spec])
            # Lift files from nested experiment path to stable run directory.
            produced = screen_root / exp_id
            for child in produced.iterdir():
                target = run_dir / child.name
                if child.is_dir():
                    shutil.copytree(child, target)
                else:
                    shutil.copy2(child, target)
            shutil.rmtree(screen_root)
            records.append(_run_record(seed, exp_id, run_dir, False))
            if power == 0.5 and seed == 21:
                state["pilot"] = {"power": power, "seed": seed, "status": "completed",
                                  "metrics": records[-1]["metrics"], "run_dir": str(run_dir)}
                _json_write(root / "pilot_report.json", state["pilot"])
                _json_write(root / "phase4_metadata.json", state)
            print(f"Completed {exp_id} seed {seed} on {device}", flush=True)
        if pilot_only:
            state.update({"status": "pilot_completed", "completed_utc": datetime.now(timezone.utc).isoformat()})
            _json_write(root / "phase4_metadata.json", state)
            return root
        report = _consolidate(root, records, refs, split_hash, checkpoint_hash, state_hash)
        _json_write(root / "phase4_report.json", report)
        (root / "phase4_report.md").write_text(_markdown(report), encoding="utf-8")
        state.update({"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat(),
                      "report_json": str(root / "phase4_report.json"),
                      "report_markdown": str(root / "phase4_report.md")})
        _json_write(root / "phase4_metadata.json", state)
        return root
    except Exception as exc:
        state.update({"status": "failed", "failed_utc": datetime.now(timezone.utc).isoformat(),
                      "exception_type": type(exc).__name__, "message": str(exc),
                      "traceback": traceback.format_exc()})
        _json_write(root / "phase4_metadata.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir")
    parser.add_argument("--output-root")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--pilot-only", action="store_true", help="Run only alpha=0.50 seed 21")
    parser.add_argument("--consolidate-only", action="store_true",
                        help="Generate reports from an existing Phase 4 directory; performs no training")
    args = parser.parse_args()
    if args.consolidate_only:
        if not args.output_root:
            parser.error("--consolidate-only requires --output-root")
        paths = consolidate_existing(args.output_root)
        print(f"JSON report: {paths[0]}\nMarkdown report: {paths[1]}")
        return
    print(run_phase4(args.dataset_dir, args.output_root, args.device, args.pilot_only))


if __name__ == "__main__":
    main()
