"""Dataset, split, transform, and loader utilities for HAM10000."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    CLASS_CODES,
    CLASS_TO_INDEX,
    DATASET_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DETERMINISTIC_ALGORITHMS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    METADATA_FILENAME,
    RANDOM_SEED,
    SPLIT_TEST_SIZE,
    SPLIT_VALIDATION_SIZE_WITHIN_DEVELOPMENT,
    TRAIN_HORIZONTAL_FLIP_PROBABILITY,
    TRAIN_ROTATION_DEGREES,
    CLASS_WEIGHT_SCHEME,
    ASPECT_PAD_FILL_RGB,
    COLOR_JITTER_BRIGHTNESS,
    COLOR_JITTER_CONTRAST,
    COLOR_JITTER_HUE,
    COLOR_JITTER_SATURATION,
)


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and PyTorch; request deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # This is best-effort on MPS: PyTorch and the platform may not provide a
    # deterministic implementation for every operation. Evaluation uses eval
    # mode and inference_mode; this flag primarily governs future training.
    torch.use_deterministic_algorithms(
        DETERMINISTIC_ALGORITHMS,
        warn_only=True,
    )
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy in a DataLoader worker from its PyTorch seed."""
    del worker_id  # The seed is assigned by DataLoader's generator.
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_dataset_dir(dataset_dir: str | Path | None = None) -> Path:
    path = Path(dataset_dir).expanduser() if dataset_dir else DATASET_DIR
    if not path.is_dir():
        raise FileNotFoundError(
            f"HAM10000 directory not found: {path}. Set MELORA_DATASET_DIR "
            "or pass --dataset-dir with the directory containing "
            f"{METADATA_FILENAME}."
        )
    return path


def load_metadata(dataset_dir: str | Path | None = None) -> pd.DataFrame:
    """Read HAM10000 metadata and map each image ID to one local JPEG."""
    root = resolve_dataset_dir(dataset_dir)
    metadata_path = root / METADATA_FILENAME
    if not metadata_path.is_file():
        raise FileNotFoundError(f"HAM10000 metadata not found: {metadata_path}")

    frame = pd.read_csv(metadata_path)
    required = {"image_id", "lesion_id", "dx"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Metadata contains missing image, lesion, or class IDs")
    if frame["image_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate image IDs")
    unknown = sorted(set(frame["dx"]) - set(CLASS_CODES))
    if unknown:
        raise ValueError(f"Metadata contains unknown diagnostic classes: {unknown}")

    # HAM10000 may be distributed with duplicate copies of the image folders
    # whose names differ only by capitalization (for example, HAM10000_images_part_1
    # and ham10000_images_part_1). Prefer the canonical folder names and do not
    # recursively scan the entire dataset, which would count those copies twice.
    image_folder_names = (
        "HAM10000_images_part_1",
        "HAM10000_images_part_2",
    )

    image_paths: dict[str, Path] = {}

    for folder_name in image_folder_names:
        image_folder = root / folder_name

        # Be tolerant of datasets where the folder capitalization differs.
        if not image_folder.is_dir():
            matches = [
                child
                for child in root.iterdir()
                if child.is_dir() and child.name.casefold() == folder_name.casefold()
            ]
            if len(matches) == 1:
                image_folder = matches[0]
            elif len(matches) > 1:
                raise ValueError(
                    f"Multiple folders match {folder_name!r} "
                    f"(case-insensitive): {[str(path) for path in matches]}"
                )

        if not image_folder.is_dir():
            raise FileNotFoundError(
                f"HAM10000 image folder not found: {root / folder_name}"
            )

        for image_path in image_folder.glob("*.jpg"):
            image_id = image_path.stem
            if image_id in image_paths:
                raise ValueError(
                    f"Duplicate image file for ID {image_id}: "
                    f"{image_paths[image_id]} and {image_path}"
                )
            image_paths[image_id] = image_path

    if not image_paths:
        raise FileNotFoundError(
            f"No JPEG images found in the expected HAM10000 image folders under {root}"
        )

    frame["path"] = frame["image_id"].map(image_paths)
    missing_images = frame.loc[frame["path"].isna(), "image_id"].tolist()
    if missing_images:
        raise FileNotFoundError(
            f"No JPEG found for {len(missing_images)} metadata images; "
            f"examples: {missing_images[:5]}"
        )
    frame["path"] = frame["path"].map(Path)
    return frame


def create_splits(
    metadata: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Reproduce the notebook's two sequential lesion-level group splits."""
    if seed != RANDOM_SEED:
        raise ValueError(
            f"Phase 1 freezes the established split seed at {RANDOM_SEED}; "
            "a different seed would create a different test partition."
        )
    first = GroupShuffleSplit(n_splits=1, test_size=SPLIT_TEST_SIZE, random_state=seed)
    train_val_idx, test_idx = next(
        first.split(metadata, groups=metadata["lesion_id"])
    )
    train_val = metadata.iloc[train_val_idx].copy()
    test = metadata.iloc[test_idx].copy()

    second = GroupShuffleSplit(
        n_splits=1,
        test_size=SPLIT_VALIDATION_SIZE_WITHIN_DEVELOPMENT,
        random_state=seed,
    )
    train_idx, val_idx = next(
        second.split(train_val, groups=train_val["lesion_id"])
    )
    splits = {
        "train": train_val.iloc[train_idx].copy(),
        "validation": train_val.iloc[val_idx].copy(),
        "test": test,
    }
    verify_splits(splits)
    return splits


def verify_splits(splits: dict[str, pd.DataFrame]) -> None:
    expected_sizes = {"train": 6412, "validation": 1579, "test": 2024}
    actual_sizes = {name: len(frame) for name, frame in splits.items()}
    if actual_sizes != expected_sizes:
        raise ValueError(
            f"Split sizes differ from the established baseline: {actual_sizes}; "
            f"expected {expected_sizes}. Do not continue without investigating."
        )
    names = tuple(splits)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            left = set(splits[left_name]["lesion_id"])
            right = set(splits[right_name]["lesion_id"])
            overlap = left.intersection(right)
            if overlap:
                raise ValueError(
                    f"Lesion leakage between {left_name} and {right_name}: "
                    f"{len(overlap)} overlapping lesion IDs"
                )


def class_weights_from_training_data(
    train_frame: pd.DataFrame,
) -> dict[str, float]:
    """Balanced class weights computed from training rows only."""
    observed = set(train_frame["dx"])
    if observed != set(CLASS_CODES):
        raise ValueError(f"Training split does not contain all classes: {observed}")
    weights = compute_class_weight(
        class_weight=CLASS_WEIGHT_SCHEME,
        classes=np.asarray(CLASS_CODES),
        y=train_frame["dx"].to_numpy(),
    )
    return dict(zip(CLASS_CODES, (float(value) for value in weights)))


class AspectRatioPad:
    """Resize the longest edge to 224 and center-pad with normalized-zero RGB."""

    def __init__(self, size=IMAGE_SIZE, fill=ASPECT_PAD_FILL_RGB):
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        target_h, target_w = self.size
        width, height = image.size
        scale = min(target_w / width, target_h / height)
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        resized = image.resize(
            (resized_w, resized_h),
            resample=Image.Resampling.BILINEAR,
        )
        canvas = Image.new("RGB", (target_w, target_h), color=self.fill)
        left = (target_w - resized_w) // 2
        top = (target_h - resized_h) // 2
        canvas.paste(resized, (left, top))
        return canvas


def build_transform(
    training: bool = False,
    variant: str = "baseline",
) -> transforms.Compose:
    if variant not in {"baseline", "color_jitter", "aspect_pad"}:
        raise ValueError(f"Unknown transform variant: {variant}")

    resize = AspectRatioPad() if variant == "aspect_pad" else transforms.Resize(IMAGE_SIZE)
    ops: list[Any] = [resize]
    if training:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(
                    p=TRAIN_HORIZONTAL_FLIP_PROBABILITY
                ),
                transforms.RandomRotation(
                    TRAIN_ROTATION_DEGREES,
                    fill=ASPECT_PAD_FILL_RGB if variant == "aspect_pad" else 0,
                ),
            ]
        )
        if variant == "color_jitter":
            ops.append(
                transforms.ColorJitter(
                    brightness=COLOR_JITTER_BRIGHTNESS,
                    contrast=COLOR_JITTER_CONTRAST,
                    saturation=COLOR_JITTER_SATURATION,
                    hue=COLOR_JITTER_HUE,
                )
            )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class HAM10000Dataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["path"]) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, CLASS_TO_INDEX[row["dx"]]


def build_datasets(
    splits: dict[str, pd.DataFrame],
    transform_variant: str = "baseline",
) -> dict[str, HAM10000Dataset]:
    return {
        name: HAM10000Dataset(
            splits[name],
            build_transform(training=name == "train", variant=transform_variant),
        )
        for name in ("train", "validation", "test")
        if name in splits
    }


def build_dataloaders(
    datasets: dict[str, Dataset],
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = RANDOM_SEED,
    train_sampler=None,
) -> dict[str, DataLoader]:
    loaders = {}
    for offset, name in enumerate(("train", "validation", "test")):
        if name not in datasets:
            continue
        generator = torch.Generator()
        generator.manual_seed(seed + offset)
        loaders[name] = DataLoader(
            datasets[name],
            batch_size=batch_size,
            shuffle=name == "train" and train_sampler is None,
            sampler=train_sampler if name == "train" else None,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=num_workers > 0,
        )
    return loaders


def build_class_balanced_sampler(
    train_frame: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> torch.utils.data.WeightedRandomSampler:
    """Sample inverse-frequency training rows with replacement, one epoch long."""
    counts = train_frame["dx"].value_counts()
    per_image = torch.as_tensor(
        [1.0 / float(counts[label]) for label in train_frame["dx"]],
        dtype=torch.double,
    )
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        per_image,
        num_samples=len(train_frame),
        replacement=True,
        generator=generator,
    )


def build_power_weighted_sampler(
    train_frame: pd.DataFrame,
    class_count_power: float,
    seed: int = RANDOM_SEED,
) -> torch.utils.data.WeightedRandomSampler:
    """Sample with replacement using per-image weight count(class)^(-power).

    Power 0 is uniform over images, power 1 reproduces the Phase 2 E1
    inverse-frequency weighting, and intermediate powers interpolate in
    log-weight space. The sampler always draws one training-set worth of rows.
    """
    if not 0.0 <= class_count_power <= 1.0:
        raise ValueError("class_count_power must be between 0 and 1 inclusive")
    counts = train_frame["dx"].value_counts()
    if set(counts.index) != set(CLASS_CODES):
        raise ValueError("Training split must contain all configured classes")
    per_image = torch.as_tensor(
        [float(counts[label]) ** (-class_count_power) for label in train_frame["dx"]],
        dtype=torch.double,
    )
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        per_image,
        num_samples=len(train_frame),
        replacement=True,
        generator=generator,
    )


def _distribution(frame: pd.DataFrame) -> dict[str, int]:
    counts = Counter(frame["dx"])
    return {code: int(counts.get(code, 0)) for code in CLASS_CODES}


def build_split_manifest(
    splits: dict[str, pd.DataFrame],
    metadata_path: str | Path,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Build a portable manifest sufficient to identify every partition."""
    verify_splits(splits)
    records = []
    for split_name in ("train", "validation", "test"):
        frame = splits[split_name]
        records.extend(
            {
                "image_id": str(row.image_id),
                "lesion_id": str(row.lesion_id),
                "dx": str(row.dx),
                "split": split_name,
            }
            for row in frame.itertuples(index=False)
        )
    return {
        "schema_version": 1,
        "dataset": "HAM10000",
        "metadata_sha256": sha256_file(metadata_path),
        "split_method": "GroupShuffleSplit, sequential 80/20 then 80/20",
        "seed": seed,
        "test_size": SPLIT_TEST_SIZE,
        "validation_size_within_development": SPLIT_VALIDATION_SIZE_WITHIN_DEVELOPMENT,
        "class_codes_in_index_order": list(CLASS_CODES),
        "split_sizes": {name: len(splits[name]) for name in ("train", "validation", "test")},
        "class_distributions": {
            name: _distribution(splits[name])
            for name in ("train", "validation", "test")
        },
        "records": records,
    }


def ensure_split_manifest(
    splits: dict[str, pd.DataFrame],
    metadata_path: str | Path,
    manifest_path: str | Path,
    seed: int = RANDOM_SEED,
) -> Path:
    """Write the canonical manifest, or reject a mismatch with an existing one."""
    path = Path(manifest_path)
    manifest = build_split_manifest(splits, metadata_path, seed)
    encoded = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != encoded:
            raise ValueError(
                f"Existing split manifest does not match this dataset/split: {path}. "
                "Preserve it and investigate before creating a new manifest."
            )
    else:
        path.write_text(encoded, encoding="utf-8")
    return path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

