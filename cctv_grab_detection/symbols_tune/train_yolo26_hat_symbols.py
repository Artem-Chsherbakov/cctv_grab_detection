#!/usr/bin/env python3
"""
Prepare and train YOLO26n on six-class hat-symbol annotations.

The source dataset is the output of:
    multicam_hat_crop_collector.py
    hat_crop_annotator.py

Expected source session layout
------------------------------
    <session>/
        images/
            ch05/*.jpg
            ch06/*.jpg
            ...
        labels/
            ch05/*.txt
            ch06/*.txt
            ...

A non-empty TXT file is a positive YOLO annotation. An intentionally empty TXT
file is an explicit negative. Images with no TXT file are skipped, because they
have not been reviewed yet.

Recommended run: prepare CLAHE dataset and train
------------------------------------------------
python train_yolo26n_hat_symbols.py \
    --sessions hat_crop_dataset/session_20260701_143000 \
    --prepared-dir hat_symbols_clahe \
    --family n \
    --preprocess clahe \
    --clahe-clip-limit 3.8 \
    --clahe-grid-size 8 \
    --split-by session-camera \
    --epochs 220 \
    --imgsz 640 \
    --batch -1 \
    --device 0 \
    --workers 8 \
    --cache disk

Use several recording sessions
-------------------------------
python train_yolo26n_hat_symbols.py \
    --sessions \
        hat_crop_dataset/session_20260701_143000 \
        hat_crop_dataset/session_20260702_101500 \
        hat_crop_dataset/session_20260703_164200 \
    --prepared-dir hat_symbols_clahe \
    --preprocess clahe \
    --split-by session-camera \
    --overwrite

Prepare only
------------
python train_yolo26n_hat_symbols.py \
    --sessions hat_crop_dataset/session_20260701_143000 \
    --prepared-dir hat_symbols_clahe \
    --prepare-only

Train an already prepared dataset
---------------------------------
python train_yolo26n_hat_symbols.py \
    --prepared-dir hat_symbols_clahe \
    --train-only \
    --family n \
    --epochs 220 \
    --device 0

Run an RGB baseline with the same deterministic split
------------------------------------------------------
python train_yolo26n_hat_symbols.py \
    --sessions hat_crop_dataset/session_20260701_143000 \
    --prepared-dir hat_symbols_rgb \
    --preprocess none \
    --seed 42 \
    --overwrite

Why three-channel grayscale is the default
------------------------------------------
CLAHE is applied to a grayscale image and the resulting plane is replicated to
B, G and R. This keeps the standard three-channel YOLO26n architecture and its
pretrained first-layer weights intact. It also avoids requiring a custom
one-channel inference pipeline. Use --output-channels 1 only when you explicitly
want a true one-channel model; the generated data.yaml then contains channels: 1.

Important deployment requirement
--------------------------------
The final detector must receive the same preprocessing used for training. For
the default setup, each production hat crop must pass through:

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.8, tileGridSize=(8, 8)).apply(gray)
    crop = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

Do this before model.predict(), track(), ONNX inference, or TensorRT inference.
Applying CLAHE only during training creates a train/deployment domain mismatch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import ultralytics
from ultralytics import YOLO

import cv2
import numpy as np


DEFAULT_CLASSES = (
    "circle_plain",
    "circle_dot",
    "triangle_plain",
    "triangle_dot",
    "square_plain",
    "square_dot",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    session_dir: Path
    session_name: str
    image_path: Path
    label_path: Path
    relative_image_path: Path
    state: str  # positive or negative
    class_counts: tuple[int, ...]
    group_key: str

    @property
    def object_count(self) -> int:
        return int(sum(self.class_counts))


@dataclass(frozen=True)
class GroupStats:
    key: str
    image_count: int
    positive_count: int
    negative_count: int
    class_counts: tuple[int, ...]


# =============================================================================
# CLI parsing
# =============================================================================


def parse_batch(value: str) -> int | float:
    value = value.strip()
    try:
        if any(token in value.lower() for token in (".", "e")):
            return float(value)
        return int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "--batch must be an integer, -1, or a GPU-memory fraction such as 0.70"
        ) from error


def parse_cache(value: str) -> bool | str:
    normalized = value.strip().lower()
    if normalized in {"false", "no", "none", "0", "off"}:
        return False
    if normalized in {"true", "yes", "1", "on", "ram"}:
        return "ram"
    if normalized == "disk":
        return "disk"
    raise argparse.ArgumentTypeError("--cache must be false, ram, or disk")


def parse_classes(value: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(",") if item.strip())
    if len(names) != 6:
        raise argparse.ArgumentTypeError(
            f"Exactly six comma-separated class names are required; received {len(names)}"
        )
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError("Class names must be unique")
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a derived grayscale/CLAHE YOLO dataset from reviewed hat crops "
            "and fine-tune Ultralytics YOLO26n."
        )
    )

    source = parser.add_argument_group("source dataset")
    source.add_argument(
        "--sessions",
        nargs="+",
        type=Path,
        default=[],
        help=(
            "One or more collector session directories. A parent directory is "
            "also accepted when it directly contains session_*/images folders."
        ),
    )
    source.add_argument(
        "--prepared-dir",
        type=Path,
        required=True,
        help="Output YOLO dataset root containing images/, labels/, data.yaml and manifests.",
    )
    source.add_argument(
        "--classes",
        type=parse_classes,
        default=DEFAULT_CLASSES,
        help="Six comma-separated class names in annotator class-ID order.",
    )
    source.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if any discovered source image has no annotation TXT file.",
    )
    source.add_argument(
        "--skip-invalid-labels",
        action="store_true",
        help="Skip malformed non-empty label files instead of stopping.",
    )

    mode = parser.add_argument_group("execution mode")
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build the processed dataset and stop before training.",
    )
    mode.add_argument(
        "--train-only",
        action="store_true",
        help="Train from an existing prepared-dir/data.yaml without rebuilding it.",
    )
    mode.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace prepared images, labels, YAML and manifests. Existing runs/ are retained.",
    )

    preprocessing = parser.add_argument_group("preprocessing")
    preprocessing.add_argument(
        "--preprocess",
        choices=("clahe", "grayscale", "none"),
        default="clahe",
        help="Offline image preprocessing applied equally to train, val and test.",
    )
    preprocessing.add_argument(
        "--clahe-clip-limit",
        type=float,
        default=3.8,
        help="cv2.createCLAHE clipLimit. Used only with --preprocess clahe.",
    )
    preprocessing.add_argument(
        "--clahe-grid-size",
        type=int,
        default=8,
        help="Square CLAHE tileGridSize. Used only with --preprocess clahe.",
    )
    preprocessing.add_argument(
        "--output-channels",
        type=int,
        choices=(1, 3),
        default=3,
        help=(
            "1 writes true grayscale and adds channels: 1 to data.yaml; "
            "3 replicates grayscale to BGR and preserves the standard model stem."
        ),
    )
    preprocessing.add_argument(
        "--image-format",
        choices=("png", "jpg"),
        default="png",
        help="PNG avoids another lossy JPEG recompression; JPG uses less disk space.",
    )
    preprocessing.add_argument(
        "--jpeg-quality",
        type=int,
        default=97,
        help="JPEG quality when --image-format jpg is selected.",
    )

    splitting = parser.add_argument_group("grouped split")
    splitting.add_argument(
        "--split-by",
        choices=("session-camera", "camera", "session", "random"),
        default="session-camera",
        help=(
            "Grouping unit kept entirely in one split. session-camera is the safest "
            "default for adjacent frames gathered under multiple cameras."
        ),
    )
    splitting.add_argument("--train-ratio", type=float, default=0.70)
    splitting.add_argument("--val-ratio", type=float, default=0.15)
    splitting.add_argument("--test-ratio", type=float, default=0.15)
    splitting.add_argument("--seed", type=int, default=42)
    splitting.add_argument(
        "--split-search-attempts",
        type=int,
        default=5000,
        help="Random grouped partitions evaluated to improve image/class balance.",
    )

    training = parser.add_argument_group("YOLO26 training")
    training.add_argument(
        "--family",
        dest="model_family",
        default="n",
        help=(
            "YOLO26 model family (n, s, m, l, x). The script loads weights from "
            "common_models/80class/yolo26<family>.pt and downloads them there if missing."
        ),
    )
    training.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help=(
            "Where to duplicate the best checkpoint. Defaults to "
            "<repo>/common_models/symbols."
        ),
    )
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--imgsz", type=int, default=640)
    training.add_argument("--batch", type=parse_batch, default=-1)
    training.add_argument("--device", default="0")
    training.add_argument("--workers", type=int, default=8)
    training.add_argument("--cache", type=parse_cache, default="disk")
    training.add_argument("--patience", type=int, default=45)
    training.add_argument("--optimizer", default="auto")
    training.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Training project directory. Defaults to <prepared-dir>/runs.",
    )
    training.add_argument("--name", default="yolo26n_hat_symbols_clahe")
    training.add_argument(
        "--cls-pw",
        type=float,
        default=0.0,
        help="YOLO26 class-weighting power; keep 0 unless classes are meaningfully imbalanced.",
    )
    training.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    training.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    training.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Do not evaluate best.pt on the prepared test split after training.",
    )

    augmentation = parser.add_argument_group("training augmentation")
    augmentation.add_argument("--hsv-v", type=float, default=0.12)
    augmentation.add_argument("--degrees", type=float, default=12.0)
    augmentation.add_argument("--translate", type=float, default=0.08)
    augmentation.add_argument("--scale", type=float, default=0.30)
    augmentation.add_argument("--shear", type=float, default=2.0)
    augmentation.add_argument("--perspective", type=float, default=0.0005)
    augmentation.add_argument(
        "--fliplr",
        type=float,
        default=0.0,
        help="Disabled by default because mirroring may create impossible symbol/dot layouts.",
    )
    augmentation.add_argument("--flipud", type=float, default=0.0)
    augmentation.add_argument("--mosaic", type=float, default=0.25)
    augmentation.add_argument("--close-mosaic", type=int, default=20)
    augmentation.add_argument("--mixup", type=float, default=0.0)

    return parser


# =============================================================================
# Source discovery and label validation
# =============================================================================


# =============================================================================
# Model resolution / export helpers
# =============================================================================


def normalize_yolo26_family(raw: str) -> str:
    value = raw.strip().lower()
    if not value:
        raise ValueError("Model family cannot be empty")
    match = re.fullmatch(r"(?:yolo26)?([a-z0-9]+)", value)
    if not match:
        raise ValueError(f"Unsupported model family: {raw!r}")
    family = match.group(1)
    if not re.fullmatch(r"[a-z0-9]+", family):
        raise ValueError(f"Unsupported model family: {raw!r}")
    return family


def ensure_yolo26_weights(
    family: str,
    *,
    weights_dir: Path,
) -> Path:
    """Ensure `weights_dir/yolo26{family}.pt` exists, downloading via Ultralytics if needed."""
    family = normalize_yolo26_family(family)
    weights_dir = weights_dir.expanduser().resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = (weights_dir / f"yolo26{family}.pt").resolve()
    if target.is_file():
        return target

    try:
        from ultralytics.utils.downloads import attempt_download_asset
    except Exception as error:
        raise RuntimeError(
            "Ultralytics is required to auto-download pretrained weights. "
            "Install/update it with: pip install -U ultralytics"
        ) from error

    downloaded = Path(attempt_download_asset(target.name)).expanduser().resolve()
    if not downloaded.is_file():
        raise FileNotFoundError(
            f"Ultralytics download did not produce a file for: {target.name}"
        )
    shutil.copy2(downloaded, target)
    return target


def format_score_for_filename(value: float) -> str:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        return "nan"
    return f"{value:.4f}".replace(".", "p")


def compute_map50_95_from_metrics(metrics: object) -> float | None:
    """Return mAP50-95 (Ultralytics `metrics.box.map`) or None."""
    try:
        value = float(getattr(getattr(metrics, "box"), "map"))
    except Exception:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def resolve_val_batch(
    batch: int | float,
    *,
    trainer_batch_size: int | float | None = None,
    default: int = 16,
) -> int:
    """Return a positive integer batch size for Ultralytics val()."""
    if isinstance(batch, int) and batch > 0:
        return batch
    if isinstance(trainer_batch_size, int) and trainer_batch_size > 0:
        return trainer_batch_size
    if isinstance(trainer_batch_size, float) and trainer_batch_size >= 1.0:
        return int(trainer_batch_size)
    return default


def duplicate_best_checkpoint(
    best_path: Path,
    *,
    family: str,
    preprocess: str,
    map50_95: float | None,
    destination_dir: Path,
) -> Path:
    destination_dir = destination_dir.expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    score_text = format_score_for_filename(map50_95) if map50_95 is not None else "unknown"
    family = normalize_yolo26_family(family)
    out_name = f"yolo26{family}_sym_{preprocess}_{score_text}.pt"
    out_path = (destination_dir / out_name).resolve()
    shutil.copy2(best_path, out_path)
    return out_path


def expand_session_inputs(inputs: Sequence[Path]) -> list[Path]:
    sessions: list[Path] = []
    seen: set[Path] = set()

    for raw_path in inputs:
        path = raw_path.expanduser().resolve()
        candidates: list[Path] = []
        if (path / "images").is_dir() and (path / "labels").is_dir():
            candidates.append(path)
        elif path.is_dir():
            candidates.extend(
                image_dir.parent
                for image_dir in sorted(path.glob("session_*/images"))
                if (image_dir.parent / "labels").is_dir()
            )
        else:
            raise FileNotFoundError(f"Session path does not exist: {path}")

        if not candidates:
            raise RuntimeError(
                f"No session with images/ and labels/ found under: {path}"
            )
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate not in seen:
                seen.add(candidate)
                sessions.append(candidate)

    return sessions


def camera_name(relative_path: Path) -> str:
    return relative_path.parts[0] if len(relative_path.parts) > 1 else "root"


def group_key_for(
    split_by: str,
    session_name: str,
    relative_path: Path,
    unique_key: str,
) -> str:
    camera = camera_name(relative_path)
    if split_by == "session-camera":
        return f"{session_name}/{camera}"
    if split_by == "camera":
        return camera
    if split_by == "session":
        return session_name
    return unique_key


def parse_yolo_label(
    label_path: Path,
    class_count: int,
) -> tuple[str, tuple[int, ...], str]:
    """Return state, class counts and normalized canonical text."""
    text = label_path.read_text(encoding="utf-8")
    if not text.strip():
        return "negative", tuple(0 for _ in range(class_count)), ""

    counts = [0 for _ in range(class_count)]
    canonical_rows: list[str] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"{label_path}:{line_number}: expected 5 fields, found {len(parts)}"
            )
        try:
            class_id = int(parts[0])
            x_center, y_center, width, height = (
                float(value) for value in parts[1:]
            )
        except ValueError as error:
            raise ValueError(
                f"{label_path}:{line_number}: non-numeric YOLO row"
            ) from error

        values = (x_center, y_center, width, height)
        if not 0 <= class_id < class_count:
            raise ValueError(
                f"{label_path}:{line_number}: class {class_id} outside 0..{class_count - 1}"
            )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{label_path}:{line_number}: non-finite coordinate")
        if not (
            0.0 <= x_center <= 1.0
            and 0.0 <= y_center <= 1.0
            and 0.0 < width <= 1.0
            and 0.0 < height <= 1.0
        ):
            raise ValueError(
                f"{label_path}:{line_number}: coordinates must be normalized to [0,1] "
                "with positive width and height"
            )
        if (
            x_center - width / 2 < -1e-3
            or y_center - height / 2 < -1e-3
            or x_center + width / 2 > 1.0 + 1e-3
            or y_center + height / 2 > 1.0 + 1e-3
        ):
            raise ValueError(
                f"{label_path}:{line_number}: box extends materially outside the image"
            )

        counts[class_id] += 1
        canonical_rows.append(
            f"{class_id} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}"
        )

    if not canonical_rows:
        raise ValueError(
            f"{label_path}: non-empty label file contains no valid annotation rows"
        )
    return "positive", tuple(counts), "\n".join(canonical_rows) + "\n"


def discover_samples(
    sessions: Sequence[Path],
    split_by: str,
    class_count: int,
    require_complete: bool,
    skip_invalid_labels: bool,
) -> tuple[list[Sample], dict[Path, str], Counter[str]]:
    samples: list[Sample] = []
    canonical_labels: dict[Path, str] = {}
    counters: Counter[str] = Counter()

    for session_index, session_dir in enumerate(sessions):
        images_dir = session_dir / "images"
        labels_dir = session_dir / "labels"
        session_name = session_dir.name or f"session_{session_index:03d}"
        image_paths = sorted(
            path
            for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not image_paths:
            print(f"[WARNING] No images found in {images_dir}")
            continue

        for image_path in image_paths:
            relative_path = image_path.relative_to(images_dir)
            label_path = labels_dir / relative_path.with_suffix(".txt")
            counters["images_discovered"] += 1
            if not label_path.exists():
                counters["unannotated_skipped"] += 1
                if require_complete:
                    raise RuntimeError(
                        f"Unannotated image found while --require-complete is active: {image_path}"
                    )
                continue

            try:
                state, counts, canonical = parse_yolo_label(
                    label_path, class_count
                )
            except Exception as error:
                counters["invalid_labels"] += 1
                if skip_invalid_labels:
                    print(f"[SKIP INVALID] {error}")
                    continue
                raise

            unique_key = hashlib.sha1(
                str(image_path.resolve()).encode("utf-8")
            ).hexdigest()[:16]
            samples.append(
                Sample(
                    session_dir=session_dir,
                    session_name=session_name,
                    image_path=image_path.resolve(),
                    label_path=label_path.resolve(),
                    relative_image_path=relative_path,
                    state=state,
                    class_counts=counts,
                    group_key=group_key_for(
                        split_by, session_name, relative_path, unique_key
                    ),
                )
            )
            canonical_labels[label_path.resolve()] = canonical
            counters[state] += 1
            counters["objects"] += sum(counts)

    if not samples:
        raise RuntimeError("No reviewed positive or negative samples were found")
    return samples, canonical_labels, counters


# =============================================================================
# Group-aware split search
# =============================================================================


def validate_ratios(train: float, val: float, test: float) -> tuple[float, float, float]:
    values = (train, val, test)
    if any(value <= 0.0 for value in values):
        raise ValueError("Train, validation and test ratios must all be positive")
    total = sum(values)
    return tuple(value / total for value in values)  # type: ignore[return-value]


def aggregate_group_stats(samples: Sequence[Sample], class_count: int) -> dict[str, GroupStats]:
    grouped: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.group_key].append(sample)

    result: dict[str, GroupStats] = {}
    for key, group_samples in grouped.items():
        counts = [0 for _ in range(class_count)]
        positive = 0
        negative = 0
        for sample in group_samples:
            positive += int(sample.state == "positive")
            negative += int(sample.state == "negative")
            for class_id, value in enumerate(sample.class_counts):
                counts[class_id] += value
        result[key] = GroupStats(
            key=key,
            image_count=len(group_samples),
            positive_count=positive,
            negative_count=negative,
            class_counts=tuple(counts),
        )
    return result


def partition_sizes(group_count: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    if group_count < 3:
        raise ValueError("At least three groups are required for grouped train/val/test splitting")

    val_count = max(1, int(round(group_count * ratios[1])))
    test_count = max(1, int(round(group_count * ratios[2])))
    train_count = group_count - val_count - test_count
    while train_count < 1:
        if val_count >= test_count and val_count > 1:
            val_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            raise ValueError("Could not allocate at least one group to every split")
        train_count = group_count - val_count - test_count
    return train_count, val_count, test_count


def split_coverage(
    split_groups: dict[str, set[str]],
    group_stats: dict[str, GroupStats],
    class_count: int,
) -> dict[str, GroupStats]:
    """Aggregate image/state/class coverage for every proposed split."""
    coverage: dict[str, GroupStats] = {}
    for split in SPLITS:
        selected = [group_stats[key] for key in split_groups[split]]
        coverage[split] = GroupStats(
            key=split,
            image_count=sum(item.image_count for item in selected),
            positive_count=sum(item.positive_count for item in selected),
            negative_count=sum(item.negative_count for item in selected),
            class_counts=tuple(
                sum(item.class_counts[class_id] for item in selected)
                for class_id in range(class_count)
            ),
        )
    return coverage


def split_constraint_violations(
    split_groups: dict[str, set[str]],
    group_stats: dict[str, GroupStats],
    class_count: int,
) -> list[str]:
    """Return hard split errors.

    Every split must contain at least one positive image and at least one
    instance of every class that exists globally. An empty TXT is a legitimate
    reviewed negative, but a validation/test partition made only of empty TXTs
    cannot produce detector metrics and is therefore rejected outright.
    """
    global_classes = [
        sum(item.class_counts[class_id] for item in group_stats.values())
        for class_id in range(class_count)
    ]
    coverage = split_coverage(split_groups, group_stats, class_count)
    violations: list[str] = []
    for split in SPLITS:
        stats = coverage[split]
        if stats.image_count <= 0:
            violations.append(f"{split}: no images")
        if stats.positive_count <= 0:
            violations.append(f"{split}: no positive images")
        for class_id, global_count in enumerate(global_classes):
            if global_count > 0 and stats.class_counts[class_id] <= 0:
                violations.append(f"{split}: missing class {class_id}")
    return violations


def validate_split_feasibility(
    group_stats: dict[str, GroupStats],
    class_names: Sequence[str],
) -> None:
    """Fail early when the requested grouped coverage is mathematically impossible."""
    positive_groups = [
        stats.key for stats in group_stats.values() if stats.positive_count > 0
    ]
    errors: list[str] = []
    if len(positive_groups) < len(SPLITS):
        errors.append(
            f"only {len(positive_groups)} group(s) contain positive images; "
            f"at least {len(SPLITS)} are needed for positive train/val/test splits"
        )

    for class_id, class_name in enumerate(class_names):
        global_count = sum(
            stats.class_counts[class_id] for stats in group_stats.values()
        )
        supporting_groups = [
            stats.key
            for stats in group_stats.values()
            if stats.class_counts[class_id] > 0
        ]
        if global_count <= 0:
            errors.append(f"class {class_id} ({class_name}) has no annotations at all")
        elif len(supporting_groups) < len(SPLITS):
            errors.append(
                f"class {class_id} ({class_name}) occurs in only "
                f"{len(supporting_groups)} group(s): {supporting_groups}; "
                "it cannot appear in train, val and test while preserving this grouping"
            )

    if errors:
        detail = "\n  - ".join(errors)
        raise ValueError(
            "The requested leakage-resistant grouped split cannot provide usable "
            f"train/val/test class coverage:\n  - {detail}\n"
            "Collect/annotate more camera-session groups, choose a finer grouping "
            "such as --split-by session-camera, or use --split-by random only for "
            "a provisional experiment (it can leak adjacent video views)."
        )


def split_score(
    split_groups: dict[str, set[str]],
    group_stats: dict[str, GroupStats],
    ratios: tuple[float, float, float],
    class_count: int,
) -> float:
    """Score only partitions that already satisfy hard coverage constraints."""
    global_images = sum(item.image_count for item in group_stats.values())
    global_positive = sum(item.positive_count for item in group_stats.values())
    global_negative = sum(item.negative_count for item in group_stats.values())
    global_classes = [
        sum(item.class_counts[class_id] for item in group_stats.values())
        for class_id in range(class_count)
    ]
    coverage = split_coverage(split_groups, group_stats, class_count)

    score = 0.0
    for split_index, split in enumerate(SPLITS):
        stats = coverage[split]
        target = ratios[split_index]
        score += 4.0 * abs(stats.image_count / max(1, global_images) - target)
        if global_positive:
            score += 2.0 * abs(stats.positive_count / global_positive - target)
        if global_negative:
            score += 0.7 * abs(stats.negative_count / global_negative - target)
        for class_id, global_count in enumerate(global_classes):
            if global_count > 0:
                score += 3.0 * abs(
                    stats.class_counts[class_id] / global_count - target
                )
    return score


def candidate_group_partitions(
    group_keys: Sequence[str],
    train_count: int,
    val_count: int,
    test_count: int,
    seed: int,
    attempts: int,
) -> Iterable[dict[str, set[str]]]:
    """Enumerate small group sets exactly; sample larger sets deterministically."""
    keys = tuple(group_keys)
    # Exact search makes common 3-12 camera/session cases deterministic and
    # guarantees that a feasible partition is not missed by unlucky shuffling.
    if len(keys) <= 12:
        for val_tuple in combinations(keys, val_count):
            val_set = set(val_tuple)
            remaining = tuple(key for key in keys if key not in val_set)
            for test_tuple in combinations(remaining, test_count):
                test_set = set(test_tuple)
                train_set = set(remaining) - test_set
                if len(train_set) != train_count:
                    continue
                yield {
                    "train": train_set,
                    "val": val_set,
                    "test": test_set,
                }
        return

    rng = random.Random(seed)
    for _ in range(max(1, attempts)):
        order = list(keys)
        rng.shuffle(order)
        yield {
            "train": set(order[:train_count]),
            "val": set(order[train_count : train_count + val_count]),
            "test": set(
                order[
                    train_count + val_count :
                    train_count + val_count + test_count
                ]
            ),
        }


def search_group_partition(
    group_stats: dict[str, GroupStats],
    ratios: tuple[float, float, float],
    class_names: Sequence[str],
    seed: int,
    attempts: int,
) -> tuple[dict[str, set[str]], float]:
    validate_split_feasibility(group_stats, class_names)
    group_keys = sorted(group_stats)
    train_count, val_count, test_count = partition_sizes(len(group_keys), ratios)

    best_score = float("inf")
    best_groups: Optional[dict[str, set[str]]] = None
    rejected = 0
    for candidate in candidate_group_partitions(
        group_keys,
        train_count,
        val_count,
        test_count,
        seed,
        attempts,
    ):
        if split_constraint_violations(candidate, group_stats, len(class_names)):
            rejected += 1
            continue
        score = split_score(candidate, group_stats, ratios, len(class_names))
        if score < best_score:
            best_score = score
            best_groups = candidate

    if best_groups is None:
        raise RuntimeError(
            "No grouped partition satisfied the hard requirement that train, val "
            "and test each contain positive images and every annotated class. "
            f"Rejected {rejected} candidate partition(s). The per-group class "
            "distribution may be jointly incompatible even though each class "
            "appears in at least three groups. Add another session/camera group or "
            "use a finer grouping."
        )
    return best_groups, best_score


def grouped_split(
    samples: Sequence[Sample],
    ratios: tuple[float, float, float],
    class_names: Sequence[str],
    seed: int,
    attempts: int,
) -> tuple[dict[Path, str], dict[str, set[str]], float]:
    group_stats = aggregate_group_stats(samples, len(class_names))
    best_groups, best_score = search_group_partition(
        group_stats=group_stats,
        ratios=ratios,
        class_names=class_names,
        seed=seed,
        attempts=attempts,
    )
    group_to_split = {
        group: split
        for split, groups in best_groups.items()
        for group in groups
    }
    assignment = {
        sample.image_path: group_to_split[sample.group_key]
        for sample in samples
    }
    return assignment, best_groups, best_score

def random_sample_split(
    samples: Sequence[Sample],
    ratios: tuple[float, float, float],
    class_names: Sequence[str],
    seed: int,
    attempts: int,
) -> tuple[dict[Path, str], dict[str, set[str]], float]:
    """Class-aware image-level fallback.

    Every image becomes its own group, so this preserves class coverage but does
    not protect against adjacent-frame leakage. Use only for provisional runs.
    """
    key_to_sample: dict[str, Sample] = {}
    group_stats: dict[str, GroupStats] = {}
    for index, sample in enumerate(samples):
        key = f"sample_{index:08d}"
        key_to_sample[key] = sample
        group_stats[key] = GroupStats(
            key=key,
            image_count=1,
            positive_count=int(sample.state == "positive"),
            negative_count=int(sample.state == "negative"),
            class_counts=sample.class_counts,
        )

    best_groups, best_score = search_group_partition(
        group_stats=group_stats,
        ratios=ratios,
        class_names=class_names,
        seed=seed,
        attempts=attempts,
    )
    assignment: dict[Path, str] = {}
    for split, keys in best_groups.items():
        for key in keys:
            assignment[key_to_sample[key].image_path] = split
    return assignment, best_groups, best_score


# =============================================================================
# Preprocessing and derived-dataset writing
# =============================================================================


def preprocess_image(
    image: np.ndarray,
    mode: str,
    clip_limit: float,
    grid_size: int,
    output_channels: int,
) -> np.ndarray:
    """Apply the exact preprocessing that must also be used at inference."""
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty image")

    if mode == "none":
        if output_channels == 1:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=float(clip_limit),
            tileGridSize=(int(grid_size), int(grid_size)),
        )
        gray = clahe.apply(gray)
    elif mode != "grayscale":
        raise ValueError(f"Unsupported preprocessing mode: {mode}")

    if output_channels == 1:
        return gray
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def safe_output_stem(sample: Sample) -> str:
    digest = hashlib.sha1(
        str(sample.image_path).encode("utf-8")
    ).hexdigest()[:10]
    relative_stem = "__".join(sample.relative_image_path.with_suffix("").parts)
    session = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in sample.session_name
    )
    base = f"{session}__{relative_stem}__{digest}"
    return base[-220:]


def clear_prepared_dataset(prepared_dir: Path) -> None:
    for directory_name in ("images", "labels"):
        target = prepared_dir / directory_name
        if target.exists():
            shutil.rmtree(target)
    for file_name in (
        "data.yaml",
        "manifest.csv",
        "split_summary.json",
        "preprocessing.json",
    ):
        target = prepared_dir / file_name
        if target.exists():
            target.unlink()


def write_data_yaml(
    prepared_dir: Path,
    class_names: Sequence[str],
    output_channels: int,
) -> Path:
    yaml_path = prepared_dir / "data.yaml"
    lines = [
        f"path: {json.dumps(str(prepared_dir.resolve()))}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
    ]
    if output_channels == 1:
        lines.append("channels: 1")
    lines.extend((f"nc: {len(class_names)}", "names:"))
    lines.extend(
        f"  {class_id}: {json.dumps(name)}"
        for class_id, name in enumerate(class_names)
    )
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def prepare_dataset(args: argparse.Namespace) -> Path:
    prepared_dir = args.prepared_dir.expanduser().resolve()
    sessions = expand_session_inputs(args.sessions)
    ratios = validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    samples, canonical_labels, counters = discover_samples(
        sessions=sessions,
        split_by=args.split_by,
        class_count=len(args.classes),
        require_complete=args.require_complete,
        skip_invalid_labels=args.skip_invalid_labels,
    )

    group_count = len({sample.group_key for sample in samples})
    split_groups: dict[str, set[str]] = {split: set() for split in SPLITS}
    split_quality: Optional[float] = None
    if args.split_by == "random" or group_count < 3:
        if args.split_by != "random":
            print(
                f"[WARNING] --split-by {args.split_by} produced only {group_count} "
                "group(s); falling back to image-level random splitting. Add more "
                "sessions/cameras for a leakage-resistant evaluation."
            )
        assignment, split_groups, split_quality = random_sample_split(
            samples=samples,
            ratios=ratios,
            class_names=args.classes,
            seed=args.seed,
            attempts=args.split_search_attempts,
        )
    else:
        assignment, split_groups, split_quality = grouped_split(
            samples=samples,
            ratios=ratios,
            class_names=args.classes,
            seed=args.seed,
            attempts=args.split_search_attempts,
        )

    # Independent post-search assertion. Never start preprocessing/training with
    # a validation split containing only empty label files.
    assignment_groups: dict[str, set[str]] = {split: set() for split in SPLITS}
    if args.split_by == "random" or group_count < 3:
        # random_sample_split returns synthetic per-image group keys; derive
        # coverage directly from the assignment below instead.
        assignment_stats: dict[str, GroupStats] = {}
        for index, sample in enumerate(samples):
            key = f"assigned_{index:08d}"
            assignment_groups[assignment[sample.image_path]].add(key)
            assignment_stats[key] = GroupStats(
                key=key,
                image_count=1,
                positive_count=int(sample.state == "positive"),
                negative_count=int(sample.state == "negative"),
                class_counts=sample.class_counts,
            )
    else:
        assignment_groups = split_groups
        assignment_stats = aggregate_group_stats(samples, len(args.classes))

    violations = split_constraint_violations(
        assignment_groups, assignment_stats, len(args.classes)
    )
    if violations:
        raise RuntimeError(
            "Internal split validation failed before dataset writing:\n  - "
            + "\n  - ".join(violations)
        )

    if prepared_dir.exists() and any(prepared_dir.iterdir()):
        dataset_artifacts_exist = any(
            (prepared_dir / name).exists()
            for name in ("images", "labels", "data.yaml", "manifest.csv")
        )
        if dataset_artifacts_exist and not args.overwrite:
            raise FileExistsError(
                f"Prepared dataset already exists at {prepared_dir}. "
                "Pass --overwrite to rebuild it."
            )
    prepared_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        clear_prepared_dataset(prepared_dir)

    for split in SPLITS:
        (prepared_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (prepared_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_path = prepared_dir / "manifest.csv"
    manifest_fields = [
        "split",
        "state",
        "group_key",
        "session",
        "source_image",
        "source_label",
        "prepared_image",
        "prepared_label",
        "object_count",
        *[f"class_{index}_count" for index in range(len(args.classes))],
    ]

    split_images = Counter()
    split_positive = Counter()
    split_negative = Counter()
    split_objects = Counter()
    split_classes: dict[str, list[int]] = {
        split: [0 for _ in args.classes] for split in SPLITS
    }

    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_handle:
        writer = csv.DictWriter(manifest_handle, fieldnames=manifest_fields)
        writer.writeheader()

        for index, sample in enumerate(samples, start=1):
            split = assignment[sample.image_path]
            output_stem = safe_output_stem(sample)
            image_suffix = ".png" if args.image_format == "png" else ".jpg"
            output_image = prepared_dir / "images" / split / f"{output_stem}{image_suffix}"
            output_label = prepared_dir / "labels" / split / f"{output_stem}.txt"

            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"OpenCV could not read source image: {sample.image_path}")
            processed = preprocess_image(
                image=image,
                mode=args.preprocess,
                clip_limit=args.clahe_clip_limit,
                grid_size=args.clahe_grid_size,
                output_channels=args.output_channels,
            )

            if args.image_format == "jpg":
                ok = cv2.imwrite(
                    str(output_image),
                    processed,
                    [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(args.jpeg_quality, 1, 100))],
                )
            else:
                ok = cv2.imwrite(
                    str(output_image),
                    processed,
                    [cv2.IMWRITE_PNG_COMPRESSION, 3],
                )
            if not ok:
                raise RuntimeError(f"Failed to write processed image: {output_image}")

            output_label.write_text(
                canonical_labels[sample.label_path], encoding="utf-8"
            )

            split_images[split] += 1
            split_positive[split] += int(sample.state == "positive")
            split_negative[split] += int(sample.state == "negative")
            split_objects[split] += sample.object_count
            for class_id, value in enumerate(sample.class_counts):
                split_classes[split][class_id] += value

            row = {
                "split": split,
                "state": sample.state,
                "group_key": sample.group_key,
                "session": sample.session_name,
                "source_image": str(sample.image_path),
                "source_label": str(sample.label_path),
                "prepared_image": str(output_image),
                "prepared_label": str(output_label),
                "object_count": sample.object_count,
            }
            row.update(
                {
                    f"class_{class_id}_count": value
                    for class_id, value in enumerate(sample.class_counts)
                }
            )
            writer.writerow(row)

            if index % 100 == 0 or index == len(samples):
                print(f"[PREPARE] {index}/{len(samples)} images")

    yaml_path = write_data_yaml(
        prepared_dir, args.classes, args.output_channels
    )
    preprocessing_payload = {
        "preprocess": args.preprocess,
        "clahe_clip_limit": args.clahe_clip_limit,
        "clahe_grid_size": args.clahe_grid_size,
        "output_channels": args.output_channels,
        "image_format": args.image_format,
        "source_sessions": [str(path) for path in sessions],
        "inference_requirement": (
            "Apply identical preprocessing before every inference call."
        ),
    }
    (prepared_dir / "preprocessing.json").write_text(
        json.dumps(preprocessing_payload, indent=2), encoding="utf-8"
    )

    summary = {
        "classes": list(args.classes),
        "source": dict(counters),
        "split_by": args.split_by,
        "ratios": dict(zip(SPLITS, ratios)),
        "group_count": group_count,
        "split_groups": {split: sorted(groups) for split, groups in split_groups.items()},
        "split_search_score": split_quality,
        "splits": {
            split: {
                "images": split_images[split],
                "positive": split_positive[split],
                "negative": split_negative[split],
                "objects": split_objects[split],
                "class_counts": {
                    args.classes[class_id]: split_classes[split][class_id]
                    for class_id in range(len(args.classes))
                },
            }
            for split in SPLITS
        },
    }
    (prepared_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n[DATASET READY]")
    print(f"  root: {prepared_dir}")
    print(f"  yaml: {yaml_path}")
    print(
        f"  reviewed: {len(samples)} | positive: {counters['positive']} | "
        f"negative: {counters['negative']} | objects: {counters['objects']}"
    )
    print(f"  unannotated skipped: {counters['unannotated_skipped']}")
    for split in SPLITS:
        class_text = ", ".join(
            f"{args.classes[class_id]}={split_classes[split][class_id]}"
            for class_id in range(len(args.classes))
        )
        print(
            f"  {split:5s}: images={split_images[split]} "
            f"positive={split_positive[split]} negative={split_negative[split]} "
            f"objects={split_objects[split]} | {class_text}"
        )

    for split in ("val", "test"):
        missing = [
            args.classes[class_id]
            for class_id, count in enumerate(split_classes[split])
            if count == 0
        ]
        if missing:
            print(
                f"[WARNING] {split} has no instances for: {', '.join(missing)}. "
                "Metrics for these classes will be unavailable."
            )
    return yaml_path


# =============================================================================
# Training and test evaluation
# =============================================================================


def train_model(args: argparse.Namespace, yaml_path: Path) -> Path:
    project = (
        args.project.expanduser().resolve()
        if args.project is not None
        else args.prepared_dir.expanduser().resolve() / "runs"
    )
    project.mkdir(parents=True, exist_ok=True)

    print(f"[ULTRALYTICS] version={ultralytics.__version__}")
    print(f"[MODEL] loading {args.model}")
    model = YOLO(args.model)
    print(f"model: {model}")


    train_arguments = {
        "data": str(yaml_path.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "cache": args.cache,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "project": str(project),
        "name": args.name,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "amp": args.amp,
        "plots": True,
        "save": True,
        "val": True,
        # The derived dataset is grayscale. Hue and saturation augmentation are
        # disabled, while a small brightness perturbation remains useful.
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": args.hsv_v,
        "degrees": args.degrees,
        "translate": args.translate,
        "scale": args.scale,
        "shear": args.shear,
        "perspective": args.perspective,
        "fliplr": args.fliplr,
        "flipud": args.flipud,
        "mosaic": args.mosaic,
        "close_mosaic": args.close_mosaic,
        "mixup": args.mixup,
    }
    if args.cls_pw > 0.0:
        train_arguments["cls_pw"] = args.cls_pw

    print("[TRAIN ARGUMENTS]")
    for key, value in train_arguments.items():
        print(f"  {key}={value}")
    model.train(**train_arguments)
    save_dir = Path(model.trainer.save_dir).resolve()
    best_path = save_dir / "weights" / "best.pt"
    last_path = save_dir / "weights" / "last.pt"
    val_batch = resolve_val_batch(
        args.batch,
        trainer_batch_size=getattr(model.trainer, "batch_size", None),
    )
    print(f"[TRAINING COMPLETE] save_dir={save_dir}")
    print(f"[BEST] {best_path}")
    print(f"[LAST] {last_path}")

    map50_95: float | None = None
    if best_path.exists():
        if args.skip_test_evaluation:
            print("[EXPORT] test evaluation disabled; exporting with unknown score")
        else:
            test_image_dir = args.prepared_dir.expanduser().resolve() / "images" / "test"
            test_images = [
                path for path in test_image_dir.glob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ]
            if test_images:
                try:
                    print(
                        f"[TEST] evaluating best checkpoint on {len(test_images)} images "
                        f"(batch={val_batch})"
                    )
                    best_model = YOLO(str(best_path))
                    test_metrics = best_model.val(
                        data=str(yaml_path.resolve()),
                        split="test",
                        imgsz=args.imgsz,
                        batch=val_batch,
                        device=args.device,
                        workers=args.workers,
                        plots=True,
                        project=str(project),
                        name=f"{args.name}_test",
                    )
                    map50_95 = compute_map50_95_from_metrics(test_metrics)
                    if map50_95 is not None:
                        print(f"[TEST] mAP50-95={map50_95:.6f}")
                    print(f"[TEST] mAP50={float(test_metrics.box.map50):.6f}")
                except Exception as error:
                    print(
                        f"[WARNING] Failed to compute test mAP50-95 from best checkpoint: {error}"
                    )
            else:
                print("[TEST] skipped: test images are unavailable")

        try:
            exported = duplicate_best_checkpoint(
                best_path=best_path,
                family=args.model_family,
                preprocess=args.preprocess,
                map50_95=map50_95,
                destination_dir=args.export_dir,
            )
            print(f"[EXPORT] duplicated best checkpoint to {exported}")
        except Exception as error:
            print(f"[WARNING] Failed to duplicate best checkpoint: {error}")

    return best_path


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.prepare_only and args.train_only:
        parser.error("--prepare-only and --train-only are mutually exclusive")
    if not args.train_only and not args.sessions:
        parser.error("--sessions is required unless --train-only is used")
    if args.clahe_clip_limit <= 0.0:
        parser.error("--clahe-clip-limit must be positive")
    if args.clahe_grid_size <= 0:
        parser.error("--clahe-grid-size must be positive")
    if not 0.0 <= args.cls_pw <= 1.0:
        parser.error("--cls-pw must be between 0 and 1")

    family = normalize_yolo26_family(args.model_family)
    args.model_family = family
    repo_root = Path(__file__).resolve().parents[1]
    weights_dir = (repo_root / "common_models" / "80class").resolve()
    #print(f"weights_dir: {weights_dir}")
    #print(f"family: {family}")
    args.model = str(ensure_yolo26_weights(family, weights_dir=weights_dir))
    #print(f"args.model: {args.model}")
    #1/0
    args.export_dir = (
        args.export_dir.expanduser().resolve()
        if args.export_dir is not None
        else (repo_root / "common_models" / "symbols").resolve()
    )
    if args.name == "yolo26n_hat_symbols_clahe":
        args.name = f"yolo26{family}_hat_symbols_{args.preprocess}"

    prepared_dir = args.prepared_dir.expanduser().resolve()
    yaml_path = prepared_dir / "data.yaml"

    if not args.train_only:
        yaml_path = prepare_dataset(args)
    elif not yaml_path.exists():
        raise FileNotFoundError(
            f"--train-only requested but data.yaml does not exist: {yaml_path}"
        )

    if args.prepare_only:
        print("[DONE] Dataset preparation only; training was not started.")
        return

    train_model(args, yaml_path)


if __name__ == "__main__":
    main()
