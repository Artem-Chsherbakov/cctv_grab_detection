#!/usr/bin/env python3
"""
Train Ultralytics YOLO instance or semantic segmentation on the gold dataset.

Dataset (default)
-----------------
~/datasets/gold_yolo_dataset/
    images/{train,validation|val,test}/...
    labels/{train,validation|val,test}/...

All training artifacts stay under this folder (gold_seg/):
    gold_seg/weights/          pretrained yolo26*-seg.pt / *-sem.pt downloads
    gold_seg/runs/             Ultralytics train / val / test outputs
    gold_seg/data_gold_yolo.yaml   resolved dataset YAML used for training

Examples
--------
# Instance segmentation (default):
python train_gold_seg.py --seg --family n --epochs 150 --batch 16 --device 0

# Semantic segmentation (rasterizes the same YOLO polygon labels):
python train_gold_seg.py --sem --family n --epochs 150 --batch 16 --device 0
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
from multiprocessing import freeze_support
from pathlib import Path

from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path("~/datasets/gold_yolo_dataset").expanduser()
WEIGHTS_DIR = SCRIPT_DIR / "weights"
RUNS_DIR = SCRIPT_DIR / "runs"
DATA_YAML_PATH = SCRIPT_DIR / "data_gold_yolo.yaml"
CLASS_NAME = "gold_nugget"


def normalize_yolo26_family(raw: str) -> str:
    value = raw.strip().lower()
    if not value:
        raise ValueError("Model family cannot be empty")
    match = re.fullmatch(r"(?:yolo26)?([nsmxl])(?:-(?:seg|sem))?", value)
    if not match:
        raise ValueError(
            f"Unsupported model family: {raw!r}. Use one of: n, s, m, l, x."
        )
    return match.group(1)


def model_suffix(model_type: str) -> str:
    if model_type not in {"seg", "sem"}:
        raise ValueError(f"Unsupported segmentation model type: {model_type!r}")
    return model_type


def ultralytics_task(model_type: str) -> str:
    return "segment" if model_type == "seg" else "semantic"


def ensure_yolo26_weights(
    family: str,
    *,
    model_type: str,
    weights_dir: Path,
) -> Path:
    """Ensure yolo26{family}-{seg|sem}.pt exists, downloading if needed."""
    family = normalize_yolo26_family(family)
    suffix = model_suffix(model_type)
    weights_dir = weights_dir.expanduser().resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = (weights_dir / f"yolo26{family}-{suffix}.pt").resolve()
    if target.is_file():
        return target

    from ultralytics.utils.downloads import attempt_download_asset

    downloaded = Path(attempt_download_asset(target.name)).expanduser().resolve()
    if not downloaded.is_file():
        raise FileNotFoundError(
            f"Ultralytics download did not produce a file for: {target.name}"
        )
    if downloaded.resolve() != target:
        shutil.copy2(downloaded, target)
    return target


def resolve_split_dirname(data_root: Path, preferred: str) -> str:
    """
    Prefer Ultralytics-standard names (val) but accept 'validation' on disk.
    """
    images_root = data_root / "images"
    candidates = {
        "train": ("train",),
        "val": ("val", "validation", "valid"),
        "test": ("test",),
    }[preferred]
    for name in candidates:
        if (images_root / name).is_dir():
            return name
    raise FileNotFoundError(
        f"Missing images/{'/'.join(candidates)} under {data_root}"
    )


def count_split_files(data_root: Path, split_dirname: str) -> tuple[int, int]:
    images = list((data_root / "images" / split_dirname).rglob("*"))
    image_count = sum(
        1
        for path in images
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    label_count = sum(
        1
        for path in (data_root / "labels" / split_dirname).rglob("*.txt")
        if path.is_file()
    )
    return image_count, label_count


def write_training_data_yaml(data_root: Path, yaml_path: Path) -> Path:
    data_root = data_root.expanduser().resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    train_dir = resolve_split_dirname(data_root, "train")
    val_dir = resolve_split_dirname(data_root, "val")
    test_dir = resolve_split_dirname(data_root, "test")

    for split_name, dirname in (
        ("train", train_dir),
        ("val", val_dir),
        ("test", test_dir),
    ):
        image_count, label_count = count_split_files(data_root, dirname)
        print(
            f"[DATA] {split_name}: images/{dirname} "
            f"({image_count} images, {label_count} labels)"
        )
        if image_count == 0:
            raise FileNotFoundError(
                f"No images found for {split_name} under "
                f"{data_root / 'images' / dirname}"
            )

    content = (
        f"path: {data_root}\n"
        f"train: images/{train_dir}\n"
        f"val: images/{val_dir}\n"
        f"test: images/{test_dir}\n"
        "names:\n"
        f"  0: {CLASS_NAME}\n"
    )
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(content, encoding="utf-8")
    print(f"[DATA] wrote {yaml_path}")
    return yaml_path


def format_score_for_filename(value: float) -> str:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        return "nan"
    return f"{value:.4f}".replace(".", "p")


def compute_instance_map50_95(metrics: object) -> float | None:
    for attr in ("seg", "mask", "box"):
        block = getattr(metrics, attr, None)
        if block is None:
            continue
        try:
            value = float(getattr(block, "map"))
        except Exception:
            continue
        if math.isfinite(value) and value >= 0:
            return value
    return None


def compute_semantic_miou(metrics: object) -> float | None:
    try:
        value = float(getattr(metrics, "miou"))
    except Exception:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def compute_task_score(metrics: object, model_type: str) -> float | None:
    if model_type == "sem":
        return compute_semantic_miou(metrics)
    return compute_instance_map50_95(metrics)


def resolve_val_batch(
    batch: int | float,
    *,
    trainer_batch_size: int | float | None = None,
    default: int = 16,
) -> int:
    if isinstance(batch, int) and batch > 0:
        return batch
    if isinstance(trainer_batch_size, int) and trainer_batch_size > 0:
        return trainer_batch_size
    if isinstance(trainer_batch_size, float) and trainer_batch_size >= 1.0:
        return int(trainer_batch_size)
    return default


def export_best_checkpoint(
    best_path: Path,
    *,
    family: str,
    model_type: str,
    score: float | None,
    destination_dir: Path,
) -> Path:
    destination_dir = destination_dir.expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    family = normalize_yolo26_family(family)
    suffix = model_suffix(model_type)
    score_text = (
        format_score_for_filename(score) if score is not None else "unknown"
    )
    out_path = destination_dir / f"yolo26{family}-{suffix}_gold_{score_text}.pt"
    shutil.copy2(best_path, out_path)
    return out_path.resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune YOLO26 instance (-seg) or semantic (-sem) segmentation "
            "on gold_nugget YOLO polygons with train / val / test splits."
        )
    )
    model_type_group = parser.add_mutually_exclusive_group()
    model_type_group.add_argument(
        "--seg",
        dest="model_type",
        action="store_const",
        const="seg",
        help="Train YOLO instance segmentation (yolo26<family>-seg.pt; default).",
    )
    model_type_group.add_argument(
        "--sem",
        dest="model_type",
        action="store_const",
        const="sem",
        help="Train YOLO semantic segmentation (yolo26<family>-sem.pt).",
    )
    parser.set_defaults(model_type="seg")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="YOLO dataset root containing images/ and labels/.",
    )
    parser.add_argument(
        "--family",
        default="n",
        help="YOLO26 family: n/s/m/l/x; model suffix is selected by --seg/--sem.",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--project",
        type=Path,
        default=RUNS_DIR,
        help="Ultralytics project directory (default: gold_seg/runs).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Run name. Defaults to yolo26{family}-{seg|sem}_gold.",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=WEIGHTS_DIR,
        help="Where to store/download pretrained seg/sem weights.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=SCRIPT_DIR / "exports",
        help="Where to copy best.pt with a scored filename.",
    )
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Skip final evaluation on the test split.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    data_yaml = write_training_data_yaml(
        args.data_root,
        DATA_YAML_PATH,
    )

    family = normalize_yolo26_family(args.family)
    model_type = model_suffix(args.model_type)
    task = ultralytics_task(model_type)
    model_path = ensure_yolo26_weights(
        family,
        model_type=model_type,
        weights_dir=args.weights_dir,
    )
    run_name = args.name or f"yolo26{family}-{model_type}_gold"
    project = args.project.expanduser().resolve()
    project.mkdir(parents=True, exist_ok=True)

    print(f"[MODE] {model_type} ({task})")
    print(f"[MODEL] loading {model_path}")
    model = YOLO(str(model_path))
    model.train(
        data=str(data_yaml),
        task=task,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        amp=args.amp,
        workers=args.workers,
        cache=args.cache,
        patience=args.patience,
        project=str(project),
        name=run_name,
        exist_ok=True,
    )

    save_dir = Path(model.trainer.save_dir).resolve()
    best_path = save_dir / "weights" / "best.pt"
    last_path = save_dir / "weights" / "last.pt"
    print(f"[TRAINING COMPLETE] save_dir={save_dir}")
    print(f"[BEST] {best_path}")
    print(f"[LAST] {last_path}")

    score: float | None = None
    if best_path.is_file() and not args.skip_test_evaluation:
        val_batch = resolve_val_batch(
            args.batch,
            trainer_batch_size=getattr(model.trainer, "batch_size", None),
        )
        try:
            print(f"[TEST] evaluating best checkpoint (batch={val_batch})")
            best_model = YOLO(str(best_path))
            test_metrics = best_model.val(
                data=str(data_yaml),
                split="test",
                imgsz=args.imgsz,
                batch=val_batch,
                device=args.device,
                workers=args.workers,
                plots=True,
                project=str(project),
                name=f"{run_name}_test",
                exist_ok=True,
            )
            score = compute_task_score(test_metrics, model_type)
            if model_type == "sem":
                if score is not None:
                    print(f"[TEST] semantic mIoU={score:.6f}")
                try:
                    print(
                        "[TEST] semantic pixel accuracy="
                        f"{float(test_metrics.pixel_accuracy):.6f}"
                    )
                except Exception:
                    pass
            else:
                if score is not None:
                    print(f"[TEST] mask mAP50-95={score:.6f}")
                for attr in ("seg", "mask", "box"):
                    block = getattr(test_metrics, attr, None)
                    if block is None:
                        continue
                    try:
                        print(f"[TEST] {attr} mAP50={float(block.map50):.6f}")
                    except Exception:
                        pass
        except Exception as error:
            print(f"[WARNING] Failed to evaluate on test split: {error}")
    elif args.skip_test_evaluation:
        print("[TEST] skipped by --skip-test-evaluation")

    if best_path.is_file():
        try:
            exported = export_best_checkpoint(
                best_path,
                family=family,
                model_type=model_type,
                score=score,
                destination_dir=args.export_dir,
            )
            print(f"[EXPORT] {exported}")
        except Exception as error:
            print(f"[WARNING] Failed to export best checkpoint: {error}")


if __name__ == "__main__":
    freeze_support()
    main()
