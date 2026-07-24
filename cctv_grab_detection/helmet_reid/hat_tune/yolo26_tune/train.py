from __future__ import annotations

import argparse
import math
import re
import shutil
from multiprocessing import freeze_support
from pathlib import Path

from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DATA_YAML = (SCRIPT_DIR / "../../../../../datasets/hard_hat/data.yaml").resolve()
WEIGHTS_DIR = REPO_ROOT / "common_models" / "80class"
EXPORT_DIR = REPO_ROOT / "common_models" / "hard_hat"
HELMET_CLASS_ID = 0


def normalize_yolo26_family(raw: str) -> str:
    value = raw.strip().lower()
    if not value:
        raise ValueError("Model family cannot be empty")
    match = re.fullmatch(r"(?:yolo26)?([a-z0-9]+)", value)
    if not match:
        raise ValueError(f"Unsupported model family: {raw!r}")
    return match.group(1)


def ensure_yolo26_weights(family: str, *, weights_dir: Path) -> Path:
    """Ensure `weights_dir/yolo26{family}.pt` exists, downloading via Ultralytics if needed."""
    family = normalize_yolo26_family(family)
    weights_dir = weights_dir.expanduser().resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = (weights_dir / f"yolo26{family}.pt").resolve()
    if target.is_file():
        return target

    from ultralytics.utils.downloads import attempt_download_asset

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
    map50_95: float | None,
    destination_dir: Path,
) -> Path:
    destination_dir = destination_dir.expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    family = normalize_yolo26_family(family)
    score_text = format_score_for_filename(map50_95) if map50_95 is not None else "unknown"
    out_name = f"yolo26{family}_hhat_{score_text}.pt"
    out_path = (destination_dir / out_name).resolve()
    shutil.copy2(best_path, out_path)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO26 on the hard-hat head class and export best weights."
    )
    parser.add_argument(
        "--family",
        default="x",
        help="YOLO26 model family (n/s/m/l/x). Loads yolo26<family>.pt from common_models/80class.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--project",
        type=Path,
        default=SCRIPT_DIR / "runs",
        help="Local Ultralytics project directory.",
    )
    parser.add_argument("--name", default=None, help="Run name. Defaults to yolo26<family>_hhat.")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Skip test-split evaluation and export with unknown score.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    family = normalize_yolo26_family(args.family)
    model_path = ensure_yolo26_weights(family, weights_dir=WEIGHTS_DIR)
    run_name = args.name or f"yolo26{family}_hhat"
    project = args.project.expanduser().resolve()
    project.mkdir(parents=True, exist_ok=True)

    print(f"[MODEL] loading {model_path}")
    model = YOLO(str(model_path))
    model.train(
        data=str(DATA_YAML),
        classes=[HELMET_CLASS_ID],
        single_cls=False,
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
    )

    save_dir = Path(model.trainer.save_dir).resolve()
    best_path = save_dir / "weights" / "best.pt"
    print(f"[TRAINING COMPLETE] save_dir={save_dir}")
    print(f"[BEST] {best_path}")

    map50_95: float | None = None
    if best_path.is_file() and not args.skip_test_evaluation:
        val_batch = resolve_val_batch(
            args.batch,
            trainer_batch_size=getattr(model.trainer, "batch_size", None),
        )
        try:
            print(f"[TEST] evaluating best checkpoint (batch={val_batch})")
            best_model = YOLO(str(best_path))
            test_metrics = best_model.val(
                data=str(DATA_YAML),
                split="test",
                imgsz=args.imgsz,
                batch=val_batch,
                device=args.device,
                workers=args.workers,
                plots=True,
                project=str(project),
                name=f"{run_name}_test",
            )
            map50_95 = compute_map50_95_from_metrics(test_metrics)
            if map50_95 is not None:
                print(f"[TEST] mAP50-95={map50_95:.6f}")
            print(f"[TEST] mAP50={float(test_metrics.box.map50):.6f}")
        except Exception as error:
            print(f"[WARNING] Failed to evaluate best checkpoint on test split: {error}")
    elif args.skip_test_evaluation:
        print("[TEST] skipped by --skip-test-evaluation")

    if best_path.is_file():
        try:
            exported = duplicate_best_checkpoint(
                best_path=best_path,
                family=family,
                map50_95=map50_95,
                destination_dir=EXPORT_DIR,
            )
            print(f"[EXPORT] duplicated best checkpoint to {exported}")
        except Exception as error:
            print(f"[WARNING] Failed to duplicate best checkpoint: {error}")


if __name__ == "__main__":
    freeze_support()
    main()
