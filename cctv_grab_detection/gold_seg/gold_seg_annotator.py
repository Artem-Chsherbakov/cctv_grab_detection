#!/usr/bin/env python3
"""
YOLO segmentation annotator for gold nuggets.

Modes
-----
--semi-auto (default)
    Color-assisted proposal: sample Lab reference colors, propose one mask per
    connected color region, delete with right click, then hand-edit.

--auto
    Load a YOLO instance/semantic seg checkpoint, run --mask-passes predictions
    on the full image (batched by --batch at --imgsz), average the soft masks,
    threshold, and display the result in blue (alpha 0.7) for manual cleanup.

Expected source layout
----------------------
gold_dataset_raw/
    train/
        <clip_id>/frames/frame_000000.jpg
    val/
    test/

--source-root may point at the dataset root (then --split selects
train/val/test) or directly at a split directory such as
datasets/gold_dataset_raw/train/. In either case the session sweeps every
clip folder under that split and keeps one flat queue of images.

Generated YOLO layout
---------------------
gold_yolo_dataset/
    data.yaml
    images/
        train/<clip_id>/frame_000000.jpg
        val/...
        test/...
    labels/
        train/<clip_id>/frame_000000.txt
        val/...
        test/...

Every line of a label file is:
    0 x1 y1 x2 y2 ... xn yn

Coordinates are normalized to [0, 1]. Each line is one gold-nugget instance.

Semi-auto mouse / keys
----------------------
D (hold) + move         Hand-draw under cursor while D is held
X (hold) + move         Erase under cursor while X is held
W then left click      Replace the reference color with a local color sample
W then Shift+left      Add another reference color
Ctrl + left click      Place an ROI polygon vertex (auto masks limited when complete)
Right click            Delete the complete mask enclosing the clicked point
A / R                  Regenerate automatic color masks
S                      Save
N / Space / B          Save and next / previous
Q / Esc                Save and quit

Auto mouse / keys
-----------------
D (hold) + move         Hand-draw under cursor while D is held
E (hold) + move         Erase under cursor while E is held
Right click            Delete the complete mask enclosing the clicked point
R                      Recompute averaged model mask
S                      Save current masks
P / N                  Previous / next image without saving
Q / Esc                Quit without saving

Typical usage
-------------
python gold_seg_annotator.py \\
    --semi-auto \\
    --source-root gold_dataset_raw \\
    --output-root /home/linuxoid/datasets/gold_yolo_dataset \\
    --split train

python gold_seg_annotator.py \\
    --auto \\
    --model runs/yolo26n-seg_gold/weights/best.pt \\
    --imgsz 640 \\
    --batch 16 \\
    --source-root gold_dataset_raw/train \\
    --output-root /home/linuxoid/datasets/gold_yolo_dataset
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


WINDOW_NAME = "Gold Nugget YOLO-Seg Annotator"
CLASS_ID = 0
CLASS_NAME = "gold_nugget"
SPLIT_NAMES = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
AUTO_MINIMUM_AREA_PX = 12
WORKSPACE_STATE_VERSION = 1
BOOTSTRAP_COLOR_GROUPS = 5
BOOTSTRAP_MASK_PIXELS = 256
DEFAULT_MASK_PASSES = 200
DEFAULT_WORKSPACE_STATE = Path(__file__).resolve().with_name(
    "annotator_workspace.json"
)

# Estimated mask fill (BGR) for the annotation UI. Soft AA edges are avoided:
# every pixel is either original or blended at the mode alpha.
MASK_OVERLAY_COLOR_SEMI = (0, 0, 255)  # vibrant red
MASK_OVERLAY_ALPHA_SEMI = 0.5
MASK_OVERLAY_COLOR_AUTO = (255, 0, 0)  # blue in BGR
MASK_OVERLAY_ALPHA_AUTO = 0.7
# Back-compat aliases used by older call sites / docs.
MASK_OVERLAY_COLOR = MASK_OVERLAY_COLOR_SEMI
MASK_OVERLAY_ALPHA = MASK_OVERLAY_ALPHA_SEMI

# Numbered trackbar names (Qt HighGUI steals letter hotkeys from labels).
TRACKBAR_SPECS_SEMI = (
    ("1 color tol", 28, 100),
    ("2 light slack", 24, 100),
    ("3 min area", max(AUTO_MINIMUM_AREA_PX, 100), 10000),
    ("4 open rad", 1, 10),
    ("5 close rad", 2, 15),
    ("6 ws peak", 48, 90),
    ("7 roi verts", 6, 12),
    ("8 brush", 6, 40),
)
TRACKBAR_SPECS_AUTO = (
    ("1 brush", 6, 40),
)
TRACKBAR_SPECS = TRACKBAR_SPECS_SEMI


@dataclass(frozen=True)
class OutputPaths:
    image_path: Path
    label_path: Path


@dataclass(frozen=True)
class SourceLayout:
    """Resolved source tree for one annotation session."""

    source_root: Path
    split_root: Path
    split: str


@dataclass(frozen=True)
class AutoParameters:
    color_tolerance: int
    lightness_slack: int
    minimum_area: int
    opening_radius: int
    closing_radius: int
    watershed_peak_percent: int


def normalize_key(key: int) -> int:
    """
    Map OpenCV waitKey codes to lowercase ASCII hotkeys.

    Qt HighGUI often reports letter keys as uppercase A-Z regardless of Shift.
    """
    if key < 0:
        return -1

    # Esc: classic 27, or Qt::Key_Escape (0x01000000).
    if key in (27, 0x01000000):
        return 27

    # Prefer low byte; also scan a couple shifts used by some backends.
    candidates = (
        key if 0 <= key <= 255 else -1,
        key & 0xFF,
        (key >> 8) & 0xFF,
        (key >> 16) & 0xFF,
    )
    for code in candidates:
        if code < 0:
            continue
        if code == 27:
            return 27
        if ord("A") <= code <= ord("Z"):
            return code + 32
        if ord("a") <= code <= ord("z") or code in (9, 13, 32):
            return code
    return key & 0xFF


def print_controls(mode: str = "semi-auto") -> None:
    if mode == "auto":
        print(
            "\nAuto mode:\n"
            "  Hold D + move       hand-draw under cursor\n"
            "  Hold E + move       erase under cursor\n"
            "  Right click         delete the whole enclosing instance mask\n"
            "  R                   recompute averaged model mask (full image)\n"
            "  S                   save current masks\n"
            "  P / N               previous / next without saving\n"
            "  H                   show controls\n"
            "  Q / Esc             quit without saving\n"
            "  Trackbar            brush size only\n"
        )
        return

    print(
        "\nSemi-auto mouse:\n"
        "  Hold D + move       hand-draw under cursor anywhere "
        "(merge if inside/near a mask, else new)\n"
        "  Hold X + move       erase under cursor anywhere "
        "(subtract brush from existing masks)\n"
        "  W then LMB          replace reference color and auto-segment "
        "(auto masks limited to ROI when closed)\n"
        "  W then Shift+LMB    add another reference color and auto-segment\n"
        "  Ctrl + LMB          place ROI polygon vertex "
        "(auto masking limited to ROI when complete)\n"
        "  Right click         delete the whole enclosing instance mask\n"
        "\nSemi-auto keyboard:\n"
        "  A / R               clear and re-apply automatic masks "
        "(ROI-limited when ROI closed)\n"
        "  D                   hold to hand-draw anywhere; release to stop\n"
        "  X                   hold to erase anywhere; release to stop\n"
        "  W                   arm next LMB for color sampling\n"
        "  T                   toggle watershed touching-instance split\n"
        "  P                   clear ROI polygon\n"
        "  O                   clear all masks\n"
        "  E                   clear all masks / save as negative\n"
        "  U                   undo last mask-changing action\n"
        "  S                   save\n"
        "  N / Space           save and next\n"
        "  B                   save and previous\n"
        "  L                   reload saved labels\n"
        "  H                   show controls\n"
        "  Q / Esc             save and quit\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "YOLO segmentation annotator for gold nuggets "
            "(--semi-auto color matching or --auto model averaging)."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--semi-auto",
        dest="mode",
        action="store_const",
        const="semi-auto",
        help="Color-assisted annotation (default).",
    )
    mode.add_argument(
        "--auto",
        dest="mode",
        action="store_const",
        const="auto",
        help=(
            "Load --model, average --mask-passes full-image predictions, "
            "and edit the blue overlay with a reduced control set."
        ),
    )
    parser.set_defaults(mode="semi-auto")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/linuxoid/datasets/gold_dataset_raw/train"),
        help=(
            "Collector root (…/gold_dataset_raw) or a split directory "
            "(…/gold_dataset_raw/train). All clip folders under the chosen "
            "split are swept in one session."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/linuxoid/datasets/gold_yolo_dataset"),
        help=(
            "YOLO segmentation dataset root used both to detect already "
            "labeled images (labels/<split>/…) and to write new annotations."
        ),
    )
    parser.add_argument(
        "--split",
        choices=SPLIT_NAMES,
        default="train",
        help=(
            "Dataset split for YOLO output paths. Ignored when --source-root "
            "already ends with train/val/test (that name is used instead)."
        ),
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help=(
            "Skip the interactive session prompt. Defaults to unlabeled-only "
            "unless --review-all is also set."
        ),
    )
    parser.add_argument(
        "--review-all",
        action="store_true",
        help=(
            "Include already-labeled images in the session queue "
            "(otherwise only unlabeled images are offered)."
        ),
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="Optional zero-based image index.",
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=1400,
    )
    parser.add_argument(
        "--display-height",
        type=int,
        default=900,
    )
    parser.add_argument(
        "--sample-radius",
        type=int,
        default=3,
        help="Radius of the color sample patch around a left click (semi-auto).",
    )
    parser.add_argument(
        "--polygon-epsilon",
        type=float,
        default=0.004,
        help="Contour simplification as a fraction of contour perimeter.",
    )
    parser.add_argument(
        "--roi-vertices",
        type=int,
        default=6,
        help=(
            "Number of Ctrl+LMB points that close the ROI polygon used to "
            "limit automatic masking in --semi-auto. Also exposed as a trackbar."
        ),
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help=(
            "Copy source images into the YOLO dataset. By default, hard links "
            "are attempted first and copying is used as a fallback."
        ),
    )
    parser.add_argument(
        "--workspace-state",
        type=Path,
        default=DEFAULT_WORKSPACE_STATE,
        help=(
            "JSON file that persists ROI points, reference colors, watershed "
            "toggle, and trackbar positions across annotator startups "
            "(semi-auto)."
        ),
    )
    parser.add_argument(
        "--bootstrap-colors-from-labels",
        action="store_true",
        help=(
            "Before opening the UI in --semi-auto, sweep existing YOLO labels "
            "in the current split, sample Lab colors from annotated mask "
            "regions, cluster them into "
            f"{BOOTSTRAP_COLOR_GROUPS} direction groups, average "
            "within each group, and pre-fill the reference color bank."
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Segmentation checkpoint path required by --auto.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Model input size for --auto predictions.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Prediction batch size for --auto mask averaging.",
    )
    parser.add_argument(
        "--mask-passes",
        type=int,
        default=DEFAULT_MASK_PASSES,
        help=(
            f"Number of full-image predictions to average in --auto "
            f"(default {DEFAULT_MASK_PASSES})."
        ),
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Soft-mask threshold after averaging in --auto.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for --auto instance-seg predictions.",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Ultralytics device string for --auto (e.g. 0, cpu).",
    )
    args = parser.parse_args()
    if args.mode == "auto":
        if args.model is None:
            parser.error("--auto requires --model")
        if int(args.batch) < 1:
            parser.error("--batch must be >= 1")
        if int(args.imgsz) < 32:
            parser.error("--imgsz must be >= 32")
        if int(args.mask_passes) < 1:
            parser.error("--mask-passes must be >= 1")
        if args.bootstrap_colors_from_labels:
            parser.error("--bootstrap-colors-from-labels is only for --semi-auto")
    return args


def resolve_source_layout(source_root: Path, split: str) -> SourceLayout:
    """
    Accept either the collector root or a split directory as --source-root.

    Examples
    --------
    source_root=…/gold_dataset_raw, split=train
        -> split_root=…/gold_dataset_raw/train
    source_root=…/gold_dataset_raw/train
        -> split_root=…/gold_dataset_raw/train, split inferred as train
    """
    source_root = source_root.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source path does not exist: {source_root}")

    nested_split = source_root / split
    if nested_split.is_dir():
        return SourceLayout(
            source_root=source_root,
            split_root=nested_split,
            split=split,
        )

    if source_root.name in SPLIT_NAMES:
        inferred = source_root.name
        if inferred != split:
            print(
                f"[INFO] --source-root is a '{inferred}' directory; "
                f"using split={inferred} (CLI --split={split} ignored)."
            )
        return SourceLayout(
            source_root=source_root.parent,
            split_root=source_root,
            split=inferred,
        )

    raise FileNotFoundError(
        f"Source split does not exist: {nested_split}. "
        f"Pass the collector root (…/gold_dataset_raw) with --split {split}, "
        f"or point --source-root at the split directory itself "
        f"(…/gold_dataset_raw/{split})."
    )


def discover_images(split_root: Path) -> list[Path]:
    if not split_root.exists():
        raise FileNotFoundError(f"Source split does not exist: {split_root}")

    images = sorted(
        path
        for path in split_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No images found below {split_root}")
    return images


def clip_key_for(source_path: Path, split_root: Path) -> str:
    relative = source_path.relative_to(split_root)
    if not relative.parts:
        return source_path.parent.name
    return relative.parts[0]


def destination_relative_path(
    source_path: Path,
    split_root: Path,
) -> Path:
    relative = source_path.relative_to(split_root)
    # Collector clip frames live in <clip>/frames/<name>. Remove only the
    # structural "frames" directory while keeping the clip directory.
    parts = [part for part in relative.parts if part != "frames"]
    if not parts:
        parts = [source_path.name]
    return Path(*parts)


def output_paths_for(
    source_path: Path,
    split_root: Path,
    output_root: Path,
    split: str,
) -> OutputPaths:
    relative = destination_relative_path(source_path, split_root)
    image_path = output_root / "images" / split / relative
    label_path = (
        output_root / "labels" / split / relative
    ).with_suffix(".txt")
    return OutputPaths(image_path=image_path, label_path=label_path)


def summarize_clip_folders(
    images: list[Path],
    split_root: Path,
    output_root: Path,
    split: str,
) -> list[tuple[str, int, int]]:
    """Return (clip_id, image_count, labeled_count) sorted by clip id."""
    totals: dict[str, int] = defaultdict(int)
    labeled: dict[str, int] = defaultdict(int)
    for image_path in images:
        clip_id = clip_key_for(image_path, split_root)
        totals[clip_id] += 1
        paths = output_paths_for(image_path, split_root, output_root, split)
        if paths.label_path.exists():
            labeled[clip_id] += 1
    return [
        (clip_id, totals[clip_id], labeled[clip_id])
        for clip_id in sorted(totals)
    ]


def partition_by_label_status(
    images: list[Path],
    split_root: Path,
    output_root: Path,
    split: str,
) -> tuple[list[Path], list[Path]]:
    """Split source images into (unlabeled, labeled) using YOLO label files."""
    unlabeled: list[Path] = []
    labeled: list[Path] = []
    for image_path in images:
        paths = output_paths_for(image_path, split_root, output_root, split)
        if paths.label_path.exists():
            labeled.append(image_path)
        else:
            unlabeled.append(image_path)
    return unlabeled, labeled


def confirm_annotation_session(
    images: list[Path],
    layout: SourceLayout,
    output_root: Path,
    *,
    skip_confirm: bool,
    review_all: bool,
) -> list[Path]:
    """
    Inspect existing YOLO labels under output_root and return the image queue.

    By default only unlabeled images are offered. Pass review_all / answer 'a'
    to keep already-labeled frames in the session.
    """
    rows = summarize_clip_folders(
        images,
        layout.split_root,
        output_root,
        layout.split,
    )
    unlabeled, labeled = partition_by_label_status(
        images,
        layout.split_root,
        output_root,
        layout.split,
    )
    labeled_total = len(labeled)
    remaining_total = len(unlabeled)
    print(
        f"\n[SESSION] split={layout.split} | "
        f"source={layout.split_root} | "
        f"labels={output_root / 'labels' / layout.split} | "
        f"clips={len(rows)} | images={len(images)} | "
        f"already_labeled={labeled_total} | remaining={remaining_total}"
    )
    for clip_id, count, labeled_count in rows:
        print(
            f"  - {clip_id}: {count} images "
            f"({labeled_count} labeled, {count - labeled_count} remaining)"
        )
    print(
        f"[SESSION] YOLO outputs -> {output_root / 'images' / layout.split}/"
        f"<clip_id>/… and labels/{layout.split}/<clip_id>/…"
    )

    if remaining_total == 0 and not review_all:
        print(
            "[SESSION] Every source image already has a label under "
            f"{output_root / 'labels' / layout.split}. "
            "Re-run with --review-all to edit existing annotations."
        )
        if skip_confirm:
            raise SystemExit("[SESSION] Nothing unlabeled to annotate.")
        try:
            answer = input(
                "\nAll images are labeled. Review all labeled images anyway? "
                "[y/N] "
            ).strip().lower()
        except EOFError:
            answer = "n"
        if answer not in ("y", "yes", "a", "all"):
            raise SystemExit("[SESSION] Aborted — nothing unlabeled to annotate.")
        print(f"[SESSION] Queueing all {len(images)} image(s) for review.")
        return list(images)

    if skip_confirm:
        if review_all:
            print(
                f"[SESSION] Non-interactive: reviewing all {len(images)} "
                f"image(s) ({remaining_total} unlabeled)."
            )
            return list(images)
        print(
            f"[SESSION] Non-interactive: queueing {remaining_total} "
            f"unlabeled image(s); skipping {labeled_total} already labeled."
        )
        return list(unlabeled)

    if review_all:
        try:
            answer = input(
                f"\nReview all {len(images)} images "
                f"({remaining_total} unlabeled, {labeled_total} labeled)? "
                "[Y/n] "
            ).strip().lower()
        except EOFError:
            answer = "y"
        if answer in ("n", "no", "q", "quit"):
            raise SystemExit("[SESSION] Aborted by user.")
        print(f"[SESSION] Queueing all {len(images)} image(s).")
        return list(images)

    prompt = (
        f"\nFound {labeled_total} already labeled and {remaining_total} "
        f"without labels under {output_root}.\n"
        f"  [U] annotate unlabeled only ({remaining_total})  [default]\n"
        f"  [A] annotate/review all images ({len(images)})\n"
        f"  [Q] quit\n"
        "Choice [U/a/q]: "
    )
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        answer = "u"

    if answer in ("", "u", "unlabeled", "y", "yes"):
        print(
            f"[SESSION] Queueing {remaining_total} unlabeled image(s); "
            f"skipping {labeled_total} already labeled."
        )
        return list(unlabeled)
    if answer in ("a", "all"):
        print(f"[SESSION] Queueing all {len(images)} image(s).")
        return list(images)
    raise SystemExit("[SESSION] Aborted by user.")


def write_data_yaml(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    data_yaml = output_root / "data.yaml"
    content = (
        f"path: {output_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"  0: {CLASS_NAME}\n"
    )
    if not data_yaml.exists() or data_yaml.read_text(encoding="utf-8") != content:
        data_yaml.write_text(content, encoding="utf-8")


def materialize_image(
    source_path: Path,
    destination_path: Path,
    force_copy: bool,
) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if destination_path.exists():
        return

    if force_copy:
        shutil.copy2(source_path, destination_path)
        return

    try:
        os.link(source_path, destination_path)
    except OSError:
        shutil.copy2(source_path, destination_path)


def load_yolo_masks(
    label_path: Path,
    image_width: int,
    image_height: int,
) -> list[np.ndarray]:
    if not label_path.exists():
        return []

    masks: list[np.ndarray] = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        fields = line.strip().split()
        if not fields:
            continue
        if len(fields) < 7 or (len(fields) - 1) % 2 != 0:
            print(
                f"[WARN] Invalid polygon in {label_path}, line {line_number}"
            )
            continue

        try:
            class_id = int(float(fields[0]))
            coordinates = [float(value) for value in fields[1:]]
        except ValueError:
            print(
                f"[WARN] Non-numeric label in {label_path}, line {line_number}"
            )
            continue

        if class_id != CLASS_ID:
            continue

        points = []
        for index in range(0, len(coordinates), 2):
            x = int(round(np.clip(coordinates[index], 0.0, 1.0) * image_width))
            y = int(
                round(np.clip(coordinates[index + 1], 0.0, 1.0) * image_height)
            )
            points.append(
                (
                    int(np.clip(x, 0, max(0, image_width - 1))),
                    int(np.clip(y, 0, max(0, image_height - 1))),
                )
            )

        contour = np.asarray(points, dtype=np.int32)
        if len(contour) >= 3 and abs(cv2.contourArea(contour)) >= 1.0:
            masks.append(contour)

    return masks


def simplify_contour(
    contour: np.ndarray,
    epsilon_fraction: float,
) -> Optional[np.ndarray]:
    contour_cv = contour.reshape(-1, 1, 2).astype(np.int32)
    perimeter = cv2.arcLength(contour_cv, True)
    epsilon = max(0.5, float(epsilon_fraction) * perimeter)
    simplified = cv2.approxPolyDP(contour_cv, epsilon, True).reshape(-1, 2)

    if len(simplified) < 3 or abs(cv2.contourArea(simplified)) < 1.0:
        return None
    return simplified


def save_yolo_masks(
    label_path: Path,
    masks: list[np.ndarray],
    image_width: int,
    image_height: int,
    epsilon_fraction: float,
) -> int:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    saved_count = 0

    for contour in masks:
        simplified = simplify_contour(contour, epsilon_fraction)
        if simplified is None:
            continue

        normalized_values: list[str] = []
        for x, y in simplified:
            x_norm = float(np.clip(x / max(image_width, 1), 0.0, 1.0))
            y_norm = float(np.clip(y / max(image_height, 1), 0.0, 1.0))
            normalized_values.extend((f"{x_norm:.6f}", f"{y_norm:.6f}"))

        if len(normalized_values) >= 6:
            lines.append(f"{CLASS_ID} " + " ".join(normalized_values))
            saved_count += 1

    temporary_path = label_path.with_suffix(".txt.tmp")
    temporary_path.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )
    temporary_path.replace(label_path)
    return saved_count


def copy_masks(masks: list[np.ndarray]) -> list[np.ndarray]:
    return [mask.copy() for mask in masks]


def contour_centroid(contour: np.ndarray) -> tuple[float, float]:
    contour_cv = contour.reshape(-1, 1, 2)
    moments = cv2.moments(contour_cv)
    if abs(moments["m00"]) > 1e-6:
        return (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )
    points = contour.reshape(-1, 2)
    return float(points[0, 0]), float(points[0, 1])


def masks_inside_polygon(
    masks: list[np.ndarray],
    polygon_points: list[tuple[int, int]],
) -> list[np.ndarray]:
    if len(polygon_points) < 3:
        return list(masks)

    polygon = np.asarray(polygon_points, dtype=np.float32).reshape(-1, 1, 2)
    kept: list[np.ndarray] = []
    for mask in masks:
        center_x, center_y = contour_centroid(mask)
        if cv2.pointPolygonTest(polygon, (center_x, center_y), False) >= 0.0:
            kept.append(mask)
    return kept


def sample_lab_reference(
    lab_image: np.ndarray,
    x: int,
    y: int,
    radius: int,
) -> np.ndarray:
    height, width = lab_image.shape[:2]
    x1 = max(0, x - radius)
    y1 = max(0, y - radius)
    x2 = min(width, x + radius + 1)
    y2 = min(height, y + radius + 1)

    patch = lab_image[y1:y2, x1:x2].reshape(-1, 3)
    if len(patch) == 0:
        return lab_image[y, x].astype(np.float32)

    # Median is robust when the selected patch contains one highlight or a
    # small amount of light background.
    return np.median(patch.astype(np.float32), axis=0)


def lab_median_from_mask(
    lab_image: np.ndarray,
    contour: np.ndarray,
    max_pixels: int = BOOTSTRAP_MASK_PIXELS,
) -> Optional[np.ndarray]:
    """Median Lab color of pixels inside a mask contour (subsampled)."""
    height, width = lab_image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(
        mask,
        [contour.reshape(-1, 1, 2)],
        255,
        lineType=cv2.LINE_8,
    )
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None

    if len(xs) > max_pixels:
        pick = np.linspace(0, len(xs) - 1, max_pixels, dtype=np.int32)
        ys = ys[pick]
        xs = xs[pick]

    pixels = lab_image[ys, xs].astype(np.float32)
    return np.median(pixels, axis=0)


def _kmeans_labels(
    features: np.ndarray,
    cluster_count: int,
) -> np.ndarray:
    """Return per-row cluster ids from OpenCV k-means."""
    sample_count = len(features)
    cluster_count = int(np.clip(cluster_count, 1, sample_count))
    if cluster_count == 1:
        return np.zeros(sample_count, dtype=np.int32)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2,
    )
    _, labels, _ = cv2.kmeans(
        features.astype(np.float32),
        cluster_count,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS,
    )
    return labels.reshape(-1)


def cluster_lab_references_by_direction(
    samples: np.ndarray,
    group_count: int = BOOTSTRAP_COLOR_GROUPS,
) -> list[np.ndarray]:
    """
    Group Lab samples by similar chroma direction, average within each group.

    Directions are computed in the a/b plane relative to the global chroma
    median so that lightness differences do not dominate grouping.
    """
    samples = np.asarray(samples, dtype=np.float32)
    if len(samples) == 0:
        return []

    group_count = max(1, min(int(group_count), len(samples)))
    if len(samples) <= group_count:
        return [sample.copy() for sample in samples]

    chroma_center = np.median(samples[:, 1:3], axis=0)
    chroma_offsets = samples[:, 1:3] - chroma_center
    chroma_norms = np.linalg.norm(chroma_offsets, axis=1)

    if np.count_nonzero(chroma_norms > 1.0) >= group_count:
        directions = chroma_offsets / np.maximum(chroma_norms[:, None], 1.0)
        labels = _kmeans_labels(directions.astype(np.float32), group_count)
    else:
        labels = _kmeans_labels(samples, group_count)

    references: list[np.ndarray] = []
    for group_index in range(group_count):
        members = samples[labels == group_index]
        if len(members) == 0:
            continue
        references.append(np.median(members, axis=0))

    if not references:
        return [sample.copy() for sample in samples[:group_count]]

    references.sort(key=lambda reference: (reference[0], reference[1], reference[2]))
    return references


def bootstrap_reference_colors_from_labels(
    images: list[Path],
    layout: SourceLayout,
    output_root: Path,
    *,
    group_count: int = BOOTSTRAP_COLOR_GROUPS,
    max_pixels: int = BOOTSTRAP_MASK_PIXELS,
) -> list[np.ndarray]:
    """
    Sweep labeled images in the current split and build reference colors.

    One Lab sample is taken per annotated instance (mask polygon). Samples are
    grouped into ``group_count`` direction clusters and reduced to per-group
    medians for the reference bank.
    """
    labeled_images = [
        image_path
        for image_path in images
        if output_paths_for(
            image_path,
            layout.split_root,
            output_root,
            layout.split,
        ).label_path.exists()
    ]
    if not labeled_images:
        print(
            "[BOOTSTRAP] No labeled images found in the current split; "
            "reference bank unchanged."
        )
        return []

    print(
        f"[BOOTSTRAP] Sweeping {len(labeled_images)} labeled image(s) "
        f"for mask colors…"
    )

    samples: list[np.ndarray] = []
    instances = 0
    for image_index, image_path in enumerate(labeled_images, start=1):
        paths = output_paths_for(
            image_path,
            layout.split_root,
            output_root,
            layout.split,
        )
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[BOOTSTRAP] Could not read {image_path}")
            continue

        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        masks = load_yolo_masks(
            paths.label_path,
            image_width=image.shape[1],
            image_height=image.shape[0],
        )
        for contour in masks:
            color = lab_median_from_mask(
                lab_image,
                contour,
                max_pixels=max_pixels,
            )
            if color is None:
                continue
            samples.append(color)
            instances += 1

        if image_index % 25 == 0 or image_index == len(labeled_images):
            print(
                f"[BOOTSTRAP] Progress {image_index}/{len(labeled_images)} | "
                f"instances={instances}"
            )

    if not samples:
        print(
            "[BOOTSTRAP] No mask colors collected; reference bank unchanged."
        )
        return []

    sample_array = np.asarray(samples, dtype=np.float32)
    references = cluster_lab_references_by_direction(
        sample_array,
        group_count=group_count,
    )
    print(
        f"[BOOTSTRAP] Collected {len(samples)} instance color(s) from "
        f"{len(labeled_images)} image(s); "
        f"built {len(references)} reference(s):"
    )
    for index, reference in enumerate(references, start=1):
        print(f"  {index}. Lab={reference.round(1).tolist()}")
    return references


def kernel_from_radius(radius: int) -> Optional[np.ndarray]:
    if radius <= 0:
        return None
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def contours_from_binary_components(
    binary_mask: np.ndarray,
    minimum_area: int,
) -> list[np.ndarray]:
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    accepted: list[np.ndarray] = []
    for contour in contours:
        contour = contour.reshape(-1, 2)
        if (
            len(contour) >= 3
            and abs(cv2.contourArea(contour)) >= minimum_area
        ):
            accepted.append(contour.astype(np.int32))
    return accepted


def split_components_with_watershed(
    image: np.ndarray,
    binary_mask: np.ndarray,
    minimum_area: int,
    peak_percent: int,
) -> list[np.ndarray]:
    """
    Split touching connected components using distance-transform watershed.

    This is deliberately conservative: if a component does not contain at
    least two reliable interior peaks, it remains a single instance.
    """
    component_count, component_labels, stats, _ = (
        cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    )

    output_contours: list[np.ndarray] = []
    image_height, image_width = image.shape[:2]

    for component_id in range(1, component_count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < minimum_area:
            continue

        x = int(stats[component_id, cv2.CC_STAT_LEFT])
        y = int(stats[component_id, cv2.CC_STAT_TOP])
        width = int(stats[component_id, cv2.CC_STAT_WIDTH])
        height = int(stats[component_id, cv2.CC_STAT_HEIGHT])

        padding = 2
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image_width, x + width + padding)
        y2 = min(image_height, y + height + padding)

        local_component = (
            component_labels[y1:y2, x1:x2] == component_id
        ).astype(np.uint8) * 255

        distance = cv2.distanceTransform(
            local_component,
            cv2.DIST_L2,
            5,
        )
        maximum_distance = float(distance.max())

        if maximum_distance <= 0.0:
            output_contours.extend(
                offset_local_contours(
                    contours_from_binary_components(
                        local_component,
                        minimum_area,
                    ),
                    x1,
                    y1,
                )
            )
            continue

        threshold = maximum_distance * np.clip(peak_percent, 1, 99) / 100.0
        sure_foreground = (distance >= threshold).astype(np.uint8) * 255
        sure_foreground = cv2.morphologyEx(
            sure_foreground,
            cv2.MORPH_OPEN,
            np.ones((3, 3), dtype=np.uint8),
        )

        marker_count, markers = cv2.connectedComponents(sure_foreground)
        reliable_peak_count = marker_count - 1

        if reliable_peak_count < 2:
            output_contours.extend(
                offset_local_contours(
                    contours_from_binary_components(
                        local_component,
                        minimum_area,
                    ),
                    x1,
                    y1,
                )
            )
            continue

        sure_background = cv2.dilate(
            local_component,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
        )
        unknown = cv2.subtract(sure_background, sure_foreground)

        watershed_markers = markers.astype(np.int32) + 1
        watershed_markers[unknown > 0] = 0

        local_image = image[y1:y2, x1:x2].copy()
        cv2.watershed(local_image, watershed_markers)

        split_found = False
        for marker_id in range(2, int(watershed_markers.max()) + 1):
            region = (
                (watershed_markers == marker_id)
                & (local_component > 0)
            ).astype(np.uint8) * 255

            local_contours = contours_from_binary_components(
                region,
                minimum_area,
            )
            if not local_contours:
                continue

            output_contours.extend(
                offset_local_contours(local_contours, x1, y1)
            )
            split_found = True

        if not split_found:
            output_contours.extend(
                offset_local_contours(
                    contours_from_binary_components(
                        local_component,
                        minimum_area,
                    ),
                    x1,
                    y1,
                )
            )

    return output_contours


def offset_local_contours(
    contours: list[np.ndarray],
    x_offset: int,
    y_offset: int,
) -> list[np.ndarray]:
    offset = np.asarray([x_offset, y_offset], dtype=np.int32)
    return [contour + offset for contour in contours]


def generate_color_masks(
    image: np.ndarray,
    lab_image: np.ndarray,
    references: list[np.ndarray],
    parameters: AutoParameters,
    use_watershed: bool,
) -> tuple[list[np.ndarray], np.ndarray]:
    if not references:
        return [], np.zeros(image.shape[:2], dtype=np.uint8)

    lab_float = lab_image.astype(np.float32)
    minimum_distance = np.full(
        image.shape[:2],
        np.inf,
        dtype=np.float32,
    )

    for reference in references:
        difference = lab_float - reference.reshape(1, 1, 3)
        distance = np.sqrt(np.sum(difference * difference, axis=2))
        minimum_distance = np.minimum(minimum_distance, distance)

    # The lightness gate uses the brightest selected nugget tone plus a
    # user-adjustable allowance. It prevents the pale table from leaking into
    # the mask even when chroma happens to be similar.
    brightest_reference_l = max(float(reference[0]) for reference in references)
    lightness_limit = min(
        255.0,
        brightest_reference_l + parameters.lightness_slack,
    )

    binary = (
        (minimum_distance <= parameters.color_tolerance)
        & (lab_float[:, :, 0] <= lightness_limit)
    ).astype(np.uint8) * 255

    binary = cv2.medianBlur(binary, 3)

    opening_kernel = kernel_from_radius(parameters.opening_radius)
    if opening_kernel is not None:
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            opening_kernel,
        )

    closing_kernel = kernel_from_radius(parameters.closing_radius)
    if closing_kernel is not None:
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            closing_kernel,
        )

    if use_watershed:
        contours = split_components_with_watershed(
            image=image,
            binary_mask=binary,
            minimum_area=max(AUTO_MINIMUM_AREA_PX, parameters.minimum_area),
            peak_percent=parameters.watershed_peak_percent,
        )
    else:
        contours = contours_from_binary_components(
            binary,
            minimum_area=max(AUTO_MINIMUM_AREA_PX, parameters.minimum_area),
        )

    contours.sort(
        key=lambda contour: (
            cv2.boundingRect(contour.reshape(-1, 1, 2))[1],
            cv2.boundingRect(contour.reshape(-1, 1, 2))[0],
        )
    )
    return contours, binary


def infer_seg_task(model_path: Path) -> str:
    name = model_path.name.lower()
    if "-sem" in name or name.endswith("sem.pt") or ".sem." in name:
        return "semantic"
    return "segment"


def apply_geometry_tta(image: np.ndarray, pass_index: int) -> tuple[np.ndarray, int]:
    """Cycle through flip variants so averaged passes are not identical."""
    mode = int(pass_index) % 4
    if mode == 1:
        return cv2.flip(image, 1), mode
    if mode == 2:
        return cv2.flip(image, 0), mode
    if mode == 3:
        return cv2.flip(image, -1), mode
    return image, mode


def invert_geometry_tta(mask: np.ndarray, mode: int) -> np.ndarray:
    if mode == 1:
        return cv2.flip(mask, 1)
    if mode == 2:
        return cv2.flip(mask, 0)
    if mode == 3:
        return cv2.flip(mask, -1)
    return mask


def soft_mask_from_seg_result(
    result: object,
    frame_shape: tuple[int, int],
) -> np.ndarray:
    height, width = frame_shape
    soft = np.zeros((height, width), dtype=np.float32)
    masks_object = getattr(result, "masks", None)
    data = getattr(masks_object, "data", None)
    if data is None:
        return soft
    for tensor in data:
        raw = tensor.detach().float().cpu().numpy()
        if raw.shape != (height, width):
            raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)
        soft = np.maximum(soft, raw.astype(np.float32))
    return soft


def soft_mask_from_sem_result(
    result: object,
    frame_shape: tuple[int, int],
) -> np.ndarray:
    height, width = frame_shape
    semantic = getattr(result, "semantic_mask", None)
    if semantic is None:
        return np.zeros((height, width), dtype=np.float32)

    data = getattr(semantic, "data", semantic)
    if hasattr(data, "detach"):
        class_map = data.detach().cpu().numpy()
    else:
        class_map = np.asarray(data)

    if class_map.ndim == 3 and class_map.shape[0] == 1:
        class_map = class_map[0]
    if class_map.ndim != 2:
        return np.zeros((height, width), dtype=np.float32)

    if class_map.shape != (height, width):
        class_map = cv2.resize(
            class_map.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    if np.issubdtype(class_map.dtype, np.floating) and class_map.max() <= 1.0 + 1e-3:
        return class_map.astype(np.float32)
    if np.any(class_map == 1):
        return (class_map == 1).astype(np.float32)
    if np.any(class_map == 0):
        return (class_map == 0).astype(np.float32)
    return ((class_map > 0) & (class_map != 255)).astype(np.float32)


def generate_averaged_model_masks(
    model: Any,
    image: np.ndarray,
    *,
    task: str,
    imgsz: int,
    batch: int,
    mask_passes: int,
    mask_threshold: float,
    conf: float,
    device: str,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Run mask_passes full-image predictions in batches, average soft masks with
    light flip TTA, threshold, and return instance contours.
    """
    height, width = image.shape[:2]
    accumulator = np.zeros((height, width), dtype=np.float64)
    remaining = int(mask_passes)
    pass_index = 0
    batch_size = max(1, int(batch))

    while remaining > 0:
        current_batch = min(batch_size, remaining)
        sources: list[np.ndarray] = []
        modes: list[int] = []
        for _ in range(current_batch):
            transformed, mode = apply_geometry_tta(image, pass_index)
            sources.append(transformed)
            modes.append(mode)
            pass_index += 1

        predict_kwargs: dict[str, Any] = {
            "source": sources,
            "task": task,
            "imgsz": int(imgsz),
            "device": device,
            "verbose": False,
        }
        if task == "segment":
            predict_kwargs.update(
                {
                    "conf": float(conf),
                    "classes": [0],
                    "retina_masks": True,
                }
            )

        results = model.predict(**predict_kwargs)
        for result, mode, source in zip(results, modes, sources):
            if task == "semantic":
                soft = soft_mask_from_sem_result(result, source.shape[:2])
            else:
                soft = soft_mask_from_seg_result(result, source.shape[:2])
            if soft.shape != (height, width):
                soft = cv2.resize(
                    soft.astype(np.float32),
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
            accumulator += invert_geometry_tta(soft, mode)
        remaining -= current_batch

    average = (accumulator / float(mask_passes)).astype(np.float32)
    binary = (average >= float(mask_threshold)).astype(np.uint8) * 255
    contours = contours_from_binary_components(binary, AUTO_MINIMUM_AREA_PX)
    return contours, binary


class Annotator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.auto_mode = args.mode == "auto"
        self.layout = resolve_source_layout(args.source_root, args.split)
        self.args.split = self.layout.split
        discovered = discover_images(self.layout.split_root)
        self.images = confirm_annotation_session(
            discovered,
            self.layout,
            args.output_root,
            skip_confirm=bool(args.yes),
            review_all=bool(args.review_all),
        )
        if not self.images:
            raise SystemExit("[SESSION] No images selected for annotation.")
        write_data_yaml(args.output_root)
        self.labeled_source_paths = {
            image_path
            for image_path in discovered
            if output_paths_for(
                image_path,
                self.layout.split_root,
                args.output_root,
                self.layout.split,
            ).label_path.exists()
        }
        self.session_source_total = len(discovered)

        self.index = self._initial_index()
        self.image: Optional[np.ndarray] = None
        self.lab_image: Optional[np.ndarray] = None
        self.image_path: Optional[Path] = None
        self.output_paths: Optional[OutputPaths] = None

        self.masks: list[np.ndarray] = []
        self.references: list[np.ndarray] = []
        self.binary_preview: Optional[np.ndarray] = None
        self.history: list[list[np.ndarray]] = []
        self.dirty = False
        self.use_watershed = True
        self.color_pick_armed = False
        self.cursor_pos: Optional[tuple[int, int]] = None
        self.d_held = False
        self.d_miss_frames = 0
        self.stroke_binary: Optional[np.ndarray] = None
        self.stroke_edit_index: Optional[int] = None
        self.stroke_last_dab: Optional[tuple[int, int]] = None
        self.x_held = False
        self.x_miss_frames = 0
        self.erase_binary: Optional[np.ndarray] = None
        self.erase_source_masks: Optional[list[np.ndarray]] = None
        self.erase_last_dab: Optional[tuple[int, int]] = None
        self.roi_points: list[tuple[int, int]] = []
        self.roi_complete = False
        self._workspace_loading = False
        self._workspace_ready = False
        self._workspace_slider_tuple: Optional[tuple[int, ...]] = None
        self.seg_model: Any = None
        self.seg_task = "segment"

        self.display_scale = 1.0
        self.last_parameter_tuple: Optional[tuple[int, ...]] = None

        if self.auto_mode:
            self._load_seg_model()

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self._mouse_callback)
        self._create_trackbars()
        if not self.auto_mode:
            self._load_workspace_state()
            if args.bootstrap_colors_from_labels:
                bootstrapped = bootstrap_reference_colors_from_labels(
                    self.images,
                    self.layout,
                    args.output_root,
                )
                if bootstrapped:
                    self.references = bootstrapped
        self.load_current_image()
        self._workspace_ready = True
        self._workspace_slider_tuple = self.workspace_slider_tuple()
        if (
            not self.auto_mode
            and args.bootstrap_colors_from_labels
            and self.references
        ):
            self._save_workspace_state()
        cv2.imshow(WINDOW_NAME, self.render())

    def _load_seg_model(self) -> None:
        from ultralytics import YOLO

        model_path = Path(self.args.model).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"Seg model not found: {model_path}")
        self.seg_task = infer_seg_task(model_path)
        self.seg_model = YOLO(str(model_path), task=self.seg_task)
        print(
            f"[MODEL] loaded {model_path} | task={self.seg_task} | "
            f"imgsz={self.args.imgsz} | batch={self.args.batch} | "
            f"passes={self.args.mask_passes}"
        )

    def _trackbar_specs(self) -> tuple[tuple[str, int, int], ...]:
        return TRACKBAR_SPECS_AUTO if self.auto_mode else TRACKBAR_SPECS_SEMI

    def _brush_trackbar_name(self) -> str:
        return "1 brush" if self.auto_mode else "8 brush"
    def _initial_index(self) -> int:
        if not self.images:
            return 0
        if self.args.start_index is not None:
            return int(np.clip(
                self.args.start_index,
                0,
                len(self.images) - 1,
            ))
        # Unlabeled-only queues already start at the first remaining image.
        # When reviewing all, jump to the first unlabeled frame if any remain.
        if self.args.review_all:
            for index, image_path in enumerate(self.images):
                paths = output_paths_for(
                    image_path,
                    self.layout.split_root,
                    self.args.output_root,
                    self.layout.split,
                )
                if not paths.label_path.exists():
                    return index
        return 0

    def _create_trackbars(self) -> None:
        # Names are numbered so Qt HighGUI does not steal letter hotkeys
        # (it jumps to trackbars whose labels start with the typed letter).
        for name, default, maximum in self._trackbar_specs():
            initial = default
            if name == "7 roi verts":
                initial = int(np.clip(self.args.roi_vertices, 3, maximum))
            cv2.createTrackbar(
                name,
                WINDOW_NAME,
                initial,
                maximum,
                self._on_trackbar_changed,
            )

    def _on_trackbar_changed(self, _value: int) -> None:
        if self._workspace_loading:
            return
        # Defer write until the UI loop notices slider drift; still persist
        # promptly when a trackbar callback fires outside regenerate.
        self._save_workspace_state()

    def workspace_path(self) -> Path:
        return Path(self.args.workspace_state).expanduser()

    def workspace_slider_tuple(self) -> tuple[int, ...]:
        if self.auto_mode:
            return (self.brush_radius(),)
        return self.parameter_tuple() + (
            self.roi_vertex_count(),
            self.brush_radius(),
        )

    def _collect_workspace_state(self) -> dict[str, Any]:
        trackbars: dict[str, int] = {}
        for name, _default, maximum in self._trackbar_specs():
            try:
                value = int(cv2.getTrackbarPos(name, WINDOW_NAME))
            except cv2.error:
                continue
            trackbars[name] = int(np.clip(value, 0, maximum))
        return {
            "version": WORKSPACE_STATE_VERSION,
            "mode": "auto" if self.auto_mode else "semi-auto",
            "references_lab": [
                [float(channel) for channel in reference.tolist()]
                for reference in self.references
            ],
            "roi_points": [
                [int(point_x), int(point_y)]
                for point_x, point_y in self.roi_points
            ],
            "roi_complete": bool(self.roi_complete),
            "use_watershed": bool(self.use_watershed),
            "trackbars": trackbars,
        }

    def _save_workspace_state(self) -> None:
        if self._workspace_loading or not self._workspace_ready:
            return
        path = self.workspace_path()
        payload = self._collect_workspace_state()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = path.with_suffix(path.suffix + ".tmp")
            temporary_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary_path.replace(path)
            self._workspace_slider_tuple = self.workspace_slider_tuple()
        except OSError as error:
            print(f"[WORKSPACE] Could not save {path}: {error}")

    def _load_workspace_state(self) -> None:
        path = self.workspace_path()
        if not path.exists():
            print(f"[WORKSPACE] No saved state at {path}")
            return

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"[WORKSPACE] Could not load {path}: {error}")
            return

        if not isinstance(payload, dict):
            print(f"[WORKSPACE] Ignoring invalid state file {path}")
            return

        self._workspace_loading = True
        try:
            self._apply_workspace_state(payload)
        finally:
            self._workspace_loading = False

        print(
            f"[WORKSPACE] Loaded {path} | "
            f"refs={len(self.references)} | "
            f"roi_points={len(self.roi_points)}"
            f"{' (closed)' if self.roi_complete else ''} | "
            f"watershed={'ON' if self.use_watershed else 'OFF'}"
        )

    def _apply_workspace_state(self, payload: dict[str, Any]) -> None:
        trackbars = payload.get("trackbars", {})
        if isinstance(trackbars, dict):
            for name, _default, maximum in self._trackbar_specs():
                if name not in trackbars:
                    # Accept legacy "8 brush" values when running auto "1 brush".
                    if name == "1 brush" and "8 brush" in trackbars:
                        raw = trackbars["8 brush"]
                    else:
                        continue
                else:
                    raw = trackbars[name]
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    continue
                if name == "7 roi verts":
                    value = max(3, value)
                elif name in ("8 brush", "1 brush"):
                    value = max(1, value)
                elif name == "3 min area":
                    value = max(AUTO_MINIMUM_AREA_PX, value)
                elif name in ("1 color tol", "6 ws peak"):
                    value = max(1, value)
                cv2.setTrackbarPos(
                    name,
                    WINDOW_NAME,
                    int(np.clip(value, 0, maximum)),
                )

        references_raw = payload.get("references_lab", [])
        references: list[np.ndarray] = []
        if isinstance(references_raw, list):
            for item in references_raw:
                try:
                    values = [float(channel) for channel in item]
                except (TypeError, ValueError):
                    continue
                if len(values) != 3:
                    continue
                references.append(np.asarray(values, dtype=np.float32))
        self.references = references

        roi_raw = payload.get("roi_points", [])
        roi_points: list[tuple[int, int]] = []
        if isinstance(roi_raw, list):
            for item in roi_raw:
                try:
                    point_x = int(item[0])
                    point_y = int(item[1])
                except (TypeError, ValueError, IndexError):
                    continue
                roi_points.append((point_x, point_y))
        self.roi_points = roi_points
        self.roi_complete = bool(payload.get("roi_complete", False)) and (
            len(self.roi_points) >= 3
        )

        if "use_watershed" in payload:
            self.use_watershed = bool(payload["use_watershed"])

    def roi_vertex_count(self) -> int:
        if self.auto_mode:
            return 3
        return max(3, cv2.getTrackbarPos("7 roi verts", WINDOW_NAME))

    def brush_radius(self) -> int:
        return max(1, cv2.getTrackbarPos(self._brush_trackbar_name(), WINDOW_NAME))

    def current_parameters(self) -> AutoParameters:
        return AutoParameters(
            color_tolerance=max(
                1,
                cv2.getTrackbarPos("1 color tol", WINDOW_NAME),
            ),
            lightness_slack=cv2.getTrackbarPos(
                "2 light slack",
                WINDOW_NAME,
            ),
            minimum_area=max(
                AUTO_MINIMUM_AREA_PX,
                cv2.getTrackbarPos("3 min area", WINDOW_NAME),
            ),
            opening_radius=cv2.getTrackbarPos(
                "4 open rad",
                WINDOW_NAME,
            ),
            closing_radius=cv2.getTrackbarPos(
                "5 close rad",
                WINDOW_NAME,
            ),
            watershed_peak_percent=max(
                1,
                cv2.getTrackbarPos("6 ws peak", WINDOW_NAME),
            ),
        )

    def parameter_tuple(self) -> tuple[int, ...]:
        parameters = self.current_parameters()
        return (
            parameters.color_tolerance,
            parameters.lightness_slack,
            parameters.minimum_area,
            parameters.opening_radius,
            parameters.closing_radius,
            parameters.watershed_peak_percent,
            int(self.use_watershed),
        )

    def load_current_image(self) -> None:
        self.image_path = self.images[self.index]
        self.output_paths = output_paths_for(
            self.image_path,
            self.layout.split_root,
            self.args.output_root,
            self.layout.split,
        )

        image = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {self.image_path}")

        self.image = image
        self.lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        # Keep reference colors, ROI polygon, watershed flag, and trackbar
        # settings across images. Apply them to the new frame without saving.
        self.history.clear()
        self.color_pick_armed = False
        self.binary_preview = None
        self._reset_d_stroke(commit=False)
        self._reset_x_stroke(commit=False)
        self.cursor_pos = None
        self._clamp_roi_to_image()

        self.display_scale = min(
            1.0,
            self.args.display_width / max(1, image.shape[1]),
            self.args.display_height / max(1, image.shape[0]),
        )

        state = "labeled" if self.output_paths.label_path.exists() else "unlabeled"
        if self.auto_mode:
            if self.output_paths.label_path.exists():
                self.masks = load_yolo_masks(
                    self.output_paths.label_path,
                    image_width=image.shape[1],
                    image_height=image.shape[0],
                )
                self.dirty = False
                print(
                    f"[LOAD] {self.index + 1}/{len(self.images)} | {state} | "
                    f"{self.image_path} | masks={len(self.masks)}"
                )
            else:
                self.masks = []
                self.dirty = False
                print(
                    f"[LOAD] {self.index + 1}/{len(self.images)} | {state} | "
                    f"{self.image_path} | no masks yet — press R to run model"
                )
        elif self.references:
            self.masks = []
            self.dirty = False
            self.regenerate(record_history=False)
            # regenerate marks dirty; leave unsaved until S / N / B.
            print(
                f"[LOAD] {self.index + 1}/{len(self.images)} | {state} | "
                f"{self.image_path} | auto-applied refs={len(self.references)} "
                f"masks={len(self.masks)} (unsaved)"
            )
        else:
            self.masks = load_yolo_masks(
                self.output_paths.label_path,
                image_width=image.shape[1],
                image_height=image.shape[0],
            )
            self.dirty = False
            print(
                f"[LOAD] {self.index + 1}/{len(self.images)} | {state} | "
                f"{self.image_path} | masks={len(self.masks)}"
            )

        self.last_parameter_tuple = (
            None if self.auto_mode else self.parameter_tuple()
        )

    def _clamp_roi_to_image(self) -> None:
        if self.image is None or not self.roi_points:
            return
        height, width = self.image.shape[:2]
        self.roi_points = [
            (
                int(np.clip(point_x, 0, max(0, width - 1))),
                int(np.clip(point_y, 0, max(0, height - 1))),
            )
            for point_x, point_y in self.roi_points
        ]

    def _push_history(self) -> None:
        self.history.append(copy_masks(self.masks))
        if len(self.history) > 30:
            self.history.pop(0)

    def undo(self) -> None:
        if not self.history:
            print("[UNDO] Nothing to undo.")
            return
        self.masks = self.history.pop()
        self._reset_d_stroke(commit=False)
        self._reset_x_stroke(commit=False)
        self.dirty = True
        print(f"[UNDO] masks={len(self.masks)}")

    def regenerate(self, record_history: bool = True) -> None:
        if self.image is None or self.lab_image is None:
            return
        if not self.references:
            print("[AUTO] Press W, then left-click a representative nugget color.")
            return

        if record_history:
            self._push_history()

        parameters = self.current_parameters()
        self.masks, self.binary_preview = generate_color_masks(
            image=self.image,
            lab_image=self.lab_image,
            references=self.references,
            parameters=parameters,
            use_watershed=self.use_watershed,
        )
        # Automatic proposals stay inside the closed ROI; hand D/X may paint
        # anywhere and are not constrained here.
        if (
            self.binary_preview is not None
            and self.roi_complete
            and len(self.roi_points) >= 3
        ):
            self.binary_preview = self._clip_binary_to_roi(self.binary_preview)
            self.masks = contours_from_binary_components(
                self.binary_preview,
                minimum_area=max(
                    AUTO_MINIMUM_AREA_PX,
                    parameters.minimum_area,
                ),
            )
        self.dirty = True
        print(
            f"[AUTO] references={len(self.references)} "
            f"masks={len(self.masks)} watershed={self.use_watershed}"
            + (
                " | roi-limited"
                if self.roi_complete and len(self.roi_points) >= 3
                else ""
            )
        )

    def clear_roi_polygon(self) -> None:
        self.roi_points.clear()
        self.roi_complete = False
        self._save_workspace_state()
        print("[ROI] Cleared polygon.")

    def _apply_roi_filter(self, record_history: bool = True) -> int:
        """Legacy centroid filter; prefer hard ROI clip for automatic masks."""
        if not self.roi_complete or len(self.roi_points) < 3:
            return 0

        filtered = masks_inside_polygon(self.masks, self.roi_points)
        removed = len(self.masks) - len(filtered)
        if removed <= 0:
            return 0

        if record_history:
            self._push_history()
        self.masks = filtered
        self.dirty = True
        return removed

    def _add_roi_point(self, image_x: int, image_y: int) -> None:
        needed = self.roi_vertex_count()
        if self.roi_complete:
            self.roi_points = [(image_x, image_y)]
            self.roi_complete = False
            self._save_workspace_state()
            print(
                f"[ROI] Restarted polygon "
                f"1/{needed} at ({image_x}, {image_y})"
            )
            return

        self.roi_points.append((image_x, image_y))
        print(
            f"[ROI] Point {len(self.roi_points)}/{needed} "
            f"at ({image_x}, {image_y})"
        )

        if len(self.roi_points) < needed:
            self._save_workspace_state()
            return

        self.roi_complete = True
        self._save_workspace_state()
        if self.references:
            self.regenerate(record_history=True)
            print(
                f"[ROI] Closed {needed}-point polygon; "
                f"auto masks re-applied inside ROI "
                f"({len(self.masks)} masks)."
            )
        else:
            print(
                f"[ROI] Closed {needed}-point polygon; "
                f"hand paint/erase stay free, auto masking limited to ROI."
            )

    def _sample_reference_color(
        self,
        image_x: int,
        image_y: int,
        add_reference: bool,
    ) -> None:
        if self.lab_image is None:
            return

        reference = sample_lab_reference(
            self.lab_image,
            image_x,
            image_y,
            max(0, self.args.sample_radius),
        )

        if add_reference:
            self.references.append(reference)
            print(
                f"[REFERENCE] Added Lab={reference.round(1).tolist()} "
                f"count={len(self.references)}"
            )
        else:
            self.references = [reference]
            print(
                f"[REFERENCE] Replaced with Lab="
                f"{reference.round(1).tolist()}"
            )

        self.regenerate(record_history=True)
        self.last_parameter_tuple = self.parameter_tuple()
        self.color_pick_armed = False
        self._save_workspace_state()

    def save(self) -> None:
        if (
            self.image is None
            or self.image_path is None
            or self.output_paths is None
        ):
            return

        materialize_image(
            source_path=self.image_path,
            destination_path=self.output_paths.image_path,
            force_copy=self.args.copy_images,
        )
        saved_count = save_yolo_masks(
            label_path=self.output_paths.label_path,
            masks=self.masks,
            image_width=self.image.shape[1],
            image_height=self.image.shape[0],
            epsilon_fraction=self.args.polygon_epsilon,
        )
        self.labeled_source_paths.add(self.image_path)
        self.dirty = False
        print(
            f"[SAVE] instances={saved_count} | "
            f"{self.output_paths.label_path}"
        )

    def move(self, offset: int, *, save: bool = True) -> None:
        if save:
            self.save()
        new_index = int(np.clip(
            self.index + offset,
            0,
            len(self.images) - 1,
        ))
        if new_index == self.index:
            print("[NAV] Dataset boundary reached.")
            return
        self.index = new_index
        self.load_current_image()

    def reload_saved(self) -> None:
        if self.image is None or self.output_paths is None:
            return
        self._push_history()
        self.masks = load_yolo_masks(
            self.output_paths.label_path,
            image_width=self.image.shape[1],
            image_height=self.image.shape[0],
        )
        self.binary_preview = None
        self._reset_d_stroke(commit=False)
        self._reset_x_stroke(commit=False)
        self.dirty = False
        print(
            f"[RELOAD] masks={len(self.masks)}"
            + (
                f" | refs kept={len(self.references)}"
                if self.references
                else ""
            )
        )

    def clear_masks(self, *, as_negative: bool = False) -> None:
        self._push_history()
        self.masks.clear()
        self.binary_preview = None
        self._reset_d_stroke(commit=False)
        self._reset_x_stroke(commit=False)
        self.dirty = True
        if as_negative:
            print("[CLEAR] Current image will be saved as an empty/negative label.")
        else:
            print("[CLEAR] Cleared all masks.")

    def recompute_model_masks(self, *, record_history: bool = True) -> None:
        if self.image is None or self.seg_model is None:
            return
        if record_history:
            self._push_history()
        print(
            f"[AUTO] Averaging {self.args.mask_passes} predictions "
            f"(batch={self.args.batch}, imgsz={self.args.imgsz})…"
        )
        self.masks, self.binary_preview = generate_averaged_model_masks(
            self.seg_model,
            self.image,
            task=self.seg_task,
            imgsz=int(self.args.imgsz),
            batch=int(self.args.batch),
            mask_passes=int(self.args.mask_passes),
            mask_threshold=float(self.args.mask_threshold),
            conf=float(self.args.conf),
            device=str(self.args.device),
        )
        self.dirty = True
        print(f"[AUTO] Model masks ready | instances={len(self.masks)}")

    def reapply_automatic(self) -> None:
        """Clear current masks and rebuild automatic ones with current params."""
        if self.auto_mode:
            self.recompute_model_masks(record_history=True)
            return
        if self.image is None or self.lab_image is None:
            return
        if not self.references:
            print("[AUTO] Press W, then left-click a representative nugget color.")
            return
        self.regenerate(record_history=True)
        self.last_parameter_tuple = self.parameter_tuple()
        print(
            f"[AUTO] Re-applied with current params | masks={len(self.masks)}"
        )

    def _display_to_image_point(self, x: int, y: int) -> Optional[tuple[int, int]]:
        if self.image is None:
            return None
        image_x = int(round(x / max(self.display_scale, 1e-9)))
        image_y = int(round(y / max(self.display_scale, 1e-9)))
        if not (
            0 <= image_x < self.image.shape[1]
            and 0 <= image_y < self.image.shape[0]
        ):
            return None
        return image_x, image_y

    def _clip_binary_to_roi(self, binary: np.ndarray) -> np.ndarray:
        if not self.roi_complete or len(self.roi_points) < 3:
            return binary
        roi_mask = np.zeros_like(binary)
        cv2.fillPoly(
            roi_mask,
            [np.asarray(self.roi_points, dtype=np.int32).reshape(-1, 1, 2)],
            255,
        )
        return cv2.bitwise_and(binary, roi_mask)

    def _find_paint_target(
        self,
        image_x: int,
        image_y: int,
        radius: int,
        skip_index: Optional[int] = None,
    ) -> Optional[int]:
        containing: list[tuple[float, int]] = []
        nearest_index: Optional[int] = None
        nearest_distance = float("inf")
        search_limit = float(max(radius * 2, 4))

        for index, contour in enumerate(self.masks):
            if skip_index is not None and index == skip_index:
                continue
            contour_cv = contour.reshape(-1, 1, 2)
            inside = cv2.pointPolygonTest(
                contour_cv,
                (float(image_x), float(image_y)),
                False,
            )
            if inside >= 0.0:
                containing.append((abs(cv2.contourArea(contour_cv)), index))
                continue

            distance = abs(
                cv2.pointPolygonTest(
                    contour_cv,
                    (float(image_x), float(image_y)),
                    True,
                )
            )
            if distance <= search_limit and distance < nearest_distance:
                nearest_distance = distance
                nearest_index = index

        if containing:
            _, mask_index = min(containing, key=lambda item: item[0])
            return mask_index
        return nearest_index

    def _reset_d_stroke(self, commit: bool) -> None:
        was_active = self.d_held
        if commit and was_active and self.stroke_binary is not None:
            self._publish_stroke_contour()
            print(
                f"[PAINT] D-stroke done | masks={len(self.masks)} | "
                f"brush={self.brush_radius()}px"
            )
        self.d_held = False
        self.d_miss_frames = 0
        self.stroke_binary = None
        self.stroke_edit_index = None
        self.stroke_last_dab = None

    def _publish_stroke_contour(self) -> None:
        if self.stroke_binary is None or self.image is None:
            return
        # Hand drawing is free across the whole canvas (not ROI-limited).
        binary = self.stroke_binary
        contours = contours_from_binary_components(binary, minimum_area=1)
        if not contours:
            if (
                self.stroke_edit_index is not None
                and 0 <= self.stroke_edit_index < len(self.masks)
            ):
                self.masks.pop(self.stroke_edit_index)
            return

        contour = max(
            contours,
            key=lambda item: abs(cv2.contourArea(item)),
        )
        if (
            self.stroke_edit_index is not None
            and 0 <= self.stroke_edit_index < len(self.masks)
        ):
            self.masks[self.stroke_edit_index] = contour
        else:
            self.masks.append(contour)
            self.stroke_edit_index = len(self.masks) - 1
        self.dirty = True

    def _begin_d_stroke(self) -> None:
        if self.image is None:
            return
        if self.x_held:
            self._reset_x_stroke(commit=True)
        if not self.d_held:
            self._push_history()
            height, width = self.image.shape[:2]
            self.stroke_binary = np.zeros((height, width), dtype=np.uint8)
            self.stroke_edit_index = None
            self.stroke_last_dab = None
            self.d_held = True
            self.color_pick_armed = False
        self.d_miss_frames = 0
        if self.cursor_pos is not None:
            self._d_stroke_dab(*self.cursor_pos)

    def _d_stroke_dab(self, image_x: int, image_y: int) -> None:
        if (
            not self.d_held
            or self.stroke_binary is None
            or self.image is None
        ):
            return
        if self.stroke_last_dab == (image_x, image_y):
            return
        self.stroke_last_dab = (image_x, image_y)

        radius = self.brush_radius()
        target = self._find_paint_target(
            image_x,
            image_y,
            radius,
            skip_index=self.stroke_edit_index,
        )

        if self.stroke_edit_index is None:
            if target is None:
                # Outside existing masks → start a new instance.
                cv2.circle(
                    self.stroke_binary,
                    (image_x, image_y),
                    radius,
                    255,
                    -1,
                    cv2.LINE_AA,
                )
            else:
                # Inside/near an existing mask → merge into it.
                cv2.drawContours(
                    self.stroke_binary,
                    [self.masks[target].reshape(-1, 1, 2)],
                    contourIdx=-1,
                    color=255,
                    thickness=-1,
                )
                cv2.circle(
                    self.stroke_binary,
                    (image_x, image_y),
                    radius,
                    255,
                    -1,
                    cv2.LINE_AA,
                )
                self.stroke_edit_index = target
        else:
            if target is not None and target != self.stroke_edit_index:
                # Absorb another instance into the active stroke.
                cv2.drawContours(
                    self.stroke_binary,
                    [self.masks[target].reshape(-1, 1, 2)],
                    contourIdx=-1,
                    color=255,
                    thickness=-1,
                )
                self.masks.pop(target)
                if target < self.stroke_edit_index:
                    self.stroke_edit_index -= 1
            cv2.circle(
                self.stroke_binary,
                (image_x, image_y),
                radius,
                255,
                -1,
                cv2.LINE_AA,
            )

        self._publish_stroke_contour()

    def _reset_x_stroke(self, commit: bool) -> None:
        was_active = self.x_held
        if commit and was_active and self.erase_binary is not None:
            self._publish_erase_masks()
            print(
                f"[ERASE] X-stroke done | masks={len(self.masks)} | "
                f"brush={self.brush_radius()}px"
            )
        self.x_held = False
        self.x_miss_frames = 0
        self.erase_binary = None
        self.erase_source_masks = None
        self.erase_last_dab = None

    def _publish_erase_masks(self) -> None:
        if (
            self.erase_binary is None
            or self.erase_source_masks is None
            or self.image is None
        ):
            return

        # Hand erase is free across the whole canvas (not ROI-limited).
        erase = self.erase_binary
        keep = cv2.bitwise_not(erase)
        rebuilt: list[np.ndarray] = []
        for contour in self.erase_source_masks:
            binary = np.zeros(self.image.shape[:2], dtype=np.uint8)
            cv2.drawContours(
                binary,
                [contour.reshape(-1, 1, 2)],
                contourIdx=-1,
                color=255,
                thickness=-1,
            )
            binary = cv2.bitwise_and(binary, keep)
            rebuilt.extend(
                contours_from_binary_components(binary, minimum_area=1)
            )

        self.masks = rebuilt
        self.dirty = True

    def _begin_x_stroke(self) -> None:
        if self.image is None:
            return
        if self.d_held:
            self._reset_d_stroke(commit=True)
        if not self.x_held:
            self._push_history()
            height, width = self.image.shape[:2]
            self.erase_source_masks = copy_masks(self.masks)
            self.erase_binary = np.zeros((height, width), dtype=np.uint8)
            self.erase_last_dab = None
            self.x_held = True
            self.color_pick_armed = False
        self.x_miss_frames = 0
        if self.cursor_pos is not None:
            self._x_stroke_dab(*self.cursor_pos)

    def _x_stroke_dab(self, image_x: int, image_y: int) -> None:
        if (
            not self.x_held
            or self.erase_binary is None
            or self.erase_source_masks is None
            or self.image is None
        ):
            return
        if self.erase_last_dab == (image_x, image_y):
            return
        self.erase_last_dab = (image_x, image_y)

        cv2.circle(
            self.erase_binary,
            (image_x, image_y),
            self.brush_radius(),
            255,
            -1,
            cv2.LINE_AA,
        )
        self._publish_erase_masks()

    def _mouse_callback(
        self,
        event: int,
        x: int,
        y: int,
        flags: int,
        _userdata: object,
    ) -> None:
        point = self._display_to_image_point(x, y)
        if point is not None:
            self.cursor_pos = point
            if event == cv2.EVENT_MOUSEMOVE:
                if self.d_held:
                    self._d_stroke_dab(*point)
                elif self.x_held:
                    self._x_stroke_dab(*point)

        if point is None:
            return

        image_x, image_y = point

        if event == cv2.EVENT_LBUTTONDOWN:
            if self.auto_mode:
                print("[HINT] Hold D to paint, E to erase, or RMB to delete.")
                return

            if flags & cv2.EVENT_FLAG_CTRLKEY:
                self._add_roi_point(image_x, image_y)
                return

            if self.color_pick_armed:
                if self.lab_image is None:
                    return
                self._sample_reference_color(
                    image_x,
                    image_y,
                    add_reference=bool(flags & cv2.EVENT_FLAG_SHIFTKEY),
                )
                return

            print(
                "[HINT] Hold D to paint, X to erase, W then LMB for color, "
                "or Ctrl+LMB for ROI."
            )
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            containing: list[tuple[float, int]] = []
            for index, contour in enumerate(self.masks):
                inside = cv2.pointPolygonTest(
                    contour.reshape(-1, 1, 2),
                    (float(image_x), float(image_y)),
                    False,
                )
                if inside >= 0:
                    containing.append(
                        (abs(cv2.contourArea(contour)), index)
                    )

            if not containing:
                print("[DELETE] No mask encloses the clicked point.")
                return

            # When masks overlap, delete the smallest enclosing instance.
            _, mask_index = min(containing, key=lambda item: item[0])
            self._push_history()
            self._reset_d_stroke(commit=False)
            self._reset_x_stroke(commit=False)
            deleted = self.masks.pop(mask_index)
            self.dirty = True
            print(
                f"[DELETE] Removed mask area="
                f"{abs(cv2.contourArea(deleted)):.1f}; "
                f"remaining={len(self.masks)}"
            )

    def render(self) -> np.ndarray:
        if self.image is None:
            raise RuntimeError("No image is loaded.")

        canvas = self.image.copy()
        if self.masks:
            # Hard binary cover only — no LINE_AA halo outside the contour.
            cover = np.zeros(canvas.shape[:2], dtype=np.uint8)
            for contour in self.masks:
                cv2.fillPoly(
                    cover,
                    [contour.reshape(-1, 1, 2)],
                    255,
                    lineType=cv2.LINE_8,
                )
            tinted = canvas.astype(np.float32)
            if self.auto_mode:
                color = np.asarray(MASK_OVERLAY_COLOR_AUTO, dtype=np.float32)
                alpha = float(MASK_OVERLAY_ALPHA_AUTO)
            else:
                color = np.asarray(MASK_OVERLAY_COLOR_SEMI, dtype=np.float32)
                alpha = float(MASK_OVERLAY_ALPHA_SEMI)
            tinted[cover > 0] = (
                (1.0 - alpha) * tinted[cover > 0] + alpha * color
            )
            canvas = np.clip(tinted, 0, 255).astype(np.uint8)

        if self.roi_points and not self.auto_mode:
            roi_color = (0, 255, 255) if self.roi_complete else (0, 200, 255)
            points = np.asarray(self.roi_points, dtype=np.int32).reshape(-1, 1, 2)
            if len(self.roi_points) >= 2:
                cv2.polylines(
                    canvas,
                    [points],
                    isClosed=self.roi_complete,
                    color=roi_color,
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
            if self.roi_complete and len(self.roi_points) >= 3:
                roi_overlay = canvas.copy()
                cv2.fillPoly(roi_overlay, [points], roi_color, lineType=cv2.LINE_AA)
                canvas = cv2.addWeighted(roi_overlay, 0.12, canvas, 0.88, 0)
            for point_index, (point_x, point_y) in enumerate(self.roi_points):
                cv2.circle(
                    canvas,
                    (point_x, point_y),
                    5,
                    roi_color,
                    -1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    str(point_index + 1),
                    (point_x + 8, point_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    roi_color,
                    1,
                    cv2.LINE_AA,
                )

        panel_height = 100
        panel = canvas.copy()
        cv2.rectangle(
            panel,
            (0, 0),
            (canvas.shape[1], panel_height),
            (0, 0, 0),
            -1,
        )
        canvas = cv2.addWeighted(panel, 0.60, canvas, 0.40, 0)

        labeled_count = len(self.labeled_source_paths)

        if self.image_path is None:
            display_name = "unknown"
        else:
            display_name = str(
                destination_relative_path(
                    self.image_path,
                    self.layout.split_root,
                )
            )
        status = "*" if self.dirty else "saved"
        if self.d_held:
            paint_arm = "HOLD-D"
        elif self.x_held:
            paint_arm = "HOLD-E" if self.auto_mode else "HOLD-X"
        else:
            paint_arm = "hold D/E" if self.auto_mode else "hold D/X"
        mode_tag = "AUTO" if self.auto_mode else "SEMI"
        source_total = getattr(self, "session_source_total", len(self.images))
        cv2.putText(
            canvas,
            (
                f"{mode_tag} | {self.layout.split.upper()} "
                f"queue {self.index + 1}/{len(self.images)} | "
                f"labeled {labeled_count}/{source_total} | "
                f"{display_name} | masks: {len(self.masks)} | {status}"
            ),
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if self.auto_mode:
            second_line = (
                f"model={self.seg_task} | imgsz={self.args.imgsz} | "
                f"batch={self.args.batch} | passes={self.args.mask_passes} | "
                f"brush={self.brush_radius()}px | {paint_arm} | RMB delete"
            )
            third_line = (
                "Hold D paint | Hold E erase | R recompute | "
                "S save | P/N nav (no save) | Q quit"
            )
        else:
            roi_needed = self.roi_vertex_count()
            if self.roi_complete:
                roi_status = f"ROI {roi_needed}/{roi_needed} closed"
            elif self.roi_points:
                roi_status = f"ROI {len(self.roi_points)}/{roi_needed}"
            else:
                roi_status = f"ROI off ({roi_needed} pts)"
            color_arm = "W-ARM" if self.color_pick_armed else "press W"
            second_line = (
                f"references={len(self.references)} | "
                f"watershed={'ON' if self.use_watershed else 'OFF'} | "
                f"{roi_status} | brush={self.brush_radius()}px | "
                f"{paint_arm} | color:{color_arm} | RMB delete"
            )
            third_line = (
                "Hold D paint | Hold X erase | O clear | R re-auto | "
                "W color | L reload | S save | N next"
            )
        cv2.putText(
            canvas,
            second_line,
            (14, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            third_line,
            (14, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Show selected Lab reference colors as BGR swatches (semi-auto only).
        if not self.auto_mode:
            for reference_index, reference in enumerate(self.references[:8]):
                lab_swatch = np.uint8(
                    [[[int(np.clip(value, 0, 255)) for value in reference]]]
                )
                bgr = cv2.cvtColor(lab_swatch, cv2.COLOR_LAB2BGR)[0, 0]
                x1 = canvas.shape[1] - 30 * (reference_index + 1)
                cv2.rectangle(
                    canvas,
                    (x1, 12),
                    (x1 + 22, 34),
                    tuple(int(value) for value in bgr),
                    -1,
                )
                cv2.rectangle(
                    canvas,
                    (x1, 12),
                    (x1 + 22, 34),
                    (255, 255, 255),
                    1,
                )

        if self.display_scale < 1.0:
            canvas = cv2.resize(
                canvas,
                (
                    max(1, int(round(canvas.shape[1] * self.display_scale))),
                    max(1, int(round(canvas.shape[0] * self.display_scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )

        return canvas

    def run(self) -> None:
        print_controls(self.args.mode)

        while True:
            if not self.auto_mode:
                current_parameter_tuple = self.parameter_tuple()
                current_slider_tuple = self.workspace_slider_tuple()
                if current_slider_tuple != self._workspace_slider_tuple:
                    self._save_workspace_state()
                if (
                    current_parameter_tuple != self.last_parameter_tuple
                    and self.references
                ):
                    self.regenerate(record_history=False)
                    self.last_parameter_tuple = current_parameter_tuple

            cv2.imshow(WINDOW_NAME, self.render())
            key = cv2.waitKey(20)

            if key < 0:
                # Infer D/erase release when auto-repeat stops.
                if self.d_held:
                    self.d_miss_frames += 1
                    if self.d_miss_frames >= 8:
                        self._reset_d_stroke(commit=True)
                if self.x_held:
                    self.x_miss_frames += 1
                    if self.x_miss_frames >= 8:
                        self._reset_x_stroke(commit=True)
                continue

            ascii_key = normalize_key(key)
            if ascii_key < 0:
                continue

            if ascii_key == ord("d"):
                self._begin_d_stroke()
                continue
            if self.auto_mode and ascii_key == ord("e"):
                self._begin_x_stroke()
                continue
            if (not self.auto_mode) and ascii_key == ord("x"):
                self._begin_x_stroke()
                continue

            # Any other key ends an active paint/erase stroke, then runs normally.
            if self.d_held:
                self._reset_d_stroke(commit=True)
            if self.x_held:
                self._reset_x_stroke(commit=True)

            if ascii_key in (ord("q"), 27):
                if not self.auto_mode:
                    self.save()
                break
            if ascii_key == ord("h"):
                print_controls(self.args.mode)
            elif ascii_key == ord("s"):
                self.save()
            elif ascii_key == ord("r"):
                self.reapply_automatic()
            elif self.auto_mode:
                if ascii_key == ord("n"):
                    self.move(+1, save=False)
                elif ascii_key == ord("p"):
                    self.move(-1, save=False)
                elif 32 <= ascii_key < 127:
                    print(
                        f"[KEY] ignored {chr(ascii_key)!r} raw={key} "
                        f"norm={ascii_key}"
                    )
            elif ascii_key == ord("a"):
                self.reapply_automatic()
            elif ascii_key == ord("w"):
                self.color_pick_armed = True
                print("[COLOR] Armed — LMB samples color (Shift+LMB adds).")
            elif ascii_key == ord("t"):
                self._push_history()
                self.use_watershed = not self.use_watershed
                print(f"[WATERSHED] {'ON' if self.use_watershed else 'OFF'}")
                if self.references:
                    self.regenerate(record_history=False)
                self.last_parameter_tuple = self.parameter_tuple()
                self._save_workspace_state()
            elif ascii_key == ord("p"):
                self.clear_roi_polygon()
            elif ascii_key == ord("o"):
                self.clear_masks(as_negative=False)
            elif ascii_key == ord("e"):
                self.clear_masks(as_negative=True)
            elif ascii_key == ord("u"):
                self.undo()
            elif ascii_key in (ord("n"), ord(" ")):
                self.move(+1)
            elif ascii_key == ord("b"):
                self.move(-1)
            elif ascii_key == ord("l"):
                self.reload_saved()
            elif 32 <= ascii_key < 127:
                print(
                    f"[KEY] ignored {chr(ascii_key)!r} raw={key} "
                    f"norm={ascii_key}"
                )

        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    annotator = Annotator(args)
    annotator.run()


if __name__ == "__main__":
    main()
