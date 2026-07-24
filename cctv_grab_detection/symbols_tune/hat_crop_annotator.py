#!/usr/bin/env python3
"""
Interactive six-class YOLO annotator for the hat crops produced by
``multicam_hat_crop_collector.py``.

Expected collector layout
-------------------------
Pass one collector session directory. The annotator automatically uses:

    <session>/images/        collected JPG/PNG crops
    <session>/labels/        YOLO TXT labels created by this script
    <session>/discarded_images.log

Example
-------
python hat_crop_annotator.py hat_crop_dataset/session_20260701_143000

Use custom class names while retaining exactly six classes:

python hat_crop_annotator.py hat_crop_dataset/session_20260701_143000 \
    --classes circle_plain,circle_dot,triangle_plain,triangle_dot,square_plain,square_dot

Annotation controls
-------------------
1..6                 Select one of the six classes.
Left-drag             Draw a new bounding box. It is saved immediately.
Right-click box       Delete the smallest box under the pointer.
Backspace / Z         Remove the most recently created box.
N                     Mark the image as an explicit negative and move next.
Enter                 Move next when the current image is already annotated.
Right arrow / ]       Move to the next image without changing its state.
Left arrow / [ / P    Move to the previous image; existing labels are loaded
                      and can be edited (add, delete, or clear boxes).
F                     Jump to the first remaining/unannotated image.
U / C                 Clear annotations and return the image to unannotated.
D / Delete            Permanently delete the displayed image and its label.
Q / Esc               Quit.

Annotation states and top progress bar
--------------------------------------
POSITIVE:
    A YOLO label file exists and contains at least one valid object from the six
    configured classes.
NEGATIVE:
    An intentionally empty YOLO label file exists. This means the image was
    reviewed and contains none of the six classes.
REMAINING:
    No valid label file exists yet. These images have not been completed.

The top progress bar shows all three states as counts and proportions. Labels
are written in standard YOLO detection format:

    class_id x_center y_center width height

All coordinates are normalized to [0, 1]. The label directory mirrors any
channel subdirectories under the image directory, preventing filename clashes.
Discarded images are physically removed. Their relative paths and timestamps
are appended to ``discarded_images.log``; collector ``metadata.csv`` is left
unchanged, so downstream code should ignore metadata rows whose image is absent.
"""

from __future__ import annotations

import argparse
import colorsys
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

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

STATUS_POSITIVE = "positive"
STATUS_NEGATIVE = "negative"
STATUS_REMAINING = "remaining"

HEADER_HEIGHT = 82
FOOTER_HEIGHT = 78
SIDE_PANEL_WIDTH = 330
OUTER_MARGIN = 14


@dataclass
class AnnotationBox:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    def normalized(self, image_width: int, image_height: int) -> tuple[float, ...]:
        x1 = float(np.clip(min(self.x1, self.x2), 0.0, image_width))
        y1 = float(np.clip(min(self.y1, self.y2), 0.0, image_height))
        x2 = float(np.clip(max(self.x1, self.x2), 0.0, image_width))
        y2 = float(np.clip(max(self.y1, self.y2), 0.0, image_height))
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        center_x = x1 + 0.5 * width
        center_y = y1 + 0.5 * height
        return (
            center_x / max(1.0, float(image_width)),
            center_y / max(1.0, float(image_height)),
            width / max(1.0, float(image_width)),
            height / max(1.0, float(image_height)),
        )

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def contains(self, point: tuple[float, float]) -> bool:
        x, y = point
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass
class Viewport:
    x: int = 0
    y: int = 0
    width: int = 1
    height: int = 1
    scale: float = 1.0
    image_width: int = 1
    image_height: int = 1

    def contains_screen_point(self, x: int, y: int) -> bool:
        return (
            self.x <= x < self.x + self.width
            and self.y <= y < self.y + self.height
        )

    def screen_to_image(self, x: int, y: int) -> tuple[float, float]:
        image_x = (x - self.x) / max(self.scale, 1e-9)
        image_y = (y - self.y) / max(self.scale, 1e-9)
        return (
            float(np.clip(image_x, 0.0, self.image_width)),
            float(np.clip(image_y, 0.0, self.image_height)),
        )

    def image_to_screen(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(round(self.x + x * self.scale)),
            int(round(self.y + y * self.scale)),
        )


class HatCropAnnotator:
    def __init__(
        self,
        session_dir: Path,
        images_dir: Path,
        labels_dir: Path,
        discard_log: Path,
        class_names: tuple[str, ...],
        window_width: int,
        window_height: int,
        recursive: bool,
        start_mode: str,
    ) -> None:
        self.session_dir = session_dir
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.discard_log = discard_log
        self.class_names = class_names
        self.window_width = max(900, int(window_width))
        self.window_height = max(650, int(window_height))
        self.recursive = recursive
        self.window_name = "Hat Symbol Annotator"

        self.images = self.discover_images()
        if not self.images:
            raise RuntimeError(f"No supported images found under {self.images_dir}")

        self.status_by_image: dict[Path, str] = {
            image_path: self.inspect_status(image_path) for image_path in self.images
        }
        self.index = self.initial_index(start_mode)
        self.selected_class = 0
        self.current_image: Optional[np.ndarray] = None
        self.current_boxes: list[AnnotationBox] = []
        self.current_label_error = ""

        self.viewport = Viewport()
        self.drawing = False
        self.draw_start: Optional[tuple[float, float]] = None
        self.draw_current: Optional[tuple[float, float]] = None
        self.message = ""
        self.message_until_tick = 0
        self.tick = 0
        self.running = True

        self.class_colors = [self.make_class_color(index) for index in range(6)]
        self.load_current_image()

    # ------------------------------------------------------------------
    # Dataset and label persistence
    # ------------------------------------------------------------------

    def discover_images(self) -> list[Path]:
        iterator = self.images_dir.rglob("*") if self.recursive else self.images_dir.glob("*")
        images = [
            path.resolve()
            for path in iterator
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        return sorted(images, key=lambda path: str(path.relative_to(self.images_dir.resolve())))

    def relative_image_path(self, image_path: Path) -> Path:
        return image_path.resolve().relative_to(self.images_dir.resolve())

    def label_path(self, image_path: Path) -> Path:
        return self.labels_dir / self.relative_image_path(image_path).with_suffix(".txt")

    def inspect_status(self, image_path: Path) -> str:
        label_path = self.label_path(image_path)
        if not label_path.exists():
            return STATUS_REMAINING
        try:
            text = label_path.read_text(encoding="utf-8")
        except OSError:
            return STATUS_REMAINING
        if not text.strip():
            return STATUS_NEGATIVE
        valid_rows = 0
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                class_id = int(parts[0])
                values = [float(value) for value in parts[1:]]
            except ValueError:
                continue
            if 0 <= class_id < 6 and all(np.isfinite(values)):
                valid_rows += 1
        return STATUS_POSITIVE if valid_rows > 0 else STATUS_REMAINING

    def initial_index(self, start_mode: str) -> int:
        if start_mode == "last":
            return len(self.images) - 1
        if start_mode == "first-unannotated":
            for index, image_path in enumerate(self.images):
                if self.status_by_image[image_path] == STATUS_REMAINING:
                    return index
        return 0

    def load_boxes(self, image_path: Path, image_width: int, image_height: int) -> tuple[list[AnnotationBox], str]:
        label_path = self.label_path(image_path)
        if not label_path.exists():
            return [], ""
        try:
            text = label_path.read_text(encoding="utf-8")
        except OSError as error:
            return [], f"Could not read label: {error}"
        if not text.strip():
            return [], ""

        boxes: list[AnnotationBox] = []
        problems: list[str] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                problems.append(f"line {line_number}: expected 5 values")
                continue
            try:
                class_id = int(parts[0])
                center_x, center_y, width, height = (
                    float(value) for value in parts[1:]
                )
            except ValueError:
                problems.append(f"line {line_number}: invalid number")
                continue
            if not 0 <= class_id < 6:
                problems.append(f"line {line_number}: class {class_id} outside 0..5")
                continue
            if not all(np.isfinite([center_x, center_y, width, height])):
                problems.append(f"line {line_number}: non-finite coordinate")
                continue
            center_x *= image_width
            center_y *= image_height
            width *= image_width
            height *= image_height
            x1 = float(np.clip(center_x - 0.5 * width, 0.0, image_width))
            y1 = float(np.clip(center_y - 0.5 * height, 0.0, image_height))
            x2 = float(np.clip(center_x + 0.5 * width, 0.0, image_width))
            y2 = float(np.clip(center_y + 0.5 * height, 0.0, image_height))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                problems.append(f"line {line_number}: empty box")
                continue
            boxes.append(AnnotationBox(class_id, x1, y1, x2, y2))
        return boxes, "; ".join(problems[:3])

    @staticmethod
    def atomic_write_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)

    def save_positive(self) -> bool:
        if self.current_image is None or not self.current_boxes:
            return False
        height, width = self.current_image.shape[:2]
        lines: list[str] = []
        valid_boxes: list[AnnotationBox] = []
        for box in self.current_boxes:
            center_x, center_y, box_width, box_height = box.normalized(width, height)
            if box_width <= 0.0 or box_height <= 0.0:
                continue
            lines.append(
                f"{box.class_id} {center_x:.8f} {center_y:.8f} "
                f"{box_width:.8f} {box_height:.8f}"
            )
            valid_boxes.append(box)
        if not valid_boxes:
            return False
        self.current_boxes = valid_boxes
        image_path = self.images[self.index]
        self.atomic_write_text(self.label_path(image_path), "\n".join(lines) + "\n")
        self.status_by_image[image_path] = STATUS_POSITIVE
        self.current_label_error = ""
        return True

    def mark_negative(self) -> None:
        image_path = self.images[self.index]
        self.current_boxes.clear()
        self.atomic_write_text(self.label_path(image_path), "")
        self.status_by_image[image_path] = STATUS_NEGATIVE
        self.current_label_error = ""
        self.set_message("Marked explicit negative")

    def reset_unannotated(self) -> None:
        image_path = self.images[self.index]
        label_path = self.label_path(image_path)
        try:
            label_path.unlink(missing_ok=True)
        except OSError as error:
            self.set_message(f"Could not remove label: {error}", long=True)
            return
        self.current_boxes.clear()
        self.status_by_image[image_path] = STATUS_REMAINING
        self.current_label_error = ""
        self.set_message("Returned to remaining/unannotated")

    def discard_current(self) -> None:
        if not self.images:
            return
        image_path = self.images[self.index]
        label_path = self.label_path(image_path)
        relative_path = self.relative_image_path(image_path)
        try:
            image_path.unlink()
            label_path.unlink(missing_ok=True)
            self.discard_log.parent.mkdir(parents=True, exist_ok=True)
            with self.discard_log.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"{datetime.now().astimezone().isoformat(timespec='seconds')}\t"
                    f"{relative_path.as_posix()}\n"
                )
        except OSError as error:
            self.set_message(f"Delete failed: {error}", long=True)
            return

        self.status_by_image.pop(image_path, None)
        self.images.pop(self.index)
        self.set_message(f"Deleted {relative_path.as_posix()}", long=True)
        if not self.images:
            self.current_image = None
            self.current_boxes.clear()
            self.running = False
            return
        self.index = min(self.index, len(self.images) - 1)
        self.load_current_image()

    # ------------------------------------------------------------------
    # Current image and navigation
    # ------------------------------------------------------------------

    def load_current_image(self) -> None:
        if not self.images:
            self.current_image = None
            self.current_boxes.clear()
            return
        image_path = self.images[self.index]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            self.current_image = np.zeros((640, 640, 3), dtype=np.uint8)
            self.current_boxes = []
            self.current_label_error = "Image could not be decoded; press D to discard"
            self.status_by_image[image_path] = STATUS_REMAINING
            return
        self.current_image = image
        height, width = image.shape[:2]
        self.current_boxes, self.current_label_error = self.load_boxes(
            image_path, width, height
        )
        self.drawing = False
        self.draw_start = None
        self.draw_current = None

    def move(self, delta: int) -> None:
        if not self.images:
            return
        self.index = int(np.clip(self.index + delta, 0, len(self.images) - 1))
        self.load_current_image()

    def move_next_after_annotation(self) -> None:
        if not self.images:
            return
        status = self.status_by_image[self.images[self.index]]
        if status == STATUS_REMAINING:
            self.set_message("Current image is still unannotated; use N or draw a box")
            return
        if self.index < len(self.images) - 1:
            self.index += 1
            self.load_current_image()
        else:
            self.set_message("Reached the last image")

    def jump_first_remaining(self) -> None:
        if not self.images:
            return
        total = len(self.images)
        for offset in range(total):
            candidate_index = (self.index + offset) % total
            candidate = self.images[candidate_index]
            if self.status_by_image[candidate] == STATUS_REMAINING:
                self.index = candidate_index
                self.load_current_image()
                self.set_message("Jumped to remaining image")
                return
        self.set_message("No remaining images")

    def remove_last_box(self) -> None:
        if not self.current_boxes:
            self.set_message("No boxes to remove")
            return
        self.current_boxes.pop()
        if self.current_boxes:
            self.save_positive()
        else:
            self.reset_unannotated()
        self.set_message("Removed last box")

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    @staticmethod
    def make_class_color(class_id: int) -> tuple[int, int, int]:
        hue = (class_id / 6.0) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.78, 1.0)
        return int(blue * 255), int(green * 255), int(red * 255)

    def progress_counts(self) -> Counter:
        return Counter(self.status_by_image.get(path, STATUS_REMAINING) for path in self.images)

    def draw_progress_header(self, canvas: np.ndarray) -> None:
        counts = self.progress_counts()
        total = max(1, len(self.images))
        positive = counts[STATUS_POSITIVE]
        negative = counts[STATUS_NEGATIVE]
        remaining = counts[STATUS_REMAINING]

        text = (
            f"POSITIVE {positive} ({100.0 * positive / total:.1f}%)   |   "
            f"NEGATIVE {negative} ({100.0 * negative / total:.1f}%)   |   "
            f"REMAINING {remaining} ({100.0 * remaining / total:.1f}%)"
        )
        cv2.putText(
            canvas, text, (OUTER_MARGIN, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (245, 245, 245), 2, cv2.LINE_AA,
        )

        bar_x = OUTER_MARGIN
        bar_y = 38
        bar_width = self.window_width - 2 * OUTER_MARGIN
        bar_height = 27
        cv2.rectangle(
            canvas, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
            (70, 70, 70), 1,
        )
        segments = (
            (positive, (40, 190, 60), "POS"),
            (negative, (220, 145, 35), "NEG"),
            (remaining, (95, 95, 95), "REM"),
        )
        cursor = bar_x
        used = 0
        for segment_index, (count, color, short_name) in enumerate(segments):
            if segment_index == len(segments) - 1:
                segment_width = bar_width - used
            else:
                segment_width = int(round(bar_width * count / total))
                used += segment_width
            if segment_width <= 0:
                continue
            cv2.rectangle(
                canvas,
                (cursor, bar_y),
                (cursor + segment_width, bar_y + bar_height),
                color,
                -1,
            )
            if segment_width >= 64:
                cv2.putText(
                    canvas,
                    f"{short_name} {count}",
                    (cursor + 7, bar_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            cursor += segment_width

    def compute_viewport(self) -> Viewport:
        assert self.current_image is not None
        image_height, image_width = self.current_image.shape[:2]
        available_x = OUTER_MARGIN
        available_y = HEADER_HEIGHT + OUTER_MARGIN
        available_width = self.window_width - SIDE_PANEL_WIDTH - 3 * OUTER_MARGIN
        available_height = (
            self.window_height - HEADER_HEIGHT - FOOTER_HEIGHT - 2 * OUTER_MARGIN
        )
        scale = min(
            available_width / max(1, image_width),
            available_height / max(1, image_height),
        )
        display_width = max(1, int(round(image_width * scale)))
        display_height = max(1, int(round(image_height * scale)))
        x = available_x + max(0, (available_width - display_width) // 2)
        y = available_y + max(0, (available_height - display_height) // 2)
        return Viewport(
            x=x,
            y=y,
            width=display_width,
            height=display_height,
            scale=scale,
            image_width=image_width,
            image_height=image_height,
        )

    def draw_image_and_boxes(self, canvas: np.ndarray) -> None:
        assert self.current_image is not None
        self.viewport = self.compute_viewport()
        resized = cv2.resize(
            self.current_image,
            (self.viewport.width, self.viewport.height),
            interpolation=(
                cv2.INTER_AREA
                if self.viewport.scale < 1.0
                else cv2.INTER_LINEAR
            ),
        )
        x, y = self.viewport.x, self.viewport.y
        canvas[y:y + self.viewport.height, x:x + self.viewport.width] = resized
        cv2.rectangle(
            canvas,
            (x - 1, y - 1),
            (x + self.viewport.width, y + self.viewport.height),
            (180, 180, 180),
            1,
        )

        for box_index, box in enumerate(self.current_boxes):
            color = self.class_colors[box.class_id]
            p1 = self.viewport.image_to_screen(box.x1, box.y1)
            p2 = self.viewport.image_to_screen(box.x2, box.y2)
            cv2.rectangle(canvas, p1, p2, color, 2, cv2.LINE_AA)
            label = f"{box.class_id + 1}:{self.class_names[box.class_id]} #{box_index + 1}"
            label_size, baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
            )
            label_x = p1[0]
            label_y = max(HEADER_HEIGHT + 3, p1[1] - 5)
            cv2.rectangle(
                canvas,
                (label_x, label_y - label_size[1] - baseline - 3),
                (label_x + label_size[0] + 5, label_y + baseline),
                color,
                -1,
            )
            cv2.putText(
                canvas, label, (label_x + 2, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA,
            )

        if self.drawing and self.draw_start is not None and self.draw_current is not None:
            x1 = min(self.draw_start[0], self.draw_current[0])
            y1 = min(self.draw_start[1], self.draw_current[1])
            x2 = max(self.draw_start[0], self.draw_current[0])
            y2 = max(self.draw_start[1], self.draw_current[1])
            p1 = self.viewport.image_to_screen(x1, y1)
            p2 = self.viewport.image_to_screen(x2, y2)
            cv2.rectangle(
                canvas, p1, p2, self.class_colors[self.selected_class],
                2, cv2.LINE_AA,
            )

        status = self.status_by_image[self.images[self.index]]
        if status == STATUS_NEGATIVE:
            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (x, y),
                (x + self.viewport.width, y + 54),
                (30, 80, 150),
                -1,
            )
            cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
            cv2.putText(
                canvas, "EXPLICIT NEGATIVE: no target symbols", (x + 12, y + 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA,
            )

    def draw_side_panel(self, canvas: np.ndarray) -> None:
        panel_x = self.window_width - SIDE_PANEL_WIDTH - OUTER_MARGIN
        panel_y = HEADER_HEIGHT + OUTER_MARGIN
        panel_width = SIDE_PANEL_WIDTH
        panel_height = self.window_height - HEADER_HEIGHT - FOOTER_HEIGHT - 2 * OUTER_MARGIN
        cv2.rectangle(
            canvas,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (45, 45, 45),
            -1,
        )

        image_path = self.images[self.index]
        status = self.status_by_image[image_path]
        status_color = {
            STATUS_POSITIVE: (60, 220, 80),
            STATUS_NEGATIVE: (235, 165, 50),
            STATUS_REMAINING: (180, 180, 180),
        }[status]
        cv2.putText(
            canvas,
            f"IMAGE {self.index + 1} / {len(self.images)}",
            (panel_x + 14, panel_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            status.upper(),
            (panel_x + 14, panel_y + 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            status_color,
            2,
            cv2.LINE_AA,
        )
        relative_name = self.relative_image_path(image_path).as_posix()
        self.draw_wrapped_text(
            canvas,
            relative_name,
            panel_x + 14,
            panel_y + 82,
            panel_width - 28,
            line_height=20,
            font_scale=0.43,
            color=(215, 215, 215),
            max_lines=3,
        )

        class_start_y = panel_y + 160
        cv2.putText(
            canvas,
            "CLASSES",
            (panel_x + 14, class_start_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        for class_id, class_name in enumerate(self.class_names):
            row_y = class_start_y + 34 + class_id * 42
            selected = class_id == self.selected_class
            color = self.class_colors[class_id]
            if selected:
                cv2.rectangle(
                    canvas,
                    (panel_x + 8, row_y - 25),
                    (panel_x + panel_width - 8, row_y + 9),
                    (75, 75, 75),
                    -1,
                )
            cv2.rectangle(
                canvas,
                (panel_x + 15, row_y - 18),
                (panel_x + 37, row_y + 4),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                f"{class_id + 1}  {class_name}",
                (panel_x + 47, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.49,
                (255, 255, 255) if selected else (215, 215, 215),
                2 if selected else 1,
                cv2.LINE_AA,
            )

        controls_y = class_start_y + 34 + len(self.class_names) * 42 + 20
        controls = [
            "L-drag: add box",
            "R-click: delete box",
            "N: negative + next",
            "Enter: completed + next",
            "P / [: previous (edit labels)",
            "] : next",
            "U/C: return unannotated",
            "D/Delete: delete image",
            "F: first remaining",
            "Q/Esc: quit",
        ]
        for line_index, line in enumerate(controls):
            cv2.putText(
                canvas,
                line,
                (panel_x + 14, controls_y + line_index * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (190, 190, 190),
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def draw_wrapped_text(
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        max_width: int,
        line_height: int,
        font_scale: float,
        color: tuple[int, int, int],
        max_lines: int,
    ) -> None:
        words = text.replace("/", "/ ").split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = word if not current else current + " " + word
            width = cv2.getTextSize(
                candidate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )[0][0]
            if width <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
            if len(lines) >= max_lines:
                break
        if current and len(lines) < max_lines:
            lines.append(current)
        if len(lines) == max_lines and words:
            lines[-1] = lines[-1][: max(1, len(lines[-1]) - 3)] + "..."
        for index, line in enumerate(lines):
            cv2.putText(
                canvas, line, (x, y + index * line_height),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA,
            )

    def draw_footer(self, canvas: np.ndarray) -> None:
        footer_y = self.window_height - FOOTER_HEIGHT
        cv2.rectangle(
            canvas,
            (0, footer_y),
            (self.window_width, self.window_height),
            (25, 25, 25),
            -1,
        )
        selected_text = (
            f"Selected class {self.selected_class + 1}: "
            f"{self.class_names[self.selected_class]} | boxes: {len(self.current_boxes)}"
        )
        cv2.putText(
            canvas,
            selected_text,
            (OUTER_MARGIN, footer_y + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57,
            self.class_colors[self.selected_class],
            2,
            cv2.LINE_AA,
        )
        if self.current_label_error:
            message = "LABEL WARNING: " + self.current_label_error
            color = (80, 80, 255)
        elif self.message and self.tick <= self.message_until_tick:
            message = self.message
            color = (80, 230, 255)
        else:
            message = (
                "Draw at least one symbol for positive; press N only after reviewing "
                "an image with none of the six symbols."
            )
            color = (185, 185, 185)
        cv2.putText(
            canvas,
            message[:180],
            (OUTER_MARGIN, footer_y + 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )

    def render(self) -> np.ndarray:
        canvas = np.full(
            (self.window_height, self.window_width, 3), 30, dtype=np.uint8
        )
        self.draw_progress_header(canvas)
        if self.current_image is not None:
            self.draw_image_and_boxes(canvas)
            self.draw_side_panel(canvas)
            self.draw_footer(canvas)
        return canvas

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    def set_message(self, message: str, long: bool = False) -> None:
        self.message = message
        self.message_until_tick = self.tick + (240 if long else 120)

    def mouse_callback(self, event: int, x: int, y: int, flags: int, userdata: object) -> None:
        del flags, userdata
        if self.current_image is None:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.viewport.contains_screen_point(x, y):
                return
            self.drawing = True
            self.draw_start = self.viewport.screen_to_image(x, y)
            self.draw_current = self.draw_start
            return

        if event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.draw_current = self.viewport.screen_to_image(x, y)
            return

        if event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.draw_current = self.viewport.screen_to_image(x, y)
            start = self.draw_start
            end = self.draw_current
            self.drawing = False
            self.draw_start = None
            self.draw_current = None
            if start is None or end is None:
                return
            x1, x2 = sorted((start[0], end[0]))
            y1, y2 = sorted((start[1], end[1]))
            if x2 - x1 < 4.0 or y2 - y1 < 4.0:
                self.set_message("Box is too small")
                return
            self.current_boxes.append(
                AnnotationBox(self.selected_class, x1, y1, x2, y2)
            )
            self.save_positive()
            self.set_message(
                f"Saved {self.class_names[self.selected_class]} box"
            )
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            if not self.viewport.contains_screen_point(x, y):
                return
            point = self.viewport.screen_to_image(x, y)
            candidates = [
                (box.area, index)
                for index, box in enumerate(self.current_boxes)
                if box.contains(point)
            ]
            if not candidates:
                self.set_message("No box under pointer")
                return
            _, box_index = min(candidates)
            removed = self.current_boxes.pop(box_index)
            if self.current_boxes:
                self.save_positive()
            else:
                self.reset_unannotated()
            self.set_message(
                f"Removed {self.class_names[removed.class_id]} box"
            )

    @staticmethod
    def is_previous_key(key: int) -> bool:
        ascii_key = key & 0xFF
        return (
            key in {81, 2424832, 65361, ord("[")}
            or ascii_key in (ord("p"), ord("P"))
        )

    @staticmethod
    def is_right_key(key: int) -> bool:
        return key in {83, 2555904, 65363, ord("]")}

    @staticmethod
    def is_delete_key(key: int) -> bool:
        return key in {3014656, 65535, 127, ord("d"), ord("D")}

    def handle_key(self, key: int) -> None:
        if key < 0:
            return
        ascii_key = key & 0xFF
        if ascii_key in (27, ord("q"), ord("Q")):
            self.running = False
            return
        if ord("1") <= ascii_key <= ord("6"):
            self.selected_class = ascii_key - ord("1")
            self.set_message(
                f"Selected {self.class_names[self.selected_class]}"
            )
            return
        if self.is_previous_key(key):
            self.move(-1)
            return
        if self.is_right_key(key):
            self.move(1)
            return
        if ascii_key in (ord("n"), ord("N")):
            self.mark_negative()
            self.move_next_after_annotation()
            return
        if ascii_key in (13, 10):
            self.move_next_after_annotation()
            return
        if ascii_key in (ord("f"), ord("F")):
            self.jump_first_remaining()
            return
        if ascii_key in (ord("u"), ord("U"), ord("c"), ord("C")):
            self.reset_unannotated()
            return
        if ascii_key in (8, ord("z"), ord("Z")):
            self.remove_last_box()
            return
        if self.is_delete_key(key):
            self.discard_current()
            return

    def run(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.window_width, self.window_height)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        print(f"[DATASET] session={self.session_dir.resolve()}")
        print(f"[IMAGES]  {self.images_dir.resolve()} ({len(self.images)} files)")
        print(f"[LABELS]  {self.labels_dir.resolve()}")
        print(f"[DISCARD] {self.discard_log.resolve()}")
        print("[CLASSES]")
        for class_id, class_name in enumerate(self.class_names):
            print(f"  {class_id}: {class_name}")

        try:
            while self.running and self.images:
                self.tick += 1
                canvas = self.render()
                cv2.imshow(self.window_name, canvas)
                key = cv2.waitKeyEx(16)
                self.handle_key(key)
        finally:
            cv2.destroyAllWindows()
            counts = self.progress_counts() if self.images else Counter()
            print(
                "[DONE] "
                f"positive={counts[STATUS_POSITIVE]} "
                f"negative={counts[STATUS_NEGATIVE]} "
                f"remaining={counts[STATUS_REMAINING]} "
                f"current_total={len(self.images)}"
            )


def resolve_dataset_paths(
    dataset_path: Path,
    labels_override: Optional[Path],
    discard_override: Optional[Path],
) -> tuple[Path, Path, Path, Path]:
    dataset_path = dataset_path.expanduser().resolve()
    if (dataset_path / "images").is_dir():
        session_dir = dataset_path
        images_dir = dataset_path / "images"
        labels_dir = (
            labels_override.expanduser().resolve()
            if labels_override is not None
            else dataset_path / "labels"
        )
        discard_log = (
            discard_override.expanduser().resolve()
            if discard_override is not None
            else dataset_path / "discarded_images.log"
        )
        return session_dir, images_dir, labels_dir, discard_log

    if dataset_path.is_dir():
        images_dir = dataset_path
        session_dir = dataset_path.parent if dataset_path.name == "images" else dataset_path
        labels_dir = (
            labels_override.expanduser().resolve()
            if labels_override is not None
            else (
                dataset_path.parent / "labels"
                if dataset_path.name == "images"
                else dataset_path / "labels"
            )
        )
        discard_log = (
            discard_override.expanduser().resolve()
            if discard_override is not None
            else session_dir / "discarded_images.log"
        )
        return session_dir, images_dir, labels_dir, discard_log

    raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")


def parse_class_names(raw: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if len(names) != 6:
        raise argparse.ArgumentTypeError(
            f"Exactly six comma-separated class names are required; received {len(names)}"
        )
    if len(set(names)) != 6:
        raise argparse.ArgumentTypeError("All six class names must be unique")
    return names


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive six-class YOLO annotator for collected hat crops."
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help=(
            "Collector session directory containing images/, or the images "
            "directory itself."
        ),
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help="Override the YOLO label output directory.",
    )
    parser.add_argument(
        "--discard-log",
        type=Path,
        default=None,
        help="Override the log receiving permanently deleted image paths.",
    )
    parser.add_argument(
        "--classes",
        type=parse_class_names,
        default=DEFAULT_CLASSES,
        help=(
            "Exactly six comma-separated class names. Default: "
            + ",".join(DEFAULT_CLASSES)
        ),
    )
    parser.add_argument(
        "--window-width", type=int, default=1450,
        help="Annotation UI canvas width.",
    )
    parser.add_argument(
        "--window-height", type=int, default=930,
        help="Annotation UI canvas height.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not scan camera subdirectories recursively.",
    )
    parser.add_argument(
        "--start",
        choices=("first-unannotated", "first", "last"),
        default="first-unannotated",
        help="Initial image selection.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    session_dir, images_dir, labels_dir, discard_log = resolve_dataset_paths(
        args.dataset, args.labels_dir, args.discard_log
    )
    class_names = tuple(args.classes)
    annotator = HatCropAnnotator(
        session_dir=session_dir,
        images_dir=images_dir,
        labels_dir=labels_dir,
        discard_log=discard_log,
        class_names=class_names,
        window_width=args.window_width,
        window_height=args.window_height,
        recursive=not args.no_recursive,
        start_mode=args.start,
    )
    annotator.run()


if __name__ == "__main__":
    main()
