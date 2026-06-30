from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from roboflow import Roboflow


# =============================================================================
# Dataset configuration
# =============================================================================

ROBOFLOW_WORKSPACE = "titulacin"
ROBOFLOW_PROJECT = "person-detection-9a6mk"
ROBOFLOW_VERSION = 16
ROBOFLOW_EXPORT_FORMAT = "yolov26"

DATASETS_ROOT = Path("../dataset")
DATASET_DIRECTORY = DATASETS_ROOT / "person_detection_v16"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# =============================================================================
# Dataset object
# =============================================================================

@dataclass(frozen=True)
class PersonDetectionDataset:
    root: Path
    yaml_path: Path

    train_images: Path
    train_labels: Path

    val_images: Path
    val_labels: Path

    test_images: Path | None
    test_labels: Path | None

    class_names: dict[int, str]

    train_image_count: int
    train_label_count: int

    val_image_count: int
    val_label_count: int

    test_image_count: int
    test_label_count: int

    @property
    def number_of_classes(self) -> int:
        return len(self.class_names)

    def print_summary(self) -> None:
        print("\nDataset ready")
        print("=" * 70)
        print(f"Root:        {self.root}")
        print(f"YAML:        {self.yaml_path}")
        print(f"Classes:     {self.class_names}")
        print(f"Train:       {self.train_image_count} images, "
              f"{self.train_label_count} label files")
        print(f"Validation:  {self.val_image_count} images, "
              f"{self.val_label_count} label files")
        print(f"Test:        {self.test_image_count} images, "
              f"{self.test_label_count} label files")
        print("=" * 70)


# =============================================================================
# Helpers
# =============================================================================

def count_images(directory: Path | None) -> int:
    if directory is None or not directory.exists():
        return 0

    return sum(
        1
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def count_labels(directory: Path | None) -> int:
    if directory is None or not directory.exists():
        return 0

    return sum(1 for path in directory.rglob("*.txt") if path.is_file())


def validate_label_file(label_path: Path) -> list[str]:
    """
    Validate one Ultralytics object-detection label file.

    Each non-empty line must have:

        class_id x_center y_center width height

    Coordinates must be normalized to [0, 1].
    """

    errors: list[str] = []

    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        lines = label_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()

        # Empty label files are valid negative samples.
        if not line:
            continue

        values = line.split()

        if len(values) != 5:
            errors.append(
                f"{label_path}:{line_number}: expected 5 values, "
                f"found {len(values)}"
            )
            continue

        try:
            class_value = float(values[0])
            x_center, y_center, width, height = map(float, values[1:])
        except ValueError:
            errors.append(
                f"{label_path}:{line_number}: contains non-numeric values"
            )
            continue

        class_id = int(class_value)

        if class_value != class_id:
            errors.append(
                f"{label_path}:{line_number}: class ID must be an integer"
            )

        # This dataset must contain only the single person class: class 0.
        if class_id != 0:
            errors.append(
                f"{label_path}:{line_number}: unexpected class ID {class_id}; "
                f"expected 0"
            )

        coordinates = {
            "x_center": x_center,
            "y_center": y_center,
            "width": width,
            "height": height,
        }

        for coordinate_name, value in coordinates.items():
            if not 0.0 <= value <= 1.0:
                errors.append(
                    f"{label_path}:{line_number}: "
                    f"{coordinate_name}={value} is outside [0, 1]"
                )

        if width <= 0.0 or height <= 0.0:
            errors.append(
                f"{label_path}:{line_number}: "
                f"box width and height must be greater than zero"
            )

    return errors


def validate_all_labels(dataset_root: Path) -> None:
    label_directories = [
        dataset_root / "train" / "labels",
        dataset_root / "valid" / "labels",
        dataset_root / "test" / "labels",
    ]

    all_errors: list[str] = []

    for label_directory in label_directories:
        if not label_directory.exists():
            continue

        for label_path in label_directory.rglob("*.txt"):
            all_errors.extend(validate_label_file(label_path))

            # Avoid printing hundreds of errors from a broken export.
            if len(all_errors) >= 50:
                break

        if len(all_errors) >= 50:
            break

    if all_errors:
        error_text = "\n".join(all_errors)
        raise ValueError(
            "Invalid YOLO annotations were found.\n"
            f"First {len(all_errors)} errors:\n{error_text}"
        )


def normalize_dataset_yaml(dataset_root: Path) -> Path:
    """
    Replace the downloaded YAML with a simple, portable Ultralytics config.

    We rename the original class 'Persona' to 'person'. This changes only the
    displayed class name; all annotation class IDs remain 0.
    """

    yaml_path = dataset_root / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Roboflow export did not contain data.yaml: {yaml_path}"
        )

    train_images = dataset_root / "train" / "images"
    val_images = dataset_root / "valid" / "images"
    test_images = dataset_root / "test" / "images"

    if not train_images.exists():
        raise FileNotFoundError(
            f"Training image directory is missing: {train_images}"
        )

    if not val_images.exists():
        raise FileNotFoundError(
            f"Validation image directory is missing: {val_images}"
        )

    config: dict[str, object] = {
        # Use an absolute root to avoid path problems when training is launched
        # from a different working directory.
        "path": dataset_root.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "names": {
            0: "person",
        },
    }

    if test_images.exists():
        config["test"] = "test/images"

    yaml_path.write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    return yaml_path.resolve()


# =============================================================================
# Download and construct dataset
# =============================================================================

def prepare_person_dataset(
    overwrite: bool = False,
) -> PersonDetectionDataset:
    api_key = os.environ.get("ROBOFLOW_API_KEY")

    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY is not set.\n"
            "Set it as an environment variable before running this script."
        )

    DATASETS_ROOT.mkdir(parents=True, exist_ok=True)

    print(
        f"Connecting to Roboflow project "
        f"{ROBOFLOW_WORKSPACE}/{ROBOFLOW_PROJECT}, "
        f"version {ROBOFLOW_VERSION}..."
    )

    roboflow = Roboflow(api_key=api_key)

    project = roboflow.workspace(
        ROBOFLOW_WORKSPACE
    ).project(
        ROBOFLOW_PROJECT
    )

    version = project.version(ROBOFLOW_VERSION)

    print(
        f"Downloading dataset in {ROBOFLOW_EXPORT_FORMAT!r} format "
        f"to {DATASET_DIRECTORY.resolve()}..."
    )

    downloaded_dataset = version.download(
        model_format=ROBOFLOW_EXPORT_FORMAT,
        location=str(DATASET_DIRECTORY),
        overwrite=overwrite,
    )

    dataset_root = Path(downloaded_dataset.location).resolve()

    yaml_path = normalize_dataset_yaml(dataset_root)
    validate_all_labels(dataset_root)

    train_images = dataset_root / "train" / "images"
    train_labels = dataset_root / "train" / "labels"

    val_images = dataset_root / "valid" / "images"
    val_labels = dataset_root / "valid" / "labels"

    possible_test_images = dataset_root / "test" / "images"
    possible_test_labels = dataset_root / "test" / "labels"

    test_images = (
        possible_test_images
        if possible_test_images.exists()
        else None
    )
    test_labels = (
        possible_test_labels
        if possible_test_labels.exists()
        else None
    )

    dataset = PersonDetectionDataset(
        root=dataset_root,
        yaml_path=yaml_path,

        train_images=train_images,
        train_labels=train_labels,

        val_images=val_images,
        val_labels=val_labels,

        test_images=test_images,
        test_labels=test_labels,

        class_names={0: "person"},

        train_image_count=count_images(train_images),
        train_label_count=count_labels(train_labels),

        val_image_count=count_images(val_images),
        val_label_count=count_labels(val_labels),

        test_image_count=count_images(test_images),
        test_label_count=count_labels(test_labels),
    )

    dataset.print_summary()
    return dataset


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    person_dataset = prepare_person_dataset(overwrite=False)

    # This is the path that will later be supplied to:
    #
    # model.train(data=str(person_dataset.yaml_path), ...)
    #
    print(f"\nTraining YAML argument:\n{person_dataset.yaml_path}")