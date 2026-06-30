from multiprocessing import freeze_support
from pathlib import Path

from ultralytics import YOLO


DATA_YAML = Path(
    r"../dataset/data.yaml"
)


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    model = YOLO("yolo26n.pt")

    model.train(
        data=str(DATA_YAML),
    

        epochs=100,
        imgsz=640,

        batch=16,
        device=0,
        amp=True,

        workers=4,

        cache=False,
        patience=20,
        project="runs",
        name="yolo26n_person",
    )


if __name__ == "__main__":
    freeze_support()
    main()