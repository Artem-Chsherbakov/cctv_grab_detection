from multiprocessing import freeze_support
from pathlib import Path

from ultralytics import YOLO


DATA_YAML = Path(
    r"../dataset/data.yaml"
)
HELMET_CLASS_ID = 1

def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    model = YOLO("yolo26n.pt")

    model.train(
        data=str(DATA_YAML),
        classes=[HELMET_CLASS_ID],
        single_cls=False,
        epochs=100,
        imgsz=640,
        
        batch=32,
        device=0,
        amp=True,

        workers=4,

        cache=False,
        patience=20,
        project="runs",
        name="yolo26n_hhat",
    )


if __name__ == "__main__":
    freeze_support()
    main()