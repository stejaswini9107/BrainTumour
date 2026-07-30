import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "yolov8n-seg.pt"
DEFAULT_DATA = ROOT / "configs" / "brain_tumor.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a fast YOLOv8 segmentation baseline.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default="baseline_yolov8n_seg")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=str(ROOT / "runs" / "segment"),
        name=args.name,
    )
