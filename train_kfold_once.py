import argparse
from pathlib import Path

from custom_ultralytics_patch import patch_ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train one YOLO K-fold run.")
    parser.add_argument("--task", required=True, choices=["detect", "segment", "classify"])
    parser.add_argument("--model", required=True, help="Model YAML or .pt")
    parser.add_argument("--data", required=True, help="Fold data YAML for detect/segment, fold folder for classify")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default=str(ROOT / "runs" / "kfold"))
    parser.add_argument("--pretrained", default="", help="Optional weights to load after constructing YAML model")
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    patch_ultralytics()

    model = YOLO(args.model)
    if args.pretrained:
        pretrained = Path(args.pretrained)
        if pretrained.exists():
            model.load(str(pretrained))
        else:
            raise FileNotFoundError(f"Pretrained weights not found: {pretrained}")

    model.train(
        data=args.data,
        task=args.task,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        device=args.device,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
