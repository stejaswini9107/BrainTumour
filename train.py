from pathlib import Path
import argparse

from custom_ultralytics_patch import patch_ultralytics
from ultralytics import YOLO
import yaml

patch_ultralytics()

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "configs" / "custom_brain_tumor.yaml"
DEFAULT_DATA = ROOT / "configs" / "brain_tumor.yaml"
DEFAULT_PRETRAINED = ROOT / "yolov8n-seg.pt"


def has_segmentation_labels(label_dir):
    if not label_dir.exists():
        return False

    for label_path in label_dir.glob("*.txt"):
        for line in label_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) > 5 and len(parts[1:]) % 2 == 0:
                return True

    return False


def labels_dir_from_data_yaml(data_yaml):
    data_yaml = Path(data_yaml)
    with data_yaml.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)

    dataset_root = Path(data.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = (ROOT / dataset_root).resolve()

    train_images = Path(data["train"])
    if train_images.is_absolute():
        train_dir = train_images
    else:
        train_dir = dataset_root / train_images

    parts = list(train_dir.parts)
    if "images" not in parts:
        raise ValueError(f"Could not infer label path from train image path: {train_dir}")

    parts[parts.index("images")] = "labels"
    return Path(*parts)


def validate_segmentation_labels(data_yaml):
    label_dir = labels_dir_from_data_yaml(data_yaml)
    if not has_segmentation_labels(label_dir):
        raise ValueError(
            f"Segmentation training needs polygon mask labels, but {label_dir} "
            "does not appear to contain YOLO polygon labels. Use a segmentation YAML "
            "with labels formatted as: class x1 y1 x2 y2 x3 y3 ..."
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the custom brain tumor segmentation/detection architecture.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Model YAML for the custom architecture")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Dataset YAML")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default="custom_brain_tumor_segmenter")
    parser.add_argument(
        "--pretrained",
        default=str(DEFAULT_PRETRAINED),
        help="YOLO segmentation weights used for partial transfer learning. Use '' to disable.",
    )
    args = parser.parse_args()

    validate_segmentation_labels(args.data)

    model = YOLO(args.model)
    if args.pretrained:
        pretrained_path = Path(args.pretrained)
        if pretrained_path.exists():
            model.load(str(pretrained_path))
        else:
            print(f"Pretrained weights not found, training from scratch: {pretrained_path}")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=str(ROOT / "runs" / "segment"),
        name=args.name,
    )
