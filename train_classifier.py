from pathlib import Path
import argparse
import shutil

from custom_ultralytics_patch import patch_ultralytics
from ultralytics import YOLO

patch_ultralytics()

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "datasets"
CLASSIFIER_ROOT = DATASET_ROOT / "classifier"
DEFAULT_MODEL = ROOT / "configs" / "custom_brain_tumor_cls.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def has_images(path: Path) -> bool:
    return path.exists() and any(
        image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
        for image_path in path.rglob("*")
    )


def ensure_classifier_layout() -> Path:
    """Create a YOLO classification folder view from Training/Testing folders."""
    mapping = {
        DATASET_ROOT / "Training": CLASSIFIER_ROOT / "train",
        DATASET_ROOT / "Testing": CLASSIFIER_ROOT / "val",
    }

    for source_root, split_root in mapping.items():
        if not source_root.exists():
            raise FileNotFoundError(f"Missing classifier source folder: {source_root}")

        split_root.mkdir(parents=True, exist_ok=True)
        for class_dir in source_root.iterdir():
            if not class_dir.is_dir():
                continue

            link_path = split_root / class_dir.name
            if has_images(link_path):
                continue
            if link_path.exists() or link_path.is_symlink():
                if link_path.is_symlink() or link_path.is_file():
                    link_path.unlink()
                else:
                    shutil.rmtree(link_path)

            try:
                link_path.symlink_to(class_dir.resolve(), target_is_directory=True)
            except OSError:
                shutil.copytree(class_dir, link_path)

            if not has_images(link_path):
                if link_path.exists() or link_path.is_symlink():
                    if link_path.is_symlink() or link_path.is_file():
                        link_path.unlink()
                    else:
                        shutil.rmtree(link_path)
                shutil.copytree(class_dir, link_path)

    return CLASSIFIER_ROOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the custom LSCHN brain tumor type classifier.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Classifier model YAML")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--name", default="custom_brain_tumor_classifier")
    args = parser.parse_args()

    data_dir = ensure_classifier_layout()

    model = YOLO(args.model)
    model.train(
        data=str(data_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=str(ROOT / "runs" / "classify"),
        name=args.name,
    )
