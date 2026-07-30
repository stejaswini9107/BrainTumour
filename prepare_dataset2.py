import argparse
import shutil
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DEFAULT_ROOT = ROOT / "datasets" / "DATASET"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def mask_to_yolo_polygons(mask, min_area=8.0, simplify=0.002):
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    height, width = binary.shape
    lines = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        if simplify:
            epsilon = simplify * cv2.arcLength(contour, True)
            contour = cv2.approxPolyDP(contour, epsilon, True)
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue

        coords = []
        for x, y in points:
            coords.append(f"{min(max(float(x) / width, 0.0), 1.0):.6f}")
            coords.append(f"{min(max(float(y) / height, 0.0), 1.0):.6f}")
        lines.append("0 " + " ".join(coords))
    return lines


def convert_segmentation(dataset_root, min_area, simplify):
    source_root = dataset_root / "Segmentation"
    output_root = dataset_root / "segmentation_yolo"
    image_out = output_root / "images" / "val"
    label_out = output_root / "labels" / "val"
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    images = 0
    masks = 0
    empty_labels = 0
    for tumor_dir in sorted(path for path in source_root.iterdir() if path.is_dir()):
        prefix = tumor_dir.name.lower().replace(" ", "_")
        for image_path in sorted(tumor_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS or image_path.stem.endswith("_mask"):
                continue

            mask_path = image_path.with_name(f"{image_path.stem}_mask.png")
            output_stem = f"{prefix}_{image_path.stem}"
            shutil.copy2(image_path, image_out / f"{output_stem}{image_path.suffix.lower()}")
            images += 1

            label_path = label_out / f"{output_stem}.txt"
            if not mask_path.exists():
                label_path.write_text("", encoding="utf-8")
                empty_labels += 1
                continue

            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                label_path.write_text("", encoding="utf-8")
                empty_labels += 1
                continue

            lines = mask_to_yolo_polygons(mask, min_area=min_area, simplify=simplify)
            label_path.write_text("\n".join(lines), encoding="utf-8")
            masks += 1
            if not lines:
                empty_labels += 1

    yaml_path = output_root / "dataset2_seg.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output_root.as_posix()}",
                "train: images/val",
                "val: images/val",
                "nc: 1",
                "names: ['tumor']",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "segmentation_yaml": str(yaml_path),
        "segmentation_images": images,
        "segmentation_masks": masks,
        "segmentation_empty_labels": empty_labels,
    }


def copy_classification_split(source_root, output_root, source_split, target_split):
    source_split_root = source_root / source_split
    target_split_root = output_root / target_split
    target_split_root.mkdir(parents=True, exist_ok=True)

    total = 0
    for class_dir in sorted(path for path in source_split_root.iterdir() if path.is_dir()):
        target_class_dir = target_split_root / class_dir.name
        target_class_dir.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            shutil.copy2(image_path, target_class_dir / image_path.name)
            total += 1
    return total


def convert_classification(dataset_root):
    source_root = dataset_root / "classification"
    output_root = dataset_root / "classification_yolo"
    train_count = copy_classification_split(source_root, output_root, "Training", "train")
    val_count = copy_classification_split(source_root, output_root, "Testing", "val")
    return {
        "classification_root": str(output_root),
        "classification_train_images": train_count,
        "classification_val_images": val_count,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare DATASET for YOLO cross-testing.")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--min-area", type=float, default=8.0)
    parser.add_argument("--simplify", type=float, default=0.002)
    args = parser.parse_args()

    dataset_root = Path(args.root)
    seg_summary = convert_segmentation(dataset_root, args.min_area, args.simplify)
    cls_summary = convert_classification(dataset_root)

    print("DATASET2 conversion complete.")
    print(seg_summary)
    print(cls_summary)


if __name__ == "__main__":
    main()
