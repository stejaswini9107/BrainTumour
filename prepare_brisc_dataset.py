import argparse
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DEFAULT_BRISC_ROOT = ROOT / "datasets" / "brisc_yolo" / "segmentation_task"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def find_mask(mask_dir, image_stem):
    for extension in MASK_EXTENSIONS:
        mask_path = mask_dir / f"{image_stem}{extension}"
        if mask_path.exists():
            return mask_path
    return None


def mask_to_yolo_polygons(mask, min_area, simplify):
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    height, width = binary.shape
    lines = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        if simplify > 0:
            epsilon = simplify * cv2.arcLength(contour, True)
            contour = cv2.approxPolyDP(contour, epsilon, True)

        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue

        coords = []
        for x, y in points:
            x_norm = min(max(float(x) / width, 0.0), 1.0)
            y_norm = min(max(float(y) / height, 0.0), 1.0)
            coords.extend([f"{x_norm:.6f}", f"{y_norm:.6f}"])
        lines.append("0 " + " ".join(coords))

    return lines


def convert_split(root, source_split, target_split, min_area, simplify):
    image_dir = root / source_split / "images"
    mask_dir = root / source_split / "masks"
    label_dir = root / source_split / "labels"

    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image folder: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Missing mask folder: {mask_dir}")

    label_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)

    converted = 0
    missing_masks = 0
    empty_labels = 0
    for image_path in image_paths:
        mask_path = find_mask(mask_dir, image_path.stem)
        label_path = label_dir / f"{image_path.stem}.txt"

        if mask_path is None:
            label_path.write_text("", encoding="utf-8")
            missing_masks += 1
            empty_labels += 1
            continue

        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            label_path.write_text("", encoding="utf-8")
            empty_labels += 1
            continue

        lines = mask_to_yolo_polygons(mask, min_area=min_area, simplify=simplify)
        label_path.write_text("\n".join(lines), encoding="utf-8")
        converted += 1
        if not lines:
            empty_labels += 1

    return {
        "split": target_split,
        "images": len(image_paths),
        "converted_masks": converted,
        "missing_masks": missing_masks,
        "empty_labels": empty_labels,
        "label_dir": str(label_dir),
    }


def write_yaml(root):
    yaml_path = root / "brisc.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {root.as_posix()}",
                "train: train/images",
                "val: test/images",
                "nc: 1",
                "names: ['tumor']",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Convert BRISC mask PNGs to YOLO segmentation polygon labels.")
    parser.add_argument("--root", default=str(DEFAULT_BRISC_ROOT), help="Folder containing train/images, train/masks, test/images, test/masks")
    parser.add_argument("--min-area", type=float, default=8.0, help="Ignore tiny mask contours below this pixel area")
    parser.add_argument("--simplify", type=float, default=0.002, help="Contour simplification ratio; set 0 to disable")
    args = parser.parse_args()

    root = Path(args.root)
    train_summary = convert_split(root, "train", "train", args.min_area, args.simplify)
    val_summary = convert_split(root, "test", "val", args.min_area, args.simplify)
    yaml_path = write_yaml(root)

    print("BRISC YOLO conversion complete.")
    print(train_summary)
    print(val_summary)
    print(f"YAML: {yaml_path}")


if __name__ == "__main__":
    main()
