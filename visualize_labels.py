import argparse
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT / "datasets" / "images"
LABEL_ROOT = ROOT / "datasets" / "labels"
DEFAULT_OUTPUT = ROOT / "runs" / "label_visualizations"


def draw_polygon_label(image, values):
    h, w = image.shape[:2]
    coords = list(map(float, values[1:]))
    points = np.array(
        [[int(coords[i] * w), int(coords[i + 1] * h)] for i in range(0, len(coords), 2)],
        dtype=np.int32,
    )

    overlay = image.copy()
    cv2.fillPoly(overlay, [points], (0, 0, 255))
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
    cv2.polylines(image, [points], isClosed=True, color=(0, 0, 255), thickness=2)

    x, y, bw, bh = cv2.boundingRect(points)
    cv2.rectangle(image, (x, y), (x + bw, y + bh), (0, 255, 0), 2)


def draw_box_label(image, values):
    h, w = image.shape[:2]
    _, x, y, bw, bh = map(float, values)
    x1 = int((x - bw / 2) * w)
    y1 = int((y - bh / 2) * h)
    x2 = int((x + bw / 2) * w)
    y2 = int((y + bh / 2) * h)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)


def visualize(split, limit, output_dir):
    image_dir = IMAGE_ROOT / split
    label_dir = LABEL_ROOT / split
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    saved = 0

    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        for line in label_path.read_text().splitlines():
            values = line.strip().split()
            if len(values) == 5:
                draw_box_label(image, values)
            elif len(values) > 5 and len(values[1:]) % 2 == 0:
                draw_polygon_label(image, values)

        cv2.putText(
            image,
            "segmentation mask + bounding box",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 0, 0),
            2,
        )

        out_path = output_dir / f"{image_path.stem}_segmentation_overlay.jpg"
        cv2.imwrite(str(out_path), image)
        saved += 1
        print(f"saved: {out_path}")

        if saved >= limit:
            break

    if saved == 0:
        raise FileNotFoundError(f"No label visualizations created from {image_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save tumor segmentation label overlays for demo/result images.")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    visualize(args.split, args.limit, Path(args.output))
