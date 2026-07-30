import argparse
from pathlib import Path

import cv2
from custom_ultralytics_patch import patch_ultralytics
from ultralytics import YOLO

patch_ultralytics()

ROOT = Path(__file__).resolve().parent
DEFAULT_DETECTOR = None
DEFAULT_CLASSIFIER = ROOT / "runs" / "classify" / "custom_brain_tumor_classifier" / "weights" / "best.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_COLOR = (0, 0, 255)


def top_classification(result):
    probs = result.probs
    class_id = int(probs.top1)
    confidence = float(probs.top1conf)
    return result.names[class_id], confidence


def draw_detections(image, result):
    if result.boxes is None:
        return 0

    count = 0
    for box in result.boxes:
        count += 1
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = f"{result.names[cls_id]} {conf:.2f}"

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return count


def draw_segmentation_masks(image, result, alpha=0.35):
    if result.masks is None or result.boxes is None:
        return 0

    overlay = image.copy()
    mask_count = 0

    masks = result.masks.data.cpu().numpy()
    boxes = result.boxes
    contours_to_draw = []
    for index, mask in enumerate(masks):
        if index >= len(boxes):
            break

        resized_mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        binary_mask = resized_mask > 0.5
        if not binary_mask.any():
            continue

        mask_count += 1
        overlay[binary_mask] = MASK_COLOR

        contours, _ = cv2.findContours(
            binary_mask.astype("uint8"),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        contours_to_draw.extend(contours)

    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    cv2.drawContours(image, contours_to_draw, -1, MASK_COLOR, 2)
    return mask_count


def save_binary_mask(image_shape, result, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_mask = None

    if result.masks is not None:
        combined_mask = result.masks.data.cpu().numpy().max(axis=0)
        combined_mask = cv2.resize(
            combined_mask,
            (image_shape[1], image_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        combined_mask = (combined_mask > 0.5).astype("uint8") * 255

    if combined_mask is None:
        combined_mask = cv2.UMat(image_shape[0], image_shape[1], cv2.CV_8UC1).get()

    cv2.imwrite(str(output_path), combined_mask)


def latest_trained_segmenter_path():
    matches = sorted((ROOT / "runs" / "segment").rglob("weights/best.pt"))
    if matches:
        return matches[-1]

    matches = sorted((ROOT / "runs" / "segment").rglob("weights/last.pt"))
    if matches:
        return matches[-1]

    return None


def resolve_segmenter_path(path):
    if path:
        path = Path(path)
        if path.exists():
            return path
        return path

    return latest_trained_segmenter_path()


def resolve_classifier_path(path):
    path = Path(path)
    if path.exists():
        return path

    matches = sorted((ROOT / "runs" / "classify").rglob("brain_tumor_classifier/weights/best.pt"))
    if matches:
        return matches[-1]

    matches = sorted((ROOT / "runs" / "classify").rglob("weights/best.pt"))
    if matches:
        return matches[-1]

    return path


def collect_images(source):
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Not an image file: {source}")
        return [source]

    if source.is_dir():
        images = sorted(
            path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise FileNotFoundError(f"No images found in folder: {source}")
        return images

    raise FileNotFoundError(f"Source not found: {source}")


def output_path_for(image_path, output_arg, multiple):
    if output_arg:
        output = Path(output_arg)
        if multiple or output.suffix == "":
            return output / f"{image_path.stem}_combined.jpg"
        return output

    return ROOT / "runs" / "predict" / f"{image_path.stem}_combined.jpg"


def mask_output_path_for(output_path):
    return output_path.with_name(f"{output_path.stem}_mask.png")


def predict_one(
    image_path,
    detector,
    classifier,
    segmenter,
    conf,
    output_path,
    mask_alpha,
    save_mask,
):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    classification_result = classifier.predict(source=str(image_path), verbose=False)[0]
    segmentation_result = None
    mask_count = 0
    if segmenter is not None:
        segmentation_result = segmenter.predict(source=str(image_path), conf=conf, verbose=False)[0]
        mask_count = draw_segmentation_masks(image, segmentation_result, alpha=mask_alpha)
        detection_result = segmentation_result
    elif detector is not None:
        detection_result = detector.predict(source=str(image_path), conf=conf, verbose=False)[0]
    else:
        detection_result = None

    class_name, class_conf = top_classification(classification_result)
    detection_count = 0 if detection_result is None else draw_detections(image, detection_result)

    scan_label = f"type: {class_name} {class_conf:.2f}"
    cv2.putText(
        image,
        scan_label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)

    if save_mask and segmentation_result is not None:
        save_binary_mask(image.shape, segmentation_result, mask_output_path_for(output_path))

    return class_name, class_conf, detection_count, mask_count


def main():
    parser = argparse.ArgumentParser(description="Run tumor detection, segmentation, and tumor-type classification.")
    parser.add_argument("source", help="Path to one MRI image or a folder of images")
    parser.add_argument("--detector", help="Optional YOLO detection weights. If omitted, segmenter boxes are used.")
    parser.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER), help="YOLO classification weights")
    parser.add_argument(
        "--segmenter",
        help="YOLO segmentation weights. If omitted, the latest runs/segment weights are used when present.",
    )
    parser.add_argument("--no-segmentation", action="store_true", help="Disable segmentation mask overlay")
    parser.add_argument("--mask-alpha", type=float, default=0.35, help="Segmentation overlay opacity from 0 to 1")
    parser.add_argument("--save-mask", action="store_true", help="Also save a binary *_mask.png file")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--output", help="Output image path for one image, or output folder for many images")
    args = parser.parse_args()

    detector_path = Path(args.detector) if args.detector else None
    classifier_path = resolve_classifier_path(args.classifier)
    segmenter_path = None if args.no_segmentation else resolve_segmenter_path(args.segmenter)
    image_paths = collect_images(args.source)

    if detector_path is not None and not detector_path.exists():
        raise FileNotFoundError(f"Detector weights not found: {detector_path}")
    if not classifier_path.exists():
        raise FileNotFoundError(
            f"Classifier weights not found: {classifier_path}. Run train_classifier.py first."
        )
    if segmenter_path is not None and not segmenter_path.exists():
        raise FileNotFoundError(
            f"Segmenter weights not found: {segmenter_path}. Train a segmentation model with train.py first."
        )

    if detector_path is None and segmenter_path is None:
        raise FileNotFoundError(
            "No localization model found. Train the custom segmenter with train.py, or pass --detector."
        )

    detector = None if detector_path is None else YOLO(str(detector_path))
    classifier = YOLO(str(classifier_path))
    segmenter = None if segmenter_path is None else YOLO(str(segmenter_path))
    if segmenter is None and not args.no_segmentation:
        print("No trained segmentation weights found, so mask overlay is skipped. Train with train.py first.")

    multiple = len(image_paths) > 1
    no_detection_count = 0
    no_mask_count = 0
    for index, image_path in enumerate(image_paths, start=1):
        output_path = output_path_for(image_path, args.output, multiple)
        class_name, class_conf, detection_count, mask_count = predict_one(
            image_path,
            detector,
            classifier,
            segmenter,
            args.conf,
            output_path,
            args.mask_alpha,
            args.save_mask,
        )
        if detection_count == 0:
            no_detection_count += 1
        if segmenter is not None and mask_count == 0:
            no_mask_count += 1
        print(
            f"[{index}/{len(image_paths)}] {image_path} -> {class_name} "
            f"({class_conf:.2f}), detections: {detection_count}, masks: {mask_count}, saved: {output_path}"
        )

    if no_detection_count:
        print(
            f"{no_detection_count} image(s) had no tumor box above --conf {args.conf}. "
            "Try --conf 0.05 to show weaker boxes."
        )
    if no_mask_count:
        print(
            f"{no_mask_count} image(s) had no segmentation mask above --conf {args.conf}. "
            "Use --segmenter with trained segmentation weights, or try --conf 0.05."
        )


if __name__ == "__main__":
    main()
