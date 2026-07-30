import argparse
import random
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_BRATS_ROOT = ROOT / "datasets" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
DEFAULT_YOLO_ROOT = ROOT / "datasets" / "brats_yolo"
DEFAULT_CLASSIFIER_ROOT = ROOT / "datasets" / "brats_classifier"


def normalize_slice(slice_2d):
    slice_2d = slice_2d.astype("float32")
    nonzero = slice_2d[slice_2d > 0]
    if nonzero.size:
        low, high = np.percentile(nonzero, [1, 99])
        slice_2d = np.clip(slice_2d, low, high)
    return cv2.normalize(slice_2d, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")


def find_modality(patient_dir, modality):
    matches = sorted(patient_dir.glob(f"*{modality}.nii.gz")) + sorted(patient_dir.glob(f"*{modality}.nii"))
    if not matches:
        raise FileNotFoundError(f"Missing {modality} file in {patient_dir}")
    return matches[0]


def find_seg(patient_dir):
    matches = sorted(patient_dir.glob("*seg.nii.gz")) + sorted(patient_dir.glob("*seg.nii"))
    if not matches:
        raise FileNotFoundError(f"Missing segmentation file in {patient_dir}")
    return matches[0]


def mask_to_yolo_polygons(mask):
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    lines = []

    for contour in contours:
        if len(contour) < 3 or cv2.contourArea(contour) < 8:
            continue

        epsilon = 0.002 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True)
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue

        coords = []
        for x, y in points:
            coords.append(f"{x / w:.6f}")
            coords.append(f"{y / h:.6f}")
        lines.append("0 " + " ".join(coords))

    return lines


def save_classifier_slice(image, has_tumor, split, image_name, classifier_root):
    class_name = "tumor" if has_tumor else "no_tumor"
    out_dir = classifier_root / split / class_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / image_name), image)


def convert_patient(patient_dir, split, modality, yolo_root, classifier_root, include_empty):
    image_path = find_modality(patient_dir, modality)
    seg_path = find_seg(patient_dir)

    volume = nib.load(str(image_path)).get_fdata()
    seg = nib.load(str(seg_path)).get_fdata()

    image_dir = yolo_root / "images" / split
    label_dir = yolo_root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for index in range(volume.shape[2]):
        image = normalize_slice(volume[:, :, index])
        mask = seg[:, :, index] > 0
        has_tumor = bool(mask.any())

        if not has_tumor and not include_empty:
            save_classifier_slice(image, has_tumor, split, f"{patient_dir.name}_{index:03d}.png", classifier_root)
            continue

        image_name = f"{patient_dir.name}_{index:03d}.png"
        label_name = f"{patient_dir.name}_{index:03d}.txt"
        cv2.imwrite(str(image_dir / image_name), image)

        lines = mask_to_yolo_polygons(mask)
        (label_dir / label_name).write_text("\n".join(lines), encoding="utf-8")
        save_classifier_slice(image, has_tumor, split, image_name, classifier_root)
        saved += 1

    return saved


def write_data_yaml(yolo_root):
    yaml_path = yolo_root / "brats.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {yolo_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names: ['tumor']",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Convert BraTS 3D MRI volumes to 2D YOLO segmentation data.")
    parser.add_argument("--brats-root", default=str(DEFAULT_BRATS_ROOT))
    parser.add_argument("--yolo-root", default=str(DEFAULT_YOLO_ROOT))
    parser.add_argument("--classifier-root", default=str(DEFAULT_CLASSIFIER_ROOT))
    parser.add_argument("--modality", default="t2f", choices=["t1c", "t1n", "t2f", "t2w"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-patients", type=int, help="Use a smaller patient subset for quick experiments")
    parser.add_argument("--include-empty", action="store_true", help="Include no-tumor slices in YOLO training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    brats_root = Path(args.brats_root)
    yolo_root = Path(args.yolo_root)
    classifier_root = Path(args.classifier_root)

    patients = sorted(path for path in brats_root.iterdir() if path.is_dir())
    if args.max_patients:
        patients = patients[: args.max_patients]
    if not patients:
        raise FileNotFoundError(f"No BraTS patient folders found in {brats_root}")

    random.Random(args.seed).shuffle(patients)
    val_count = max(1, int(len(patients) * args.val_ratio))
    val_patients = set(patients[:val_count])

    total = 0
    for patient in patients:
        split = "val" if patient in val_patients else "train"
        saved = convert_patient(patient, split, args.modality, yolo_root, classifier_root, args.include_empty)
        total += saved
        print(f"{patient.name}: {saved} YOLO slices -> {split}")

    yaml_path = write_data_yaml(yolo_root)
    print(f"YOLO dataset: {yolo_root}")
    print(f"YOLO YAML: {yaml_path}")
    print(f"Classifier dataset: {classifier_root}")
    print(f"Total YOLO slices: {total}")


if __name__ == "__main__":
    main()
