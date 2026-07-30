import argparse
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from custom_ultralytics_patch import patch_ultralytics
from ultralytics import YOLO


patch_ultralytics()

ROOT = Path(__file__).resolve().parent
DEFAULT_CLASSIFIER = ROOT / "runs" / "classify" / "runs" / "classify" / "brain_tumor_classifier" / "weights" / "best.pt"
DEFAULT_OUTPUT = ROOT / "runs" / "predict" / "brats_combined"


def find_file(patient_dir, suffix):
    matches = sorted(patient_dir.glob(f"*{suffix}.nii.gz")) + sorted(patient_dir.glob(f"*{suffix}.nii"))
    if not matches:
        raise FileNotFoundError(f"No *{suffix}.nii.gz file found in {patient_dir}")
    return matches[0]


def normalize_slice(slice_2d):
    slice_2d = slice_2d.astype("float32")
    nonzero = slice_2d[slice_2d > 0]
    if nonzero.size:
        low, high = np.percentile(nonzero, [1, 99])
        slice_2d = np.clip(slice_2d, low, high)
    return cv2.normalize(slice_2d, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")


def top_classification(result):
    probs = result.probs
    class_id = int(probs.top1)
    confidence = float(probs.top1conf)
    return result.names[class_id], confidence


def select_slice(mask_volume, requested_slice):
    tumor_counts = mask_volume.reshape(-1, mask_volume.shape[-1]).sum(axis=0)
    if requested_slice is not None:
        return requested_slice
    if tumor_counts.max() <= 0:
        return mask_volume.shape[-1] // 2
    return int(tumor_counts.argmax())


def mask_for_region(seg, region):
    if region == "whole":
        return seg > 0
    if region == "label1":
        return seg == 1
    if region == "label2":
        return seg == 2
    if region == "label3":
        return seg == 3
    raise ValueError(f"Unsupported BraTS region: {region}")


def calculate_volume(mask_volume_xyz, spacing_xyz):
    voxel_count = int(mask_volume_xyz.sum())
    voxel_volume_mm3 = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])
    volume_mm3 = voxel_count * voxel_volume_mm3
    return voxel_count, volume_mm3, volume_mm3 / 1000.0


def draw_mask_and_box(image, mask, label="tumor"):
    if not mask.any():
        return 0

    overlay = image.copy()
    overlay[mask] = (0, 0, 255)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)

    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours if cv2.contourArea(contour) >= 8]
    cv2.drawContours(image, contours, -1, (0, 0, 255), 2)

    count = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Create one combined BraTS image and print full 3D tumor volume."
    )
    parser.add_argument("patient_dir", help="BraTS patient folder containing modalities and *seg.nii.gz")
    parser.add_argument("--modality", default="t1c", choices=["t1c", "t1n", "t2f", "t2w"])
    parser.add_argument("--slice", type=int, help="Slice index. If omitted, the slice with largest tumor area is used.")
    parser.add_argument(
        "--brats-region",
        default="whole",
        choices=["whole", "label1", "label2", "label3"],
        help="Tumor region used for mask overlay and volume calculation.",
    )
    parser.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    patient_dir = Path(args.patient_dir)
    modality_path = find_file(patient_dir, args.modality)
    seg_path = find_file(patient_dir, "seg")

    modality_img = nib.load(str(modality_path))
    seg_img = nib.load(str(seg_path))
    volume = modality_img.get_fdata()
    seg = seg_img.get_fdata().astype("uint8")
    full_mask = mask_for_region(seg, args.brats_region)
    spacing_xyz = np.array(seg_img.header.get_zooms()[:3], dtype=float)
    voxel_count, volume_mm3, volume_cm3 = calculate_volume(full_mask, spacing_xyz)

    slice_index = select_slice(full_mask, args.slice)
    image = normalize_slice(volume[:, :, slice_index])
    image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    slice_mask = full_mask[:, :, slice_index]

    classifier_path = Path(args.classifier)
    if classifier_path.exists():
        classifier = YOLO(str(classifier_path))
        result = classifier.predict(source=image_bgr, verbose=False)[0]
        class_name, class_conf = top_classification(result)
        scan_label = f"type: {class_name} {class_conf:.2f}"
    else:
        scan_label = "type: classifier weights not found"

    detection_count = draw_mask_and_box(image_bgr, slice_mask, "tumor")
    cv2.putText(
        image_bgr,
        scan_label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2,
    )
    cv2.putText(
        image_bgr,
        f"volume: {volume_cm3:.2f} cm3",
        (10, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 0),
        2,
    )
    cv2.putText(
        image_bgr,
        f"{patient_dir.name} slice {slice_index}",
        (10, image_bgr.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{patient_dir.name}_{args.modality}_slice{slice_index}_combined.jpg"
    cv2.imwrite(str(output_path), image_bgr)

    print(f"saved image: {output_path}")
    print(f"patient: {patient_dir.name}")
    print(f"modality: {args.modality}")
    print(f"slice: {slice_index}")
    print(f"region: {args.brats_region}")
    print(f"classification: {scan_label}")
    print(f"detections on selected slice: {detection_count}")
    print(f"tumor voxels: {voxel_count}")
    print(f"voxel spacing (x, y, z): {spacing_xyz.tolist()} mm")
    print(f"tumor volume: {volume_mm3:.3f} mm^3")
    print(f"tumor volume: {volume_cm3:.6f} cm^3")


if __name__ == "__main__":
    main()
