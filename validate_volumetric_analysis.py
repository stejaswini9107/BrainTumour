import argparse
import csv
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from custom_ultralytics_patch import patch_ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_BRATS_ROOT = ROOT / "datasets" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
DEFAULT_WEIGHTS = ROOT / "runs" / "segment" / "stable_custom_gpu_75" / "weights" / "best.pt"
DEFAULT_OUTPUT = ROOT / "runs" / "volumetric_validation"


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


def volume_cm3(mask_volume_xyz, spacing_xyz):
    voxel_count = int(mask_volume_xyz.sum())
    voxel_volume_mm3 = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])
    return voxel_count, voxel_count * voxel_volume_mm3 / 1000.0


def predict_mask_volume(model, volume_xyz, conf, imgsz):
    pred = np.zeros(volume_xyz.shape, dtype=bool)
    for index in range(volume_xyz.shape[2]):
        image = normalize_slice(volume_xyz[:, :, index])
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        result = model.predict(source=image_bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
        if result.masks is None:
            continue

        masks = result.masks.data.cpu().numpy()
        if masks.size == 0:
            continue

        union_mask = masks.max(axis=0)
        union_mask = cv2.resize(
            union_mask,
            (volume_xyz.shape[1], volume_xyz.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        pred[:, :, index] = union_mask > 0.5
    return pred


def overlap_metrics(pred, gt):
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())

    dice_denominator = pred_sum + gt_sum
    dice = (2 * intersection / dice_denominator) if dice_denominator else 1.0
    iou = (intersection / union) if union else 1.0
    return dice, iou


def mean(values):
    values = [value for value in values if value is not None and not math.isnan(value)]
    return sum(values) / len(values) if values else None


def rmse(errors):
    return math.sqrt(mean([error * error for error in errors])) if errors else None


def pearson(x, y):
    if len(x) < 2:
        return None
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if np.std(x_arr) == 0 or np.std(y_arr) == 0:
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def r2_score(y_true, y_pred):
    if len(y_true) < 2:
        return None
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    ss_res = float(((true - pred) ** 2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot else None


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_csv_row(path, row, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def read_csv_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_scatter(path, gt_values, pred_values):
    if not gt_values:
        return
    limit = max(max(gt_values), max(pred_values)) * 1.05 if max(gt_values + pred_values) > 0 else 1
    plt.figure(figsize=(7, 7))
    plt.scatter(gt_values, pred_values, alpha=0.75)
    plt.plot([0, limit], [0, limit], "r--", label="Ideal agreement")
    plt.xlabel("Ground-truth volume (cm^3)")
    plt.ylabel("Predicted volume (cm^3)")
    plt.title("Predicted vs Ground-truth Tumor Volume")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_bland_altman(path, gt_values, pred_values):
    if not gt_values:
        return
    gt = np.asarray(gt_values, dtype=float)
    pred = np.asarray(pred_values, dtype=float)
    averages = (gt + pred) / 2
    differences = pred - gt
    bias = differences.mean()
    sd = differences.std(ddof=1) if len(differences) > 1 else 0

    plt.figure(figsize=(8, 6))
    plt.scatter(averages, differences, alpha=0.75)
    plt.axhline(bias, color="r", linestyle="-", label=f"Bias {bias:.2f}")
    plt.axhline(bias + 1.96 * sd, color="gray", linestyle="--", label="+1.96 SD")
    plt.axhline(bias - 1.96 * sd, color="gray", linestyle="--", label="-1.96 SD")
    plt.xlabel("Mean of GT and predicted volume (cm^3)")
    plt.ylabel("Predicted - GT volume (cm^3)")
    plt.title("Bland-Altman Volume Agreement")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Validate model-based volumetric analysis against BraTS ground-truth masks."
    )
    parser.add_argument("--brats-root", default=str(DEFAULT_BRATS_ROOT))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--modality", default="t2f", choices=["t1c", "t1n", "t2f", "t2w"])
    parser.add_argument("--brats-region", default="whole", choices=["whole", "label1", "label2", "label3"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limit", type=int, help="Process only this many patients for a quick run")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Skip patients already saved in the per-patient CSV")
    args = parser.parse_args()

    patch_ultralytics()

    brats_root = Path(args.brats_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    patients = sorted(path for path in brats_root.iterdir() if path.is_dir())
    patients = patients[args.start :]
    if args.limit:
        patients = patients[: args.limit]
    if not patients:
        raise FileNotFoundError(f"No BraTS patients selected from {brats_root}")

    detail_fields = [
        "patient",
        "status",
        "gt_voxels",
        "pred_voxels",
        "gt_volume_cm3",
        "pred_volume_cm3",
        "absolute_error_cm3",
        "relative_error",
        "dice",
        "iou",
        "error",
    ]
    per_patient_path = output_dir / "volumetric_validation_per_patient.csv"
    if not args.resume and per_patient_path.exists():
        per_patient_path.unlink()
    completed_patients = {
        row.get("patient")
        for row in read_csv_rows(per_patient_path)
        if row.get("patient") and row.get("status") == "ok"
    }

    model = YOLO(str(args.weights))
    rows = []
    for index, patient_dir in enumerate(patients, start=1):
        if args.resume and patient_dir.name in completed_patients:
            print(f"[{index}/{len(patients)}] {patient_dir.name} skipped")
            continue

        print(f"[{index}/{len(patients)}] {patient_dir.name}")
        row = {"patient": patient_dir.name, "status": "ok", "error": ""}
        try:
            modality_path = find_file(patient_dir, args.modality)
            seg_path = find_file(patient_dir, "seg")
            modality_img = nib.load(str(modality_path))
            seg_img = nib.load(str(seg_path))
            volume = modality_img.get_fdata()
            seg = seg_img.get_fdata().astype("uint8")
            spacing_xyz = np.asarray(seg_img.header.get_zooms()[:3], dtype=float)

            gt_mask = mask_for_region(seg, args.brats_region)
            pred_mask = predict_mask_volume(model, volume, args.conf, args.imgsz)

            gt_voxels, gt_cm3 = volume_cm3(gt_mask, spacing_xyz)
            pred_voxels, pred_cm3 = volume_cm3(pred_mask, spacing_xyz)
            abs_error = abs(pred_cm3 - gt_cm3)
            rel_error = abs_error / gt_cm3 if gt_cm3 > 0 else None
            dice, iou = overlap_metrics(pred_mask, gt_mask)

            row.update(
                {
                    "gt_voxels": gt_voxels,
                    "pred_voxels": pred_voxels,
                    "gt_volume_cm3": gt_cm3,
                    "pred_volume_cm3": pred_cm3,
                    "absolute_error_cm3": abs_error,
                    "relative_error": rel_error,
                    "dice": dice,
                    "iou": iou,
                }
            )
        except Exception as error:
            row.update({"status": "failed", "error": str(error)})
        rows.append(row)
        append_csv_row(per_patient_path, row, detail_fields)

    rows = read_csv_rows(per_patient_path)
    metric_rows = [row for row in rows if row["status"] == "ok"]
    gt_values = [float(row["gt_volume_cm3"]) for row in metric_rows]
    pred_values = [float(row["pred_volume_cm3"]) for row in metric_rows]
    abs_errors = [float(row["absolute_error_cm3"]) for row in metric_rows]
    rel_errors = [float(row["relative_error"]) for row in metric_rows if row["relative_error"] is not None]
    dice_values = [float(row["dice"]) for row in metric_rows]
    iou_values = [float(row["iou"]) for row in metric_rows]

    summary = [
        {"metric": "patients_total", "value": len(rows)},
        {"metric": "patients_successful", "value": len(metric_rows)},
        {"metric": "volume_mae_cm3", "value": mean(abs_errors)},
        {"metric": "volume_rmse_cm3", "value": rmse(abs_errors)},
        {"metric": "volume_mape_percent", "value": mean(rel_errors) * 100 if rel_errors else None},
        {"metric": "pearson_r", "value": pearson(gt_values, pred_values)},
        {"metric": "r2_score", "value": r2_score(gt_values, pred_values)},
        {"metric": "mean_dice", "value": mean(dice_values)},
        {"metric": "mean_iou", "value": mean(iou_values)},
    ]

    write_csv(per_patient_path, rows, detail_fields)
    write_csv(output_dir / "volumetric_validation_summary.csv", summary, ["metric", "value"])
    save_scatter(output_dir / "volume_scatter.png", gt_values, pred_values)
    save_bland_altman(output_dir / "bland_altman.png", gt_values, pred_values)

    print(f"Per-patient CSV: {output_dir / 'volumetric_validation_per_patient.csv'}")
    print(f"Summary CSV: {output_dir / 'volumetric_validation_summary.csv'}")
    print(f"Scatter plot: {output_dir / 'volume_scatter.png'}")
    print(f"Bland-Altman plot: {output_dir / 'bland_altman.png'}")


if __name__ == "__main__":
    main()
