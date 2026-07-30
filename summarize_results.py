import argparse
import csv
import json
import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASSIFY_RUN = ROOT / "runs" / "classify" / "runs" / "classify" / "brain_tumor_classifier"
DETECT_RUN = ROOT / "runs" / "detect" / "train"
SEGMENT_RUN = ROOT / "runs" / "segment" / "stable_custom_gpu_75"
CLASSIFIER_VAL = ROOT / "datasets" / "Testing"
REPORT_DIR = ROOT / "runs" / "reports"


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def as_float(row, key):
    value = row.get(key, "")
    return float(value) if value not in {"", None} else None


def latest_results(root):
    matches = sorted(root.rglob("results.csv"))
    return matches[-1] if matches else None


def pct(value):
    return f"{value * 100:.2f}%" if value is not None else "N/A"


def plain(value, digits=4):
    return f"{value:.{digits}f}" if value is not None else "N/A"


def ratio_f1(precision, recall):
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def ratio_iou(precision, recall):
    if precision is None or recall is None:
        return None
    denominator = precision + recall - precision * recall
    return precision * recall / denominator if denominator else None


def final_row(path):
    if path is None or not path.exists():
        return None
    rows = read_rows(path)
    return rows[-1] if rows else None


def existing_artifact(preferred_run, filename, search_root):
    preferred = preferred_run / filename
    if preferred.exists():
        return preferred
    matches = sorted(search_root.rglob(filename))
    return matches[-1] if matches else preferred


def metric_rows():
    rows = []

    cls_csv = CLASSIFY_RUN / "results.csv"
    cls_final = final_row(cls_csv)
    rows.extend(
        [
            ["Classification", "Accuracy", pct(as_float(cls_final, "metrics/accuracy_top1") if cls_final else None), cls_csv],
            ["Classification", "Precision", "N/A", "Run with --compute-classification"],
            ["Classification", "Recall", "N/A", "Run with --compute-classification"],
            ["Classification", "F1", "N/A", "Run with --compute-classification"],
            ["Classification", "ROC-AUC", "N/A", "Run with --compute-classification"],
            ["Classification", "Confusion Matrix", str(CLASSIFY_RUN / "confusion_matrix.png"), CLASSIFY_RUN],
        ]
    )

    det_csv = DETECT_RUN / "results.csv"
    det_final = final_row(det_csv)
    rows.extend(
        [
            ["Detection", "Precision", pct(as_float(det_final, "metrics/precision(B)") if det_final else None), det_csv],
            ["Detection", "Recall", pct(as_float(det_final, "metrics/recall(B)") if det_final else None), det_csv],
            ["Detection", "mAP50", pct(as_float(det_final, "metrics/mAP50(B)") if det_final else None), det_csv],
            ["Detection", "mAP50-95", pct(as_float(det_final, "metrics/mAP50-95(B)") if det_final else None), det_csv],
            ["Detection", "PR Curve", str(DETECT_RUN / "BoxPR_curve.png"), DETECT_RUN],
        ]
    )

    seg_csv = SEGMENT_RUN / "results.csv"
    if not seg_csv.exists():
        seg_csv = latest_results(ROOT / "runs" / "segment")
    seg_run = seg_csv.parent if seg_csv else SEGMENT_RUN
    seg_final = final_row(seg_csv)
    mask_p = as_float(seg_final, "metrics/precision(M)") if seg_final else None
    mask_r = as_float(seg_final, "metrics/recall(M)") if seg_final else None
    rows.extend(
        [
            ["Segmentation", "Mean IoU", pct(ratio_iou(mask_p, mask_r)), "Derived from final mask precision/recall"],
            ["Segmentation", "Dice", pct(ratio_f1(mask_p, mask_r)), "Derived from final mask precision/recall"],
            ["Segmentation", "mAP50 Mask", pct(as_float(seg_final, "metrics/mAP50(M)") if seg_final else None), seg_csv],
            ["Segmentation", "mAP50-95 Mask", pct(as_float(seg_final, "metrics/mAP50-95(M)") if seg_final else None), seg_csv],
            ["Segmentation", "mAP50 Box", pct(as_float(seg_final, "metrics/mAP50(B)") if seg_final else None), seg_csv],
            ["Segmentation", "mAP50-95 Box", pct(as_float(seg_final, "metrics/mAP50-95(B)") if seg_final else None), seg_csv],
            ["Segmentation", "Mask PR Curve", str(existing_artifact(seg_run, "MaskPR_curve.png", ROOT / "runs" / "segment")), "Saved validation plot"],
            ["Segmentation", "Box PR Curve", str(existing_artifact(seg_run, "BoxPR_curve.png", ROOT / "runs" / "segment")), "Saved validation plot"],
        ]
    )

    rows.extend(
        [
            ["Efficiency", "Parameters", "N/A", "Run with --efficiency"],
            ["Efficiency", "FLOPs", "N/A", "Run with --efficiency"],
            ["Efficiency", "FPS", "N/A", "Run with --benchmark"],
        ]
    )
    return rows


def classification_eval(weights_path, data_dir):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
    from ultralytics import YOLO

    image_paths = sorted(
        path for path in data_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No validation images found in {data_dir}")

    class_names = sorted(path.name for path in data_dir.iterdir() if path.is_dir())
    class_to_id = {name: index for index, name in enumerate(class_names)}
    model = YOLO(str(weights_path))

    y_true = []
    y_pred = []
    y_score = []
    for image_path in image_paths:
        result = model.predict(source=str(image_path), verbose=False)[0]
        probs = result.probs.data.cpu().numpy()
        y_true.append(class_to_id[image_path.parent.name])
        y_pred.append(int(np.argmax(probs)))
        y_score.append(probs)

    y_score = np.vstack(y_score)
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Confusion Matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    try:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_score, average="macro", multi_class="ovr")
    except ValueError:
        metrics["ROC-AUC"] = None
    return metrics


def model_efficiency(weights_path, imgsz=640, task_name="model"):
    from ultralytics import YOLO

    if not weights_path.exists():
        return [["Efficiency", f"{task_name} Parameters", "N/A", weights_path], ["Efficiency", f"{task_name} FLOPs", "N/A", weights_path]]

    model = YOLO(str(weights_path))
    params = sum(parameter.numel() for parameter in model.model.parameters())
    flops = None
    try:
        with redirect_stdout(StringIO()):
            info = model.info(verbose=True, imgsz=imgsz)
        if isinstance(info, (tuple, list)) and info:
            flops = info[-1]
    except TypeError:
        try:
            with redirect_stdout(StringIO()):
                info = model.info(verbose=True)
            if isinstance(info, (tuple, list)) and info:
                flops = info[-1]
        except Exception:
            flops = None
    except Exception:
        flops = None

    return [
        ["Efficiency", f"{task_name} Parameters", f"{params:,}", weights_path],
        ["Efficiency", f"{task_name} FLOPs", f"{flops:.2f} GFLOPs" if flops else "N/A", weights_path],
    ]


def benchmark_fps(weights_path, image_dir, limit=50):
    from ultralytics import YOLO

    image_paths = sorted(
        path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )[:limit]
    if not image_paths:
        return None

    model = YOLO(str(weights_path))
    start = time.perf_counter()
    for image_path in image_paths:
        model.predict(source=str(image_path), verbose=False)
    elapsed = time.perf_counter() - start
    return len(image_paths) / elapsed if elapsed else None


def write_reports(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "metrics_summary.csv"
    md_path = output_dir / "metrics_summary.md"
    json_path = output_dir / "metrics_summary.json"

    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Section", "Metric", "Value", "Source"])
        writer.writerows(rows)

    with md_path.open("w") as file:
        file.write("# Brain Tumor YOLO Metrics Summary\n\n")
        file.write("| Section | Metric | Value | Source |\n")
        file.write("|---|---|---:|---|\n")
        for section, metric, value, source in rows:
            file.write(f"| {section} | {metric} | {value} | {source} |\n")

    with json_path.open("w") as file:
        json.dump(
            [{"section": section, "metric": metric, "value": value, "source": str(source)} for section, metric, value, source in rows],
            file,
            indent=2,
        )

    return csv_path, md_path, json_path


def print_rows(rows):
    current = None
    for section, metric, value, source in rows:
        if section != current:
            if current is not None:
                print()
            print(section)
            current = section
        print(f"  {metric:<18} {value}  [{source}]")


def main():
    parser = argparse.ArgumentParser(description="Generate classification, detection, segmentation, and efficiency metrics.")
    parser.add_argument("--compute-classification", action="store_true", help="Run classifier on datasets/Testing to compute precision, recall, F1, ROC-AUC, and confusion matrix.")
    parser.add_argument("--efficiency", action="store_true", help="Load saved models and report parameter counts/FLOPs when available.")
    parser.add_argument("--benchmark", action="store_true", help="Measure classifier FPS on a sample of datasets/Testing images.")
    parser.add_argument("--benchmark-limit", type=int, default=50)
    args = parser.parse_args()

    rows = metric_rows()

    cls_weights = CLASSIFY_RUN / "weights" / "best.pt"
    if args.compute_classification:
        cls_metrics = classification_eval(cls_weights, CLASSIFIER_VAL)
        rows = [
            [section, metric, pct(cls_metrics[metric]) if metric in cls_metrics and metric != "Confusion Matrix" else value, "Computed from datasets/Testing"]
            if section == "Classification" and metric in {"Accuracy", "Precision", "Recall", "F1", "ROC-AUC"}
            else [section, metric, json.dumps(cls_metrics["Confusion Matrix"]) if section == "Classification" and metric == "Confusion Matrix" else value, "Computed from datasets/Testing" if section == "Classification" and metric == "Confusion Matrix" else source]
            for section, metric, value, source in rows
        ]

    if args.efficiency:
        rows = [row for row in rows if row[0] != "Efficiency"]
        rows.extend(model_efficiency(cls_weights, imgsz=224, task_name="Classifier"))
        rows.extend(model_efficiency(DETECT_RUN / "weights" / "best.pt", imgsz=640, task_name="Detector"))
        rows.extend(model_efficiency(SEGMENT_RUN / "weights" / "best.pt", imgsz=640, task_name="Segmenter"))

    if args.benchmark:
        fps = benchmark_fps(cls_weights, CLASSIFIER_VAL, args.benchmark_limit)
        rows.append(["Efficiency", "Classifier FPS", plain(fps, 2), f"{args.benchmark_limit} images from {CLASSIFIER_VAL}"])

    print_rows(rows)
    csv_path, md_path, json_path = write_reports(rows, REPORT_DIR)
    print()
    print(f"Saved CSV:  {csv_path}")
    print(f"Saved MD:   {md_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
