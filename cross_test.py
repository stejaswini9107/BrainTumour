import argparse
import csv
import json
from pathlib import Path

from custom_ultralytics_patch import patch_ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "runs" / "cross_test"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scalar(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def f1_from_pr(precision, recall):
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def iou_from_pr(precision, recall):
    if precision is None or recall is None:
        return None
    denominator = precision + recall - precision * recall
    return precision * recall / denominator if denominator else None


def collect_metrics(metrics):
    box = getattr(metrics, "box", None)
    seg = getattr(metrics, "seg", None)
    top1 = scalar(getattr(metrics, "top1", None))
    top5 = scalar(getattr(metrics, "top5", None))

    row = {}
    if box is not None:
        precision = scalar(getattr(box, "mp", None))
        recall = scalar(getattr(box, "mr", None))
        row.update(
            {
                "box_precision": precision,
                "box_recall": recall,
                "box_f1": f1_from_pr(precision, recall),
                "box_iou_estimate_from_pr": iou_from_pr(precision, recall),
                "box_map50": scalar(getattr(box, "map50", None)),
                "box_map50_95": scalar(getattr(box, "map", None)),
            }
        )
    if seg is not None:
        precision = scalar(getattr(seg, "mp", None))
        recall = scalar(getattr(seg, "mr", None))
        row.update(
            {
                "mask_precision": precision,
                "mask_recall": recall,
                "mask_f1_dice_estimate_from_pr": f1_from_pr(precision, recall),
                "mask_iou_estimate_from_pr": iou_from_pr(precision, recall),
                "mask_map50": scalar(getattr(seg, "map50", None)),
                "mask_map50_95": scalar(getattr(seg, "map", None)),
            }
        )
    if top1 is not None:
        row["accuracy_top1"] = top1
    if top5 is not None:
        row["accuracy_top5"] = top5
    return row


def classification_eval(model, data_dir):
    try:
        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
    except ImportError:
        return {"classification_metric_error": "Install scikit-learn for precision/recall/F1/ROC-AUC."}

    data_dir = Path(data_dir)
    eval_dir = data_dir / "val" if (data_dir / "val").exists() else data_dir
    class_names = sorted(path.name for path in eval_dir.iterdir() if path.is_dir())
    class_to_id = {name: index for index, name in enumerate(class_names)}
    image_paths = sorted(
        path
        for path in eval_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.parent.name in class_to_id
    )
    if not image_paths:
        return {"classification_metric_error": f"No class-folder images found in {eval_dir}"}

    y_true = []
    y_pred = []
    y_score = []
    for image_path in image_paths:
        result = model.predict(source=str(image_path), verbose=False)[0]
        probs = result.probs.data.cpu().numpy()
        y_true.append(class_to_id[image_path.parent.name])
        y_pred.append(int(probs.argmax()))
        y_score.append(probs.tolist())

    row = {
        "class_names": class_names,
        "classification_images": len(image_paths),
        "accuracy": scalar(accuracy_score(y_true, y_pred)),
        "precision_macro": scalar(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": scalar(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": scalar(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": scalar(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": scalar(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": scalar(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    try:
        row["roc_auc_ovr_macro"] = scalar(roc_auc_score(y_true, y_score, average="macro", multi_class="ovr"))
        row["roc_auc_ovr_weighted"] = scalar(
            roc_auc_score(y_true, y_score, average="weighted", multi_class="ovr")
        )
    except ValueError as error:
        row["roc_auc_error"] = str(error)
    return row


def write_outputs(row, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "metrics.json"
    csv_path = output_dir / "metrics.csv"

    json_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(
        description="Cross-test a trained YOLO model on a dataset it was not trained on."
    )
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", required=True, help="Dataset YAML for detect/segment, or folder for classify")
    parser.add_argument("--task", required=True, choices=["detect", "segment", "classify"])
    parser.add_argument("--name", required=True, help="Output run name under runs/cross_test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--split", default="val", help="Dataset split to evaluate, usually val or test")
    parser.add_argument("--device", default=None, help="Example: cpu, 0")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers. Use 0 on Windows if caching fails.")
    args = parser.parse_args()

    patch_ultralytics()

    weights = Path(args.weights)
    data = Path(args.data)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not data.exists():
        raise FileNotFoundError(f"Dataset not found: {data}")

    run_dir = DEFAULT_OUTPUT / args.name
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data),
        task=args.task,
        imgsz=args.imgsz,
        split=args.split,
        project=str(DEFAULT_OUTPUT),
        name=args.name,
        device=args.device,
        workers=args.workers,
    )

    row = {
        "weights": str(weights),
        "data": str(data),
        "task": args.task,
        "imgsz": args.imgsz,
        "split": args.split,
        "save_dir": str(getattr(metrics, "save_dir", run_dir)),
    }
    row.update(collect_metrics(metrics))
    if args.task == "classify":
        row.update(classification_eval(model, data))

    json_path, csv_path = write_outputs(row, run_dir)
    print(json.dumps(row, indent=2))
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()
