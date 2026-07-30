import argparse
import random
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_simple_yaml(path):
    values = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def resolve_dataset_path(yaml_path, value):
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(yaml_path).parent / path).resolve()


def collect_yolo_items(yaml_path):
    data = read_simple_yaml(yaml_path)
    dataset_root = resolve_dataset_path(yaml_path, data.get("path", "."))
    image_dirs = []
    for split in ("train", "val"):
        if split in data:
            image_dirs.append(dataset_root / data[split])

    items = {}
    for image_dir in image_dirs:
        if not image_dir.exists():
            continue
        label_dir = Path(str(image_dir).replace(f"{Path('images')}", f"{Path('labels')}"))
        for image_path in image_dir.rglob("*"):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            key = image_path.stem
            suffix = 1
            while key in items:
                key = f"{image_path.stem}_{suffix}"
                suffix += 1
            items[key] = (image_path, label_path)
    return list(items.values())


def split_indices(count, folds, seed):
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    buckets = [[] for _ in range(folds)]
    for index, item_index in enumerate(indices):
        buckets[index % folds].append(item_index)
    return buckets


def copy_yolo_fold(items, val_indices, output_root, fold_index):
    fold_root = output_root / f"fold_{fold_index}"
    val_set = set(val_indices)
    for split in ("train", "val"):
        (fold_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (fold_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    for index, (image_path, label_path) in enumerate(items):
        split = "val" if index in val_set else "train"
        shutil.copy2(image_path, fold_root / "images" / split / image_path.name)
        shutil.copy2(label_path, fold_root / "labels" / split / f"{image_path.stem}.txt")

    yaml_path = fold_root / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {fold_root.as_posix()}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names: ['tumor']",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def prepare_yolo_folds(source_yaml, output_root, folds, seed):
    items = collect_yolo_items(source_yaml)
    if len(items) < folds:
        raise ValueError(f"Need at least {folds} labeled images, found {len(items)}")
    buckets = split_indices(len(items), folds, seed)
    yaml_paths = []
    for fold_index, val_indices in enumerate(buckets, start=1):
        yaml_paths.append(copy_yolo_fold(items, val_indices, output_root, fold_index))
    return yaml_paths


def collect_classification_items(source_root):
    source_root = Path(source_root)
    candidate_splits = []
    if (source_root / "train").exists() and (source_root / "val").exists():
        candidate_splits = [source_root / "train", source_root / "val"]
    elif (source_root / "Training").exists() and (source_root / "Testing").exists():
        candidate_splits = [source_root / "Training", source_root / "Testing"]
    else:
        candidate_splits = [source_root]

    items_by_class = {}
    for split_root in candidate_splits:
        for class_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
            items_by_class.setdefault(class_dir.name, [])
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    items_by_class[class_dir.name].append(image_path)
    return items_by_class


def prepare_classification_folds(source_root, output_root, folds, seed):
    items_by_class = collect_classification_items(source_root)
    if not items_by_class:
        raise FileNotFoundError(f"No class-folder images found in {source_root}")

    rng = random.Random(seed)
    class_buckets = {}
    for class_name, image_paths in items_by_class.items():
        image_paths = list(image_paths)
        rng.shuffle(image_paths)
        buckets = [[] for _ in range(folds)]
        for index, image_path in enumerate(image_paths):
            buckets[index % folds].append(image_path)
        class_buckets[class_name] = buckets

    fold_roots = []
    for fold_index in range(folds):
        fold_root = output_root / f"fold_{fold_index + 1}"
        fold_roots.append(fold_root)
        for split in ("train", "val"):
            for class_name in class_buckets:
                (fold_root / split / class_name).mkdir(parents=True, exist_ok=True)

        for class_name, buckets in class_buckets.items():
            val_set = set(buckets[fold_index])
            all_images = [image for bucket in buckets for image in bucket]
            for image_path in all_images:
                split = "val" if image_path in val_set else "train"
                shutil.copy2(image_path, fold_root / split / class_name / image_path.name)
    return fold_roots


def main():
    parser = argparse.ArgumentParser(description="Prepare K-fold datasets for YOLO detection, segmentation, or classification.")
    parser.add_argument("--task", required=True, choices=["detect", "segment", "classify"])
    parser.add_argument("--source", required=True, help="YOLO YAML for detect/segment, class-folder root for classify")
    parser.add_argument("--output", required=True, help="Output folder for generated folds")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.task in {"detect", "segment"}:
        yaml_paths = prepare_yolo_folds(Path(args.source), output_root, args.folds, args.seed)
        print("YOLO K-fold YAMLs:")
        for path in yaml_paths:
            print(path)
    else:
        fold_roots = prepare_classification_folds(Path(args.source), output_root, args.folds, args.seed)
        print("Classification K-fold roots:")
        for path in fold_roots:
            print(path)


if __name__ == "__main__":
    main()
