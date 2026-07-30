import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_BRATS_ROOT = ROOT / "datasets" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
DEFAULT_CLASSIFIER = ROOT / "runs" / "classify" / "runs" / "classify" / "brain_tumor_classifier" / "weights" / "best.pt"
DEFAULT_OUTPUT = ROOT / "runs" / "brats_full_analysis"


def run_command(command):
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    return result.returncode, result.stdout, result.stderr


def parse_key_values(text):
    values = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def read_volume_cm3(report_path):
    if not report_path.exists():
        return ""
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("estimated volume:") and line.endswith("cm^3"):
            return line.split(":", 1)[1].strip().replace(" cm^3", "")
    return ""


def main():
    parser = argparse.ArgumentParser(
        description="Run BraTS 2D detection/segmentation/classification visualization and 3D volume analysis in batch."
    )
    parser.add_argument("--brats-root", default=str(DEFAULT_BRATS_ROOT))
    parser.add_argument("--classifier", default=str(DEFAULT_CLASSIFIER))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--modality", default="t1c", choices=["t1c", "t1n", "t2f", "t2w"])
    parser.add_argument("--brats-region", default="whole", choices=["whole", "label1", "label2", "label3"])
    parser.add_argument("--limit", type=int, help="Process only this many patients")
    parser.add_argument("--start", type=int, default=0, help="Skip this many sorted patients before processing")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    brats_root = Path(args.brats_root)
    output_root = Path(args.output_dir)
    combined_dir = output_root / "combined_2d"
    volume_dir = output_root / "volume_3d"
    output_root.mkdir(parents=True, exist_ok=True)
    combined_dir.mkdir(parents=True, exist_ok=True)
    volume_dir.mkdir(parents=True, exist_ok=True)

    patients = sorted(path for path in brats_root.iterdir() if path.is_dir())
    patients = patients[args.start :]
    if args.limit:
        patients = patients[: args.limit]
    if not patients:
        raise FileNotFoundError(f"No patient folders selected from {brats_root}")

    summary_path = output_root / "brats_full_analysis_summary.csv"
    fieldnames = [
        "patient",
        "status",
        "combined_image",
        "volume_report",
        "mesh_obj",
        "mesh_png",
        "tumor_volume_cm3",
        "slice",
        "classification",
        "error",
    ]

    with summary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for index, patient_dir in enumerate(patients, start=1):
            patient = patient_dir.name
            print(f"[{index}/{len(patients)}] {patient}")

            combined_expected = combined_dir / f"{patient}_{args.modality}_slice"
            report_expected = volume_dir / f"{patient}_{args.brats_region}_volume_report.txt"
            if args.skip_existing and report_expected.exists() and any(combined_dir.glob(f"{patient}_{args.modality}_slice*_combined.jpg")):
                writer.writerow({"patient": patient, "status": "skipped"})
                continue

            row = {"patient": patient, "status": "ok", "error": ""}
            combined_cmd = [
                sys.executable,
                "predict_brats_combined.py",
                str(patient_dir),
                "--modality",
                args.modality,
                "--brats-region",
                args.brats_region,
                "--classifier",
                str(args.classifier),
                "--output-dir",
                str(combined_dir),
            ]
            volume_cmd = [
                sys.executable,
                "volumetric_analysis.py",
                "--brats-patient",
                str(patient_dir),
                "--brats-region",
                args.brats_region,
                "--output-dir",
                str(volume_dir),
            ]

            code, stdout, stderr = run_command(combined_cmd)
            if code != 0:
                row.update({"status": "failed", "error": stderr.strip() or stdout.strip()})
                writer.writerow(row)
                csv_file.flush()
                continue

            combined_values = parse_key_values(stdout)
            code, volume_stdout, volume_stderr = run_command(volume_cmd)
            if code != 0:
                row.update({"status": "failed", "error": volume_stderr.strip() or volume_stdout.strip()})
                writer.writerow(row)
                csv_file.flush()
                continue

            parse_key_values(volume_stdout)
            combined_images = sorted(combined_dir.glob(f"{patient}_{args.modality}_slice*_combined.jpg"))
            report_path = volume_dir / f"{patient}_{args.brats_region}_volume_report.txt"
            row.update(
                {
                    "combined_image": str(combined_images[-1]) if combined_images else "",
                    "volume_report": str(report_path),
                    "mesh_obj": str(volume_dir / f"{patient}_{args.brats_region}_tumor_mesh.obj"),
                    "mesh_png": str(volume_dir / f"{patient}_{args.brats_region}_tumor_3d.png"),
                    "tumor_volume_cm3": read_volume_cm3(report_path),
                    "slice": combined_values.get("slice", ""),
                    "classification": combined_values.get("classification", ""),
                }
            )
            writer.writerow(row)
            csv_file.flush()

    print(f"Summary: {summary_path}")
    print(f"2D outputs: {combined_dir}")
    print(f"3D outputs: {volume_dir}")


if __name__ == "__main__":
    main()
