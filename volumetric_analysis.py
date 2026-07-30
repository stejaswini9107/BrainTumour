import argparse
from pathlib import Path

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def natural_key(path):
    text = Path(path).stem
    parts = []
    current = ""
    is_digit = text[:1].isdigit()
    for char in text:
        if char.isdigit() == is_digit:
            current += char
        else:
            parts.append(int(current) if is_digit else current.lower())
            current = char
            is_digit = char.isdigit()
    if current:
        parts.append(int(current) if is_digit else current.lower())
    return parts


def load_mask_stack(mask_dir, threshold):
    mask_paths = sorted(
        [path for path in Path(mask_dir).iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS],
        key=natural_key,
    )
    if not mask_paths:
        raise FileNotFoundError(f"No mask images found in {mask_dir}")

    masks = []
    first_shape = None
    for path in mask_paths:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if first_shape is None:
            first_shape = mask.shape
        elif mask.shape != first_shape:
            mask = cv2.resize(mask, (first_shape[1], first_shape[0]), interpolation=cv2.INTER_NEAREST)
        masks.append(mask > threshold)

    if not masks:
        raise ValueError(f"No readable masks found in {mask_dir}")
    return np.stack(masks, axis=0).astype(np.uint8)


def load_mat_mask_stack(mat_dir):
    mat_paths = sorted(Path(mat_dir).glob("*.mat"), key=natural_key)
    if not mat_paths:
        raise FileNotFoundError(f"No .mat files found in {mat_dir}")

    masks = []
    first_shape = None
    for path in mat_paths:
        with h5py.File(path, "r") as file:
            mask = np.array(file["cjdata"]["tumorMask"]).T
        if first_shape is None:
            first_shape = mask.shape
        elif mask.shape != first_shape:
            mask = cv2.resize(mask.astype("uint8"), (first_shape[1], first_shape[0]), interpolation=cv2.INTER_NEAREST)
        masks.append(mask > 0)

    return np.stack(masks, axis=0).astype(np.uint8)


def load_brats_patient(patient_dir, region):
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("BraTS NIfTI loading requires nibabel. Install it with: pip install nibabel") from exc

    patient_dir = Path(patient_dir)
    matches = sorted(patient_dir.glob("*seg.nii.gz")) + sorted(patient_dir.glob("*seg.nii"))
    if not matches:
        raise FileNotFoundError(f"No BraTS segmentation file found in {patient_dir}")

    image = nib.load(str(matches[0]))
    seg = image.get_fdata().astype("uint8")
    labels = sorted(int(value) for value in np.unique(seg) if value > 0)

    if region == "whole":
        mask = seg > 0
    elif region == "label1":
        mask = seg == 1
    elif region == "label2":
        mask = seg == 2
    elif region == "label3":
        mask = seg == 3
    else:
        raise ValueError(f"Unsupported BraTS region: {region}")

    # NIfTI is typically stored as (x, y, z). Use (z, y, x) for the mask volume.
    spacing_xyz = image.header.get_zooms()[:3]
    spacing_zyx = np.array([spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]], dtype=float)
    mask_volume = np.moveaxis(mask, 2, 0).astype("uint8")
    return mask_volume, spacing_zyx, labels, matches[0]


def calculate_volume(mask_volume, spacing):
    voxel_count = int(mask_volume.sum())
    voxel_volume = float(spacing[0] * spacing[1] * spacing[2])
    volume_mm3 = voxel_count * voxel_volume
    return voxel_count, volume_mm3, volume_mm3 / 1000.0


def run_marching_cubes(mask_volume, spacing):
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise ImportError(
            "Marching Cubes requires scikit-image. Install it with: pip install scikit-image"
        ) from exc

    padded = np.pad(mask_volume.astype("float32"), 1, mode="constant")
    if padded.max() <= 0:
        raise ValueError("Mask volume is empty, so no tumor surface can be reconstructed.")

    verts, faces, normals, values = marching_cubes(
        padded,
        level=0.5,
        spacing=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
    )
    verts -= np.array(spacing, dtype=np.float32)
    return verts, faces


def save_obj(path, verts, faces):
    with Path(path).open("w", encoding="utf-8") as file:
        for z, y, x in verts:
            file.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for face in faces:
            a, b, c = face + 1
            file.write(f"f {a} {b} {c}\n")


def save_render(path, verts, faces):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    mesh = Poly3DCollection(verts[faces][:, :, ::-1], alpha=0.75)
    mesh.set_facecolor((0.9, 0.1, 0.1))
    mesh.set_edgecolor((0.35, 0.02, 0.02))
    mesh.set_linewidth(0.05)
    ax.add_collection3d(mesh)

    xyz = verts[:, ::-1]
    ax.set_xlim(xyz[:, 0].min(), xyz[:, 0].max())
    ax.set_ylim(xyz[:, 1].min(), xyz[:, 1].max())
    ax.set_zlim(xyz[:, 2].min(), xyz[:, 2].max())
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Slice")
    ax.set_title("3D Tumor Reconstruction")
    ax.view_init(elev=25, azim=45)
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Estimate tumor volume and reconstruct a 3D mesh from mask slices.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mask-dir", help="Folder containing ordered binary/predicted mask images")
    source.add_argument("--mat-dir", help="Folder containing .mat files with cjdata/tumorMask")
    source.add_argument("--brats-patient", help="BraTS patient folder containing *seg.nii.gz")
    parser.add_argument(
        "--brats-region",
        default="whole",
        choices=["whole", "label1", "label2", "label3"],
        help="BraTS tumor region from segmentation labels",
    )
    parser.add_argument("--spacing", nargs=3, type=float, metavar=("Z", "Y", "X"))
    parser.add_argument("--threshold", type=int, default=127, help="Mask threshold for image masks")
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "volumetric_analysis"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_note = ""
    if args.mask_dir:
        mask_volume = load_mask_stack(args.mask_dir, args.threshold)
        source_name = Path(args.mask_dir).name
        spacing = np.array(args.spacing if args.spacing else [1.0, 1.0, 1.0], dtype=float)
    elif args.mat_dir:
        mask_volume = load_mat_mask_stack(args.mat_dir)
        source_name = Path(args.mat_dir).name
        spacing = np.array(args.spacing if args.spacing else [1.0, 1.0, 1.0], dtype=float)
    else:
        mask_volume, brats_spacing, labels, seg_path = load_brats_patient(args.brats_patient, args.brats_region)
        source_name = f"{Path(args.brats_patient).name}_{args.brats_region}"
        spacing = np.array(args.spacing if args.spacing else brats_spacing, dtype=float)
        source_note = f"BraTS segmentation: {seg_path.name}; available labels: {labels}"

    voxel_count, volume_mm3, volume_cm3 = calculate_volume(mask_volume, spacing)
    verts, faces = run_marching_cubes(mask_volume, spacing)

    obj_path = output_dir / f"{source_name}_tumor_mesh.obj"
    png_path = output_dir / f"{source_name}_tumor_3d.png"
    report_path = output_dir / f"{source_name}_volume_report.txt"

    save_obj(obj_path, verts, faces)
    save_render(png_path, verts, faces)
    report_path.write_text(
        "\n".join(
            [
                f"source: {source_name}",
                source_note,
                f"mask shape (slices, height, width): {mask_volume.shape}",
                f"spacing (z, y, x): {spacing.tolist()}",
                f"tumor voxels: {voxel_count}",
                f"estimated volume: {volume_mm3:.3f} mm^3",
                f"estimated volume: {volume_cm3:.6f} cm^3",
                f"mesh vertices: {len(verts)}",
                f"mesh faces: {len(faces)}",
                f"mesh file: {obj_path}",
                f"render file: {png_path}",
            ]
        ),
        encoding="utf-8",
    )

    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
