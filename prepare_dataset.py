import os
import cv2
import h5py
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = "datasets"
MAT_DIR = os.path.join(ROOT, "brainTumorDataPublic_1766")

IMG_TRAIN = os.path.join(ROOT, "images", "train")
IMG_VAL = os.path.join(ROOT, "images", "val")

LBL_TRAIN = os.path.join(ROOT, "labels", "train")
LBL_VAL = os.path.join(ROOT, "labels", "val")

for d in [IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL]:
    os.makedirs(d, exist_ok=True)

mat_files = [f for f in os.listdir(MAT_DIR) if f.endswith(".mat")]

print(f"Found {len(mat_files)} MAT files")

train_files, val_files = train_test_split(
    mat_files,
    test_size=0.2,
    random_state=42
)

def process_file(fname, img_dir, lbl_dir):
    path = os.path.join(MAT_DIR, fname)

    try:
        with h5py.File(path, "r") as f:
            cj = f["cjdata"]

            image = np.array(cj["image"]).T
            mask = np.array(cj["tumorMask"]).T

        image = cv2.normalize(
            image,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        img_name = fname.replace(".mat", ".png")
        cv2.imwrite(
            os.path.join(img_dir, img_name),
            image
        )

        # Find contours from mask
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        label_path = os.path.join(
            lbl_dir,
            fname.replace(".mat", ".txt")
        )

        h, w = mask.shape

        with open(label_path, "w") as out:
            for cnt in contours:

                if len(cnt) < 3:
                    continue

                pts = cnt.reshape(-1, 2)

                coords = []

                for x, y in pts:
                    coords.append(str(float(x) / w))
                    coords.append(str(float(y) / h))

                out.write("0 " + " ".join(coords) + "\n")

        return True

    except Exception as e:
        print(f"Error processing {fname}: {e}")
        return False


count = 0
for f in train_files:
    if process_file(f, IMG_TRAIN, LBL_TRAIN):
        count += 1

print(f"Train files processed: {count}")

count = 0
for f in val_files:
    if process_file(f, IMG_VAL, LBL_VAL):
        count += 1

print(f"Validation files processed: {count}")

print("Dataset conversion complete.")