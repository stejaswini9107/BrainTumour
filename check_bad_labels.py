import os

label_dir = "datasets/labels/train"

bad_files = []

for file in os.listdir(label_dir):
    path = os.path.join(label_dir, file)

    with open(path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        # YOLO must have exactly 5 values
        if len(parts) != 5:
            bad_files.append((file, "wrong columns", line))
            break

        try:
            cls, x, y, w, h = map(float, parts)

            # check range validity
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                bad_files.append((file, "out of range", line))
                break

        except:
            bad_files.append((file, "non-numeric", line))
            break

print("❌ Bad label files:", len(bad_files))
print(bad_files[:10])