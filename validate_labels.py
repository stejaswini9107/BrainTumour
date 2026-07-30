import os

label_dir = "datasets/labels/train"

for file in os.listdir(label_dir):
    path = os.path.join(label_dir, file)

    with open(path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        print("values:", len(parts), parts[:10])

        # YOLO must be exactly 5 values
        if len(parts) != 5:
            print("❌ WRONG FORMAT IN:", file)
            exit()

print("✅ ALL LABELS ARE CORRECT YOLO FORMAT")