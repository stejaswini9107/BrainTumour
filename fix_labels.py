import os
import numpy as np

label_dir = "datasets/labels/train"

for file in os.listdir(label_dir):
    path = os.path.join(label_dir, file)

    new_lines = []

    with open(path, "r") as f:
        data = f.read().strip().split()

    i = 0
    while i < len(data):
        cls = data[i]
        i += 1

        coords = []

        # read all numbers until next class or end
        while i < len(data) and not data[i].isdigit() and not (data[i] in ["0","1","2"]):
            coords.append(float(data[i]))
            i += 1

        coords = list(map(float, coords))

        # split x,y pairs
        xs = coords[0::2]
        ys = coords[1::2]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # convert to YOLO format
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        w = (x_max - x_min)
        h = (y_max - y_min)

        new_lines.append(f"{cls} {x_center} {y_center} {w} {h}")

    with open(path, "w") as f:
        f.write("\n".join(new_lines))

print("DONE: Converted polygons → YOLO bounding boxes")