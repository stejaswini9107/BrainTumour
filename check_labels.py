import cv2
import os

img_path = "datasets/images/train"
label_path = "datasets/labels/train"

img_file = os.listdir(img_path)[0]
label_file = img_file.replace(".png", ".txt").replace(".jpg", ".txt")

img = cv2.imread(os.path.join(img_path, img_file))
h, w, _ = img.shape

with open(os.path.join(label_path, label_file), "r") as f:
    for line in f.readlines():
        cls, x, y, bw, bh = map(float, line.split())

        x1 = int((x - bw/2) * w)
        y1 = int((y - bh/2) * h)
        x2 = int((x + bw/2) * w)
        y2 = int((y + bh/2) * h)

        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)

cv2.imshow("check labels", img)
cv2.waitKey(0)
cv2.destroyAllWindows()