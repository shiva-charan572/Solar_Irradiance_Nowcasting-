import cv2
import os

folder = "../data/raw/satellite_images"

files = sorted([
    f for f in os.listdir(folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

img = cv2.imread(os.path.join(folder, files[0]))

h, w = img.shape[:2]

crop = img[h//4:3*h//4, w//4:3*w//4]

os.makedirs("../results/roi", exist_ok=True)
cv2.imwrite("../results/roi/roi.jpg", crop)

print("ROI saved")