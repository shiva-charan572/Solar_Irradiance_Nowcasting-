import os
import cv2

RAW_PATH = r"data/raw/satellite_images"
PROCESSED_PATH = r"data/processed"

os.makedirs(PROCESSED_PATH, exist_ok=True)

count = 0

for file in sorted(os.listdir(RAW_PATH)):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(RAW_PATH, file)

        img = cv2.imread(path)

        if img is None:
            continue

        img = cv2.resize(img, (128, 128))

        save_path = os.path.join(PROCESSED_PATH, f"frame_{count:04d}.jpg")
        cv2.imwrite(save_path, img)

        count += 1

print(f"Processed {count} color images successfully")