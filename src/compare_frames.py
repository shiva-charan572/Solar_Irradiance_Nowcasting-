import cv2
import matplotlib.pyplot as plt
import os

folder = "../data/processed"

files = sorted([
    f for f in os.listdir(folder)
    if f.endswith(".jpg")
])

actual = cv2.imread(os.path.join(folder, files[5]), 0)
pred = cv2.imread("../results/predicted_frames/predicted.jpg", 0)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Actual Frame")
plt.imshow(actual, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Predicted Frame")
plt.imshow(pred, cmap="gray")
plt.axis("off")

plt.tight_layout()

os.makedirs("../results/graphs", exist_ok=True)
plt.savefig("../results/graphs/comparison.png")

plt.show()

print("Comparison saved")