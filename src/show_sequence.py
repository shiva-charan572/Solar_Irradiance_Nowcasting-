import cv2
import matplotlib.pyplot as plt
import os

folder = "../data/processed"

files = sorted([
    f for f in os.listdir(folder)
    if f.endswith(".jpg")
])[:5]

plt.figure(figsize=(15, 3))

for i, f in enumerate(files):
    img = cv2.imread(os.path.join(folder, f), 0)

    plt.subplot(1, 5, i + 1)
    plt.imshow(img, cmap="gray")
    plt.title(f"Frame {i+1}")
    plt.axis("off")

plt.tight_layout()

os.makedirs("../results/graphs", exist_ok=True)
plt.savefig("../results/graphs/input_sequence.png")

plt.show()

print("Input sequence saved")