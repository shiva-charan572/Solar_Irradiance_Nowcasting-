import cv2
import numpy as np

img = cv2.imread("../results/predicted_frames/predicted_color.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

x, y = 64, 64

pixel = img[y, x]

brightness = np.mean(pixel)

cloud_opacity = 1 - (brightness / 255)

base_ghi = 1000
predicted_ghi = base_ghi * (1 - cloud_opacity)

print("Pixel RGB:", pixel)
print("Cloud opacity:", round(cloud_opacity, 2))
print("Predicted GHI:", round(predicted_ghi, 2), "W/m²")