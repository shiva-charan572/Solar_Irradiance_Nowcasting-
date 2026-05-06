import os
import cv2
import torch
import numpy as np
from convlstm_model import ConvLSTMNet

device = "cpu"

model = ConvLSTMNet().to(device)
model.load_state_dict(torch.load("../model.pth", map_location=device))
model.eval()

folder = "../data/processed"

files = sorted([
    f for f in os.listdir(folder)
    if f.endswith(".jpg")
])

sequence = []

for i in range(5):
    path = os.path.join(folder, files[i])

    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    sequence.append(img)

sequence = np.array(sequence)
sequence = torch.tensor(sequence).permute(0, 3, 1, 2)
sequence = sequence.unsqueeze(0).float()

with torch.no_grad():
    pred = model(sequence).squeeze().permute(1, 2, 0).numpy()

pred = (pred * 255).astype(np.uint8)

save_path = "../results/predicted_frames/predicted_color.jpg"

# convert RGB -> BGR for saving
cv2.imwrite(save_path, cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))

print("Color prediction saved:", save_path)