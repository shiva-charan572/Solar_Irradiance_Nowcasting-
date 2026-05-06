import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class CloudDataset(Dataset):
    def __init__(self, folder):
        self.folder = folder

        self.files = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        print("Loaded images:", len(self.files))

    def __len__(self):
        return len(self.files) - 5

    def __getitem__(self, idx):
        sequence = []

        for i in range(5):
            path = os.path.join(self.folder, self.files[idx + i])

            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0

            sequence.append(img)

        target_path = os.path.join(self.folder, self.files[idx + 5])

        target = cv2.imread(target_path)
        target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
        target = target.astype(np.float32) / 255.0

        sequence = np.array(sequence)
        sequence = torch.tensor(sequence).permute(0, 3, 1, 2)
        target = torch.tensor(target).permute(2, 0, 1)

        return sequence, target