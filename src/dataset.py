from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

from .config import DEVICE

class KaputtDataset():
    def __init__(self, image_dir, labels_file, transform=None):
        self.labels = pd.read_csv(labels_file)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, key):
        row = self.labels.iloc[key]

        image_path = self.image_dir / row["filename"]

        image = Image.open(image_path).convert("RGB")

        label = torch.tensor(
            row["defect"],
            dtype=torch.float32,
            device=DEVICE
        )

        if self.transform:
            image = self.transform(image)

        return image, label

