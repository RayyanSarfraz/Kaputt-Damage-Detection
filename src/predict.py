import torch

from PIL import Image
from pathlib import Path
from .config import DEVICE

def predict_probability(model, image_path, transform):
    image_path = Path(image_path)

    image = Image.open(image_path).convert("RGB")

    image = transform(image)
    image = image.unsqueeze(dim=0)
    image = image.to(DEVICE)

    model.eval()

    with torch.inference_mode():
        y_logits = model(image)
        y_probability = torch.sigmoid(y_logits)

    return y_probability.item()