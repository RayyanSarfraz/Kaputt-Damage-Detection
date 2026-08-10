import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from .model import DamageDetectionModel
from .dataset import KaputtDataset
from .config import BATCH_SIZE, EPOCHS, DEVICE, LEARNING_RATE
from .utils import load_checkpoint, save_checkpoint

from tqdm.auto import tqdm


def train_model(model, load_data, optimizer, loss_fn):

    model.to(DEVICE)

    checkpoint = load_checkpoint(
        model,
        optimizer,
        path="models/checkpoints/latest.pt",
        device=DEVICE
    ) 

    start_epoch = checkpoint["epoch"] + 1

    progress_bar = tqdm(
        range(start_epoch, EPOCHS),
        initial=start_epoch,
        total=EPOCHS,
        leave=True
    )

    for epoch in range(start_epoch, EPOCHS):

        # print(f"\nEPOCH #{epoch}")
        # print("-" * 20)

        model.train()

        train_loss = 0

        progress_bar = tqdm(
            load_data,
            desc=f"Epoch {epoch}"
        )

        for batch_idx, (images, label) in enumerate(progress_bar):

            images = images.to(DEVICE)
            label = label.to(DEVICE)

            y_logits = model(images).squeeze()

            loss = loss_fn(y_logits, label)
            train_loss += loss.item()

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            progress_bar.set_postfix(
                batch=batch_idx + 1,
                loss=f"{loss.item():.4f}"
            )

        train_loss /= len(load_data)

        print(f"Loss: {train_loss:.4f}")

        save_checkpoint(
            model,
            optimizer,
            epoch,
            loss=train_loss,
            path="models/checkpoints/latest.pt"
        )
        
