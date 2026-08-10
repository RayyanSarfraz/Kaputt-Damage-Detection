import torch
import matplotlib.pyplot as plt
from pathlib import Path

def accuracy(y_true, y_pred):
    correct = (y_true == y_pred).sum().item()
    total = y_true.numel()

    return correct / total

def save_checkpoint(
        model,
        optimizer,
        epoch,
        loss,
        path
):
    checkpoint = {
        "epoch" : epoch,
        "model_state_dict" : model.state_dict(),
        "optimizer_state_dict" : optimizer.state_dict(),
        "loss" : loss
    }

    torch.save(checkpoint, path)
    

def load_checkpoint(
        model,
        optimizer,
        path,
        device
):

    if not Path(path).exists():
        return{
            "epoch" : -1,
            "loss" : None
        }
    
    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint

def plot_loss():
    pass
