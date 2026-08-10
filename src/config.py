import torch

BATCH_SIZE = 64
LEARNING_RATE = 3e-4
EPOCHS = 30
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

KERNAL_SIZE = 2
STRIDE = 1
PADDING = 1