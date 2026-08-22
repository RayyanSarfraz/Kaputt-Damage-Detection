import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from src.config import SEED, BATCH_SIZE, LEARNING_RATE, DEVICE
from src.train import train_model
from src.dataset import KaputtDataset
from src.model import DamageDetectionModel
from src.evaluate import evaluate_model

# Load and split the data
transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

train_dataset = KaputtDataset(
    image_dir="data/processed/data/train/images",
    labels_file="data/processed/data/train/labels.csv",
    transform=transform
)

test_dataset = KaputtDataset(
    image_dir="data/processed/data/test/images",
    labels_file="data/processed/data/test/labels.csv",
    transform=transform
)



train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True
)


#create model, optimizer and loss function
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

model = DamageDetectionModel(
    in_features=3,
    hidden_shape=64,
    out_label=1
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

num_positive = (train_dataset.labels["defect"] == 1).sum()
num_negative = (train_dataset.labels["defect"] == 0).sum()

pos_weight = torch.tensor(
    num_negative / num_positive,
    dtype=torch.float32,
    device=DEVICE
)

loss_fn = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# train the model 
train_model(
    model=model,
    load_data=train_loader,
    optimizer=optimizer,
    loss_fn=loss_fn
)

evaluate_model(
    model=model,
    load_data=test_loader,
    loss_fn=loss_fn
)