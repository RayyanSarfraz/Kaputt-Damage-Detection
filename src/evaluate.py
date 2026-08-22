import torch
from tqdm.auto import tqdm

from .config import DEVICE
from .utils import accuracy, load_checkpoint


def evaluate_model(model, load_data, loss_fn):

    model.to(DEVICE)

    checkpoint = load_checkpoint(
        model=model,
        optimizer=None,
        path="models/checkpoints/latest.pt",
        device=DEVICE
    )

    model.eval()

    test_loss = 0
    test_accuracy = 0

    total_false = 0
    total_true = 0

    total_actual_true = 0
    total_actual_false = 0

    with torch.inference_mode():

        progress_bar = tqdm(load_data, leave=True)

        for images, labels in progress_bar:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Count actual labels
            total_actual_true += labels.sum().item()
            total_actual_false += (labels == 0).sum().item()

            # Run the entire batch through the model
            logits = model(images).squeeze()

            # Calculate loss
            loss = loss_fn(logits, labels)
            test_loss += loss.item()

            # Convert logits -> probabilities
            probabilities = torch.sigmoid(logits)

            # Convert probabilities -> predictions
            predictions = probabilities > 0.5

            # Count predictions
            total_true += predictions.sum().item()
            total_false += (predictions == 0).sum().item()

            # Calculate accuracy
            test_accuracy += accuracy(
                labels,
                predictions.float()
            )

            progress_bar.set_postfix(
                loss=loss.item()
            )

    test_loss /= len(load_data)
    test_accuracy /= len(load_data)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2%}")
    print()

    print(f"Total True predictions: {total_true}")
    print(f"Total False predictions: {total_false}")
    print()

    print(f"Total True Actual: {total_actual_true}")
    print(f"Total False Actual: {total_actual_false}")