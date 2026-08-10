# KAPUTT Damage Detection

A computer vision project for detecting defects in product images using a PyTorch neural network trained on the [KAPUTT dataset](https://huggingface.co/datasets/amazon/kaputt).

The goal of this project is to build a binary image classifier that determines whether a product image contains a defect.

## Overview

The model takes an image of a product as input and predicts the probability that the image contains a defect.

```text
Product Image
     ↓
Resize to 224 × 224
     ↓
Tensor
     ↓
Neural Network
     ↓
Logits
     ↓
Sigmoid
     ↓
Defect Probability
```

A probability above the classification threshold is interpreted as a defective product.

## Dataset

This project uses the **KAPUTT dataset** from Amazon Research.

The dataset contains images of products along with metadata describing whether each image contains a defect.

The full dataset is **not stored in this repository** because of its large size.

Instead, the repository includes `download.py`, which downloads and prepares the required dataset automatically.

### Download the dataset

After cloning the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd DamageDetection
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python download.py
```

The script:

1. Downloads the KAPUTT dataset metadata.
2. Downloads the image archive.
3. Extracts the required images.
4. Creates the training and test datasets.
5. Generates the corresponding `labels.csv` files.
6. Removes the large downloaded archive after extraction.
7. Prints the number of images and labels downloaded.

The processed dataset is organized as:

```text
data/
└── processed/
    └── data/
        ├── train/
        │   ├── images/
        │   └── labels.csv
        │
        └── test/
            ├── images/
            └── labels.csv
```

The dataset itself is excluded from Git using `.gitignore`.

## Model

The project uses a PyTorch neural network for binary classification.

The model receives RGB images and produces a single output representing the model's confidence that the image contains a defect.

The output is converted into a probability using the sigmoid function:

```text
logit → sigmoid → probability
```

The model is trained using:

* **Framework:** PyTorch
* **Loss:** `BCEWithLogitsLoss`
* **Optimizer:** Adam
* **Input:** RGB images
* **Input resolution:** 224 × 224
* **Task:** Binary classification

## Training

Training is performed using a PyTorch `DataLoader`.

For example, with a batch size of 64:

```text
64 images
    ↓
Model
    ↓
64 predictions
    ↓
Loss
    ↓
Backpropagation
    ↓
Weight update
```

One epoch consists of processing the entire training dataset.

The model saves a checkpoint after each epoch.

Checkpoints are stored in:

```text
models/
└── checkpoints/
    └── latest.pt
```

The checkpoint contains the model and optimizer state, allowing training to resume from where it stopped.

## Running Training

From the project root:

```bash
python main.py
```

The training process loads the training dataset, creates the model, trains it, and evaluates it on the test dataset.

The training configuration can be modified in:

```text
src/config.py
```

For example:

```python
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 30
```

The appropriate batch size and learning rate may vary depending on the hardware being used.

## Prediction

The project also provides functionality for predicting the defect probability of an individual image.

Example:

```python
from torchvision import transforms

from src.predict import predict_probability

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

probability = predict_probability(
    model,
    "path/to/image.jpg",
    transform
)

print(f"Defect probability: {probability:.2%}")
```

The prediction pipeline:

```text
Image path
    ↓
PIL Image
    ↓
RGB conversion
    ↓
Resize
    ↓
Tensor
    ↓
Batch dimension
    ↓
Model
    ↓
Sigmoid
    ↓
Defect probability
```

## Project Structure

```text
DamageDetection/
│
├── data/
│   ├── raw/
│   │   └── ...
│   │
│   └── processed/
│       └── data/
│           ├── train/
│           │   ├── images/
│           │   └── labels.csv
│           │
│           └── test/
│               ├── images/
│               └── labels.csv
│
├── models/
│   └── checkpoints/
│       └── latest.pt
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   └── utils.py
│
├── .gitignore
├── download.py
├── main.py
├── requirements.txt
└── README.md
```

## Hardware

Training can be performed on a GPU.

The project was tested with CUDA-enabled PyTorch and can take advantage of GPUs such as the NVIDIA A100.

Check whether PyTorch can access CUDA:

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

Example output:

```text
CUDA available: True
GPU: NVIDIA A100-SXM4-40GB
```

CPU training is also possible, but will be significantly slower for a dataset of this size.

## Reproducibility

The project uses a fixed random seed for reproducible dataset splitting and model initialization.

The seed is configured in:

```text
src/config.py
```

The training checkpoint also stores the optimizer and model state so training can be resumed.

## Future Improvements

Potential improvements include:

* Add data augmentation.
* Add image normalization using ImageNet statistics.
* Experiment with different learning rates.
* Add learning-rate scheduling.
* Add validation data during training.
* Track precision, recall, and F1 score.
* Address class imbalance if necessary.
* Compare the custom neural network against pretrained CNN architectures.
* Experiment with transfer learning using ResNet, EfficientNet, or similar architectures.
* Add a user-facing inference application.
* Add visualization of model predictions and incorrect classifications.

## License

This project is for educational and research purposes.

The KAPUTT dataset is provided by Amazon Research and is subject to its own dataset terms and license.

See the original dataset documentation before redistributing or using the dataset.
