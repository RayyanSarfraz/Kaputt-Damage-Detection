from pathlib import Path
import shutil
import tarfile

import pandas as pd
from huggingface_hub import hf_hub_download


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "data"

ARCHIVE_DIR = RAW_DIR / "kaputt-release"
ARCHIVE_PATH = ARCHIVE_DIR / "query-image.tar.gz"

DATASETS_DIR = RAW_DIR / "kaputt-datasets"


# ============================================================
# Create directories
# ============================================================

RAW_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

(PROCESSED_DIR / "train" / "images").mkdir(
    parents=True,
    exist_ok=True
)

(PROCESSED_DIR / "test" / "images").mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Download metadata
# ============================================================

print("Downloading KAPUTT metadata...")

train_parquet = hf_hub_download(
    repo_id="amazon/kaputt",
    repo_type="dataset",
    filename="kaputt-release/query-train.parquet",
    local_dir=RAW_DIR
)

test_parquet = hf_hub_download(
    repo_id="amazon/kaputt",
    repo_type="dataset",
    filename="kaputt-release/query-test.parquet",
    local_dir=RAW_DIR
)

print("Metadata downloaded.")


# ============================================================
# Load metadata
# ============================================================

train_df = pd.read_parquet(train_parquet)
test_df = pd.read_parquet(test_parquet)

print(f"Training metadata rows: {len(train_df)}")
print(f"Test metadata rows: {len(test_df)}")


# ============================================================
# Download image archive
# ============================================================

print("\nDownloading KAPUTT image archive...")
print("This is a very large download.")

image_archive = hf_hub_download(
    repo_id="amazon/kaputt",
    repo_type="dataset",
    filename="kaputt-release/query-image.tar.gz",
    local_dir=RAW_DIR
)

print(f"Archive downloaded to: {image_archive}")


# ============================================================
# Extract archive
# ============================================================

print("\nExtracting images...")

with tarfile.open(image_archive, "r:gz") as tar:
    tar.extractall(RAW_DIR)

print("Extraction complete.")


# ============================================================
# Find extracted query images
# ============================================================

extracted_image_dir = (
    RAW_DIR
    / "data"
    / "train"
    / "query-data"
    / "image"
)

if not extracted_image_dir.exists():
    raise FileNotFoundError(
        f"Could not find extracted images at:\n"
        f"{extracted_image_dir}"
    )


# ============================================================
# Copy images into train/test directories
# ============================================================

def copy_dataset_images(df, destination_dir, dataset_name):
    """
    Copy images referenced by a parquet dataframe into
    the project's processed dataset directory.
    """

    print(f"\nProcessing {dataset_name} images...")

    copied = 0
    missing = 0

    for _, row in df.iterrows():

        capture_id = row["capture_id"]

        source = extracted_image_dir / f"{capture_id}.jpg"
        destination = destination_dir / f"{capture_id}.jpg"

        if source.exists():
            shutil.copy2(source, destination)
            copied += 1
        else:
            missing += 1

    print(f"{dataset_name} images copied: {copied}")
    print(f"{dataset_name} images missing: {missing}")

    return copied


train_image_count = copy_dataset_images(
    train_df,
    PROCESSED_DIR / "train" / "images",
    "Training"
)

test_image_count = copy_dataset_images(
    test_df,
    PROCESSED_DIR / "test" / "images",
    "Test"
)


# ============================================================
# Create labels.csv
# ============================================================

def create_labels(df, image_dir, output_path):

    # Only keep rows whose images actually exist
    existing_ids = {
        path.stem
        for path in image_dir.glob("*.jpg")
    }

    labels_df = df[
        df["capture_id"].isin(existing_ids)
    ].copy()

    labels_df["filename"] = (
        labels_df["capture_id"] + ".jpg"
    )

    labels_df = labels_df[
        ["filename", "defect"]
    ]

    labels_df.to_csv(
        output_path,
        index=False
    )

    return len(labels_df)


train_labels = create_labels(
    train_df,
    PROCESSED_DIR / "train" / "images",
    PROCESSED_DIR / "train" / "labels.csv"
)

test_labels = create_labels(
    test_df,
    PROCESSED_DIR / "test" / "images",
    PROCESSED_DIR / "test" / "labels.csv"
)


# ============================================================
# Delete downloaded archive
# ============================================================

print("\nDeleting image archive...")

archive_path = Path(image_archive)

if archive_path.exists():
    archive_path.unlink()

print("Archive deleted.")


# ============================================================
# Final summary
# ============================================================

print("\n" + "=" * 50)
print("KAPUTT DATASET SETUP COMPLETE")
print("=" * 50)

print(f"Training images: {train_image_count}")
print(f"Training labels: {train_labels}")

print(f"Test images:     {test_image_count}")
print(f"Test labels:     {test_labels}")

print(
    f"Total images:    "
    f"{train_image_count + test_image_count}"
)

print("\nDataset location:")
print(PROCESSED_DIR)