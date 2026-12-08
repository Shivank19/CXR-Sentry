"""
File: dataset.py

Purpose:
    Provide a reusable PyTorch Dataset and DataLoader
    for the IU Chest X-ray report-generation project.

Inputs:
    data/splits/train.csv
    data/splits/dev.csv
    data/splits/prob_cal.csv
    data/splits/risk_cal.csv
    data/splits/test.csv

Each sample contains:
    - A preprocessed frontal chest X-ray tensor
    - Its corresponding radiology report text
    - Findings and impression text
    - Study and image identifiers

The Dataset loads images on demand and does not
modify the original data or frozen dataset splits.
"""

from pathlib import Path
import csv

import torch
from torch.utils.data import Dataset, DataLoader

from preprocessing import preprocess_xray


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"

RANDOM_SEED = 5526

VALID_SPLITS = {
    "train",
    "dev",
    "prob_cal",
    "risk_cal",
    "test",
}


# --------------------------------------------------
# 2. PYTORCH DATASET
# --------------------------------------------------

class RadiologyReportDataset(Dataset):
    """
    Load frontal chest X-rays and matching report text.

    Args:
        split_name:
            Name of a frozen dataset split.

    Returns from __getitem__:
        Dictionary containing the preprocessed image,
        target report, findings, impression, and IDs.
    """

    def __init__(self, split_name):
        """Load and validate the selected split manifest."""

        if split_name not in VALID_SPLITS:
            raise ValueError(
                f"Unknown split: {split_name}. "
                f"Choose from {sorted(VALID_SPLITS)}"
            )

        self.split_name = split_name

        self.csv_path = SPLIT_DIR / f"{split_name}.csv"

        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Split file not found: {self.csv_path}"
            )

        with self.csv_path.open(
            "r", newline="", encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            required_columns = {
                "study_id",
                "image_id",
                "image_path",
                "findings",
                "impression",
                "target_text",
                "view_label",
            }

            if not required_columns.issubset(
                reader.fieldnames or []
            ):
                raise ValueError(
                    f"Missing required columns in {self.csv_path}"
                )

            self.records = list(reader)

        if not self.records:
            raise ValueError(
                f"Split contains no studies: {split_name}"
            )

        # Check basic manifest consistency.
        study_ids = set()

        for record in self.records:

            study_id = record["study_id"]

            if study_id in study_ids:
                raise ValueError(
                    f"Duplicate study ID: {study_id}"
                )

            study_ids.add(study_id)

            if not record["target_text"].strip():
                raise ValueError(
                    f"Empty report for study: {study_id}"
                )

            if record["view_label"] != "FRONTAL":
                raise ValueError(
                    f"Non-frontal image: {record['image_id']}"
                )

    def __len__(self):
        """Return the number of studies in this split."""

        return len(self.records)

    def __getitem__(self, index):
        """
        Load one image and its corresponding report.

        The image is loaded lazily, keeping memory
        usage manageable for the full dataset.
        """

        record = self.records[index]

        # Resolve the stored image path relative to
        # the project root.
        image_path = (
            PROJECT_ROOT / record["image_path"]
        )

        # Reuse our verified preprocessing module.
        image_tensor = preprocess_xray(image_path)

        # Keep text as strings. Participant 1 will
        # tokenize reports using their chosen decoder.
        return {
            "image": image_tensor,
            "target_text": record["target_text"],
            "findings": record["findings"],
            "impression": record["impression"],
            "study_id": record["study_id"],
            "image_id": record["image_id"],
        }


# --------------------------------------------------
# 3. PYTORCH DATALOADER FACTORY
# --------------------------------------------------

def make_dataloader(
    split_name,
    batch_size=8,
    shuffle=None,
    num_workers=0,
):
    """
    Create a DataLoader for one frozen data split.

    Args:
        split_name: Dataset partition name.
        batch_size: Number of studies per batch.
        shuffle: Defaults to True only for training.
        num_workers: Defaults to 0 for Windows testing.

    Returns:
        torch.utils.data.DataLoader
    """

    dataset = RadiologyReportDataset(split_name)

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    # Training batches are shuffled.
    # Development, calibration, and testing batches
    # remain in a fixed order.
    if shuffle is None:
        shuffle = split_name == "train"

    # Seed the sampler for reproducible initial ordering.
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=False,
        generator=generator,
    )