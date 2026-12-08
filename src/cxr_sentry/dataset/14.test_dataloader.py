"""
File: 14.test_dataloader.py

Purpose:
    Validate the PyTorch Dataset and DataLoaders for all
    five frozen IU Chest X-ray dataset partitions.

Checks:
    1. Every partition contains the expected number of studies.
    2. No study appears in more than one partition.
    3. Every split record matches the clean study manifest.
    4. DataLoader batches have correct shapes and types.
    5. Images and report texts remain correctly paired.
    6. Image tensors have finite, normalized values.

Note:
    Two batches are loaded from each split for testing.
    All manifest records are checked for consistency.
    Original datasets and split files are not modified.
"""

from pathlib import Path
import csv

import torch

from dataset import make_dataloader


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "splits"
CLEAN_FILE = ROOT / "data" / "manifests" / "clean_studies.csv"

EXPECTED_COUNTS = {
    "train": 2018,
    "dev": 367,
    "prob_cal": 367,
    "risk_cal": 367,
    "test": 550,
}

BATCH_SIZE = 4
BATCHES_TO_TEST = 2

# Fields used to verify image-report alignment.
MATCH_FIELDS = (
    "study_id",
    "image_id",
    "image_path",
    "target_text",
    "findings",
    "impression",
)


# --------------------------------------------------
# 2. CSV HELPER
# --------------------------------------------------

def read_csv(path):
    """Load a CSV file as a list of dictionaries."""

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


# --------------------------------------------------
# 3. VALIDATE ONE PARTITION
# --------------------------------------------------

def validate_split(split_name, clean_lookup):
    """
    Check manifest records and sampled DataLoader batches.

    Using shuffle=False allows exact alignment checks
    between CSV row positions and batch items.
    """

    split_file = SPLIT_DIR / f"{split_name}.csv"
    records = read_csv(split_file)

    expected_count = EXPECTED_COUNTS[split_name]

    assert len(records) == expected_count, (
        f"{split_name}: unexpected number of studies"
    )

    # Verify all split records against the clean manifest.
    for record in records:

        study_id = record["study_id"]

        assert study_id in clean_lookup, (
            f"Unknown study: {study_id}"
        )

        original = clean_lookup[study_id]

        for field in MATCH_FIELDS:
            assert record[field] == original[field], (
                f"Manifest mismatch: {study_id}, {field}"
            )

    # Do not shuffle during testing, so batch positions
    # correspond directly to CSV row positions.
    loader = make_dataloader(
        split_name,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    assert len(loader.dataset) == expected_count

    checked_images = 0

    for batch_index, batch in enumerate(loader):

        if batch_index >= BATCHES_TO_TEST:
            break

        images = batch["image"]
        batch_count = images.shape[0]

        # Validate the tensor format expected by DenseNet.
        assert images.shape == (
            batch_count, 1, 224, 224
        )

        assert images.dtype == torch.float32
        assert torch.isfinite(images).all().item()

        # Verify TorchXRayVision normalization bounds.
        assert images.min().item() >= -1024.01
        assert images.max().item() <= 1024.01

        # Confirm matching metadata and report text for
        # every image in the loaded batch.
        for index in range(batch_count):

            csv_index = (
                batch_index * BATCH_SIZE + index
            )

            expected = records[csv_index]

            assert (
                batch["study_id"][index]
                == expected["study_id"]
            )

            assert (
                batch["image_id"][index]
                == expected["image_id"]
            )

            assert (
                batch["target_text"][index]
                == expected["target_text"]
            )

            assert (
                batch["findings"][index]
                == expected["findings"]
            )

            assert (
                batch["impression"][index]
                == expected["impression"]
            )

            checked_images += 1

    print(
        f"{split_name}: PASSED "
        f"| studies={expected_count} "
        f"| images tested={checked_images}"
    )

    return {
        record["study_id"]
        for record in records
    }


# --------------------------------------------------
# 4. MAIN EXECUTION
# --------------------------------------------------

def main():
    """Validate all frozen partitions and their DataLoaders."""

    print("Starting DataLoader validation...\n")

    clean_records = read_csv(CLEAN_FILE)

    clean_lookup = {
        row["study_id"]: row
        for row in clean_records
    }

    # Detect duplicate study IDs before using the lookup.
    assert len(clean_lookup) == len(clean_records)

    all_seen_ids = set()

    for split_name in EXPECTED_COUNTS:

        study_ids = validate_split(
            split_name, clean_lookup
        )

        # A study must never appear in two partitions.
        overlap = all_seen_ids.intersection(study_ids)

        assert not overlap, (
            f"Study leakage detected: {overlap}"
        )

        all_seen_ids.update(study_ids)

    # Ensure all eligible studies appear exactly once.
    assert all_seen_ids == set(clean_lookup), (
        "Frozen splits do not cover the clean dataset"
    )

    print("\nDATALOADER VALIDATION SUMMARY")
    print("-" * 45)

    print(f"Total clean studies: {len(clean_records)}")
    print(f"Studies across splits: {len(all_seen_ids)}")
    print("Study overlap: NONE")
    print("Manifest alignment: PASSED")
    print("Batch image-report alignment: PASSED")
    print("Tensor validation: PASSED")
    print("\nAll DataLoader validation checks passed!")


if __name__ == "__main__":
    main()