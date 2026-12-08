"""
File: 13.test_preprocessing.py

Purpose:
    Test the shared preprocessing function on images
    from the frozen training and development splits.

    Verify image shape, data type, normalization,
    and numerical validity.
"""

from pathlib import Path
import csv

import torch

from preprocessing import preprocess_xray


ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "splits"

SAMPLES_PER_SPLIT = 5


def test_split(split_name):
    """Validate preprocessing on sample images from one split."""

    split_path = SPLIT_DIR / f"{split_name}.csv"

    with split_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        records = list(csv.DictReader(file))

    if len(records) < SAMPLES_PER_SPLIT:
        raise ValueError(f"Insufficient images in {split_name}")

    print(f"\nTesting {split_name} split...")

    # Test five images from the frozen partition.
    for record in records[:SAMPLES_PER_SPLIT]:

        image_path = ROOT / record["image_path"]
        tensor = preprocess_xray(image_path)

        # Validate encoder input requirements.
        assert tensor.shape == (1, 224, 224)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all().item()

        # TorchXRayVision intensity normalization.
        assert tensor.min().item() >= -1024.01
        assert tensor.max().item() <= 1024.01

        print(
            f"  {record['study_id']}: PASSED "
            f"| shape={tuple(tensor.shape)}"
        )

    print(f"{split_name.upper()} validation: PASSED")


def main():
    """Run preprocessing tests without changing dataset files."""

    print("Starting preprocessing validation...")

    test_split("train")
    test_split("dev")

    print("\nAll preprocessing validation checks passed!")


if __name__ == "__main__":
    main()