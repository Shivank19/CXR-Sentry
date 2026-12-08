"""
File: 17.validate_chexpert_logits.py

Purpose:
    Validate saved CheXpert DenseNet-121 inference results
    for the four non-test dataset partitions.

Checks:
    1. Every expected study has exactly one prediction.
    2. Study IDs and image IDs match the frozen split CSVs.
    3. All 11 supported findings have raw logit columns.
    4. Every raw logit is a finite numeric value.
    5. No study appears in multiple processed splits.

No files are modified.
The test split is deliberately excluded.
"""

from pathlib import Path
import csv
import math


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "data" / "splits"
PREDICTION_DIR = (
    ROOT / "outputs" / "verifier" / "raw_logits"
)

EXPECTED_COUNTS = {
    "train": 2018,
    "dev": 367,
    "prob_cal": 367,
    "risk_cal": 367,
}

EXPECTED_LOGIT_COLUMNS = {
    "logit_atelectasis",
    "logit_consolidation",
    "logit_pneumothorax",
    "logit_edema",
    "logit_effusion",
    "logit_pneumonia",
    "logit_cardiomegaly",
    "logit_lung_lesion",
    "logit_fracture",
    "logit_lung_opacity",
    "logit_enlarged_cardiomediastinum",
}


# --------------------------------------------------
# 2. CSV LOADER
# --------------------------------------------------

def read_csv(path):
    """Load CSV records and their column names."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

    with path.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        reader = csv.DictReader(file)

        columns = reader.fieldnames or []
        records = list(reader)

    return columns, records


# --------------------------------------------------
# 3. VALIDATE A SINGLE SPLIT
# --------------------------------------------------

def validate_split(split_name):
    """Validate prediction IDs and all saved logit values."""

    split_file = SPLIT_DIR / f"{split_name}.csv"

    prediction_file = (
        PREDICTION_DIR / f"{split_name}.csv"
    )

    _, split_records = read_csv(split_file)

    columns, predictions = read_csv(
        prediction_file
    )

    expected_count = EXPECTED_COUNTS[split_name]

    # Both files must contain exactly the expected count.
    assert len(split_records) == expected_count, (
        f"{split_name}: unexpected split size"
    )

    assert len(predictions) == expected_count, (
        f"{split_name}: unexpected prediction count"
    )

    # Check that all expected finding columns exist
    # and that there are no accidental extra logits.
    logit_columns = {
        column for column in columns
        if column.startswith("logit_")
    }

    assert logit_columns == EXPECTED_LOGIT_COLUMNS, (
        f"{split_name}: incorrect finding columns. "
        f"Missing: {EXPECTED_LOGIT_COLUMNS - logit_columns}; "
        f"Unexpected: {logit_columns - EXPECTED_LOGIT_COLUMNS}"
    )

    # Create a study-to-image mapping from the frozen split.
    expected_images = {}

    for record in split_records:

        study_id = record["study_id"]

        assert study_id not in expected_images, (
            f"Duplicate study in split: {study_id}"
        )

        expected_images[study_id] = record["image_id"]

    seen_studies = set()

    minimum = float("inf")
    maximum = float("-inf")

    for prediction in predictions:

        study_id = prediction["study_id"]
        image_id = prediction["image_id"]

        # Reject duplicate or unexpected study IDs.
        assert study_id not in seen_studies, (
            f"Duplicate prediction: {study_id}"
        )

        assert study_id in expected_images, (
            f"Unexpected study: {study_id}"
        )

        seen_studies.add(study_id)

        # Confirm this prediction belongs to the
        # correct image and correct dataset split.
        assert image_id == expected_images[study_id], (
            f"Image mismatch: {study_id}"
        )

        assert prediction["split"] == split_name, (
            f"Incorrect split label: {study_id}"
        )

        # Raw logits must be valid floating-point values.
        for column in EXPECTED_LOGIT_COLUMNS:

            score = float(prediction[column])

            assert math.isfinite(score), (
                f"Non-finite {column} for {study_id}"
            )

            minimum = min(minimum, score)
            maximum = max(maximum, score)

    # Ensure that no expected study is missing.
    assert seen_studies == set(expected_images), (
        f"Missing predictions in {split_name}"
    )

    print(
        f"{split_name}: PASSED "
        f"| studies={len(predictions)} "
        f"| findings={len(EXPECTED_LOGIT_COLUMNS)}"
    )

    print(
        f"  Raw logit range: "
        f"[{minimum:.4f}, {maximum:.4f}]"
    )

    return seen_studies


# --------------------------------------------------
# 4. MAIN VALIDATION
# --------------------------------------------------

def main():
    """Validate all non-test classifier predictions."""

    print("Starting CheXpert prediction validation...\n")

    all_studies = set()
    total_predictions = 0

    for split_name in EXPECTED_COUNTS:

        study_ids = validate_split(split_name)

        # Ensure no study was assigned to more
        # than one processed partition.
        overlap = all_studies.intersection(study_ids)

        assert not overlap, (
            f"Cross-split study overlap: {overlap}"
        )

        all_studies.update(study_ids)

        total_predictions += len(study_ids)

    print("\nCHEXPERT PREDICTION VALIDATION SUMMARY")
    print("-" * 45)

    print(f"Validated predictions: {total_predictions}")
    print(f"Supported findings: {len(EXPECTED_LOGIT_COLUMNS)}")
    print("Study/image matching: PASSED")
    print("Cross-split overlap: NONE")
    print("Finite raw logits: PASSED")
    print("Test partition: NOT ACCESSED")

    print("\nAll CheXpert prediction checks passed!")


if __name__ == "__main__":
    main()