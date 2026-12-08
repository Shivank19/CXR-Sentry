"""
File: 12.create_splits.py

Purpose:
    Divide the cleaned IU Chest X-Ray dataset into five
    reproducible, mutually exclusive study partitions.

Inputs:
    data/manifests/clean_studies.csv
    data/manifests/image_audit.csv

Outputs:
    data/splits/train.csv
    data/splits/dev.csv
    data/splits/prob_cal.csv
    data/splits/risk_cal.csv
    data/splits/test.csv
    data/splits/split_assignments.csv
    data/splits/split_config.json

Important:
    - Split at the study level, never the image level.
    - Check exact-image hash overlap between partitions.
    - Use a fixed random seed.
    - Do not use test data for model selection.
    - Patient-level independence cannot be guaranteed
      without reliable patient identifiers.
"""

from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import random


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = ROOT / "data" / "manifests"
SPLIT_DIR = ROOT / "data" / "splits"

CLEAN_FILE = MANIFEST_DIR / "clean_studies.csv"
IMAGE_AUDIT_FILE = MANIFEST_DIR / "image_audit.csv"

# Fixed seed makes random partitioning reproducible.
RANDOM_SEED = 5526

# Preserve the partition sizes from our proposal.
SPLIT_RATIOS = {
    "train": 0.55,
    "dev": 0.10,
    "prob_cal": 0.10,
    "risk_cal": 0.10,
    "test": 0.15,
}


# --------------------------------------------------
# 2. LOAD CSV FILES
# --------------------------------------------------

def load_csv(file_path):
    """Read a CSV file into a list of dictionaries."""

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required input missing: {file_path}"
        )

    with file_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def save_csv(file_path, records, columns):
    """Save records with a consistent column order."""

    with file_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(records)


# --------------------------------------------------
# 3. VALIDATE CLEAN STUDIES
# --------------------------------------------------

def validate_input(studies):
    """Validate the cleaned manifest before splitting."""

    if not studies:
        raise ValueError("The clean dataset is empty.")

    required_columns = {
        "study_id",
        "image_id",
        "image_path",
        "target_text",
        "view_label",
    }

    if not required_columns.issubset(studies[0]):
        raise ValueError(
            "Clean manifest is missing required columns."
        )

    # Do not ignore patient identifiers if someone
    # adds them to the manifest later.
    if any(row.get("patient_id", "").strip() for row in studies):
        raise ValueError(
            "Patient IDs detected. Use patient-grouped "
            "splitting rather than study-only splitting."
        )

    study_ids = set()
    image_ids = set()

    for row in studies:

        study_id = row["study_id"]
        image_id = row["image_id"]

        # Exactly one image should represent each study.
        if study_id in study_ids:
            raise ValueError(
                f"Repeated study ID: {study_id}"
            )

        if image_id in image_ids:
            raise ValueError(
                f"Repeated selected image: {image_id}"
            )

        study_ids.add(study_id)
        image_ids.add(image_id)

        # Reject missing training targets.
        if not row["target_text"].strip():
            raise ValueError(
                f"Empty report: {study_id}"
            )

        # Confirm that only frontal images were selected.
        if row["view_label"] != "FRONTAL":
            raise ValueError(
                f"Non-frontal image: {image_id}"
            )

        # Verify that the referenced PNG still exists.
        if not (ROOT / row["image_path"]).is_file():
            raise FileNotFoundError(
                f"Missing image: {image_id}"
            )

    print(f"Validated eligible studies: {len(studies)}")


# --------------------------------------------------
# 4. CALCULATE EXACT PARTITION SIZES
# --------------------------------------------------

def calculate_split_sizes(total):
    """
    Convert the requested percentages into integer counts.

    Use the largest-remainder method so:
    1. Counts add up to the total.
    2. Percentages remain as close as possible to
       the requested values.
    """

    if not math.isclose(
        sum(SPLIT_RATIOS.values()), 1.0
    ):
        raise ValueError("Split ratios must sum to 1.")

    exact_sizes = {
        name: total * ratio
        for name, ratio in SPLIT_RATIOS.items()
    }

    sizes = {
        name: math.floor(value)
        for name, value in exact_sizes.items()
    }

    # Distribute remaining studies to partitions
    # having the largest fractional remainders.
    remaining = total - sum(sizes.values())

    ranked = sorted(
        SPLIT_RATIOS,
        key=lambda name: (
            -(exact_sizes[name] - sizes[name]),
            list(SPLIT_RATIOS).index(name),
        ),
    )

    for name in ranked[:remaining]:
        sizes[name] += 1

    assert sum(sizes.values()) == total

    return sizes


# --------------------------------------------------
# 5. CREATE REPRODUCIBLE SPLITS
# --------------------------------------------------

def create_splits(studies):
    """Shuffle studies and assign each to one partition."""

    # Sort first to ensure input CSV row order does not
    # affect the randomized results.
    ordered_studies = sorted(
        studies,
        key=lambda row: row["study_id"],
    )

    # Use a local random generator with a fixed seed.
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(ordered_studies)

    sizes = calculate_split_sizes(len(ordered_studies))

    partitions = {}
    start = 0

    for split_name, count in sizes.items():

        end = start + count

        # Each study belongs to only one partition.
        partitions[split_name] = ordered_studies[start:end]

        start = end

    return partitions


# --------------------------------------------------
# 6. DATA LEAKAGE VALIDATION
# --------------------------------------------------

def validate_splits(partitions, image_audit):
    """Check study separation and exact-image duplication."""

    all_studies = []
    hash_to_splits = defaultdict(set)

    # Map each audited image ID to its SHA-256 hash.
    hash_lookup = {
        row["image_id"]: row["sha256"]
        for row in image_audit
        if row["status"] == "valid"
    }

    for split_name, records in partitions.items():

        for row in records:

            study_id = row["study_id"]
            image_id = row["image_id"]

            all_studies.append(study_id)

            image_hash = hash_lookup.get(image_id)

            if not image_hash:
                raise ValueError(
                    f"Missing image hash: {image_id}"
                )

            # Track which partitions contain each
            # exact image-content hash.
            hash_to_splits[image_hash].add(split_name)

    # No study may appear in multiple partitions.
    if len(all_studies) != len(set(all_studies)):
        raise ValueError(
            "Study leakage detected between partitions."
        )

    # Byte-identical selected images must not be
    # present in different partitions.
    overlapping_hashes = {
        image_hash: split_names
        for image_hash, split_names in hash_to_splits.items()
        if len(split_names) > 1
    }

    if overlapping_hashes:
        raise ValueError(
            "Exact-image leakage detected between splits."
        )

    print("Study overlap check: PASSED")
    print("Exact-image hash overlap check: PASSED")


# --------------------------------------------------
# 7. SAVE PARTITIONS AND CONFIGURATION
# --------------------------------------------------

def save_partitions(partitions):
    """Export all five split files and an assignment manifest."""

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve original cleaned manifest columns.
    columns = list(next(
        row
        for records in partitions.values()
        for row in records
    ).keys())

    assignments = []

    for split_name, records in partitions.items():

        # Sort exported rows for easier inspection.
        records = sorted(
            records,
            key=lambda row: row["study_id"],
        )

        output_path = SPLIT_DIR / f"{split_name}.csv"

        save_csv(output_path, records, columns)

        # Include the partition label in the master file.
        for row in records:
            assignments.append({
                **row,
                "split": split_name,
            })

        print(
            f"Saved {split_name}.csv: "
            f"{len(records)} studies"
        )

    # Export a complete mapping of study IDs to splits.
    assignments.sort(key=lambda row: row["study_id"])

    save_csv(
        SPLIT_DIR / "split_assignments.csv",
        assignments,
        columns + ["split"],
    )

    # Save the dataset fingerprint for reproducibility.
    source_hash = hashlib.sha256(
        CLEAN_FILE.read_bytes()
    ).hexdigest()

    config = {
        "random_seed": RANDOM_SEED,
        "split_ratios": SPLIT_RATIOS,
        "source_file": "clean_studies.csv",
        "source_sha256": source_hash,
        "total_studies": len(assignments),
        "split_counts": {
            name: len(records)
            for name, records in partitions.items()
        },
        "grouping": "study_id",
        "patient_level_independence": "not_verified",
    }

    with (SPLIT_DIR / "split_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(config, file, indent=4)


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():
    """Run the complete dataset partitioning workflow."""

    print("Starting reproducible dataset splitting...")

    studies = load_csv(CLEAN_FILE)
    image_audit = load_csv(IMAGE_AUDIT_FILE)

    # Validate dataset integrity first.
    validate_input(studies)

    # Create the five independent study partitions.
    partitions = create_splits(studies)

    # Verify study and exact-image separation.
    validate_splits(partitions, image_audit)

    # Save the partition files and reproducibility data.
    save_partitions(partitions)

    print("\nDATASET SPLIT SUMMARY")
    print("-" * 45)

    for name, records in partitions.items():

        percentage = (
            len(records) / len(studies) * 100
        )

        print(
            f"{name}: {len(records)} studies "
            f"({percentage:.2f}%)"
        )

    print(f"\nTotal studies: {len(studies)}")
    print(f"Random seed: {RANDOM_SEED}")

    print("\nAll split validation checks passed.")
    print("Dataset splitting completed.")


if __name__ == "__main__":
    main()