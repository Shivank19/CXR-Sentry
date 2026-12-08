"""
File: 5.inspect_duplicates.py

Purpose:
    Inspect exact duplicate image groups identified
    during the chest X-ray image audit.

Input:
    data/manifests/exact_duplicate_groups.csv

Output:
    Console summary of duplicate image groups.

Note:
    This script does not modify or delete images.
"""

from pathlib import Path
from collections import defaultdict
import csv


# Define the project directory independently of
# the current CMD working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DUPLICATE_FILE = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "exact_duplicate_groups.csv"
)


def load_duplicate_records():
    """Read the duplicate-image CSV file."""

    if not DUPLICATE_FILE.is_file():
        raise FileNotFoundError(
            f"Duplicate file not found: {DUPLICATE_FILE}"
        )

    with DUPLICATE_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def inspect_duplicate_groups(records):
    """Display images belonging to each duplicate group."""

    # Collect images sharing the same exact-file hash.
    grouped_images = defaultdict(list)

    for record in records:
        grouped_images[record["group_id"]].append(record)

    print("\nDUPLICATE IMAGE INVESTIGATION")
    print("-" * 45)

    print(f"Duplicate groups: {len(grouped_images)}")

    for group_id, images in sorted(grouped_images.items()):

        print(f"\nGroup {group_id}")
        print(f"Number of images: {len(images)}")

        # Determine whether the images belong to
        # one study or several different studies.
        study_ids = {image["study_id"] for image in images}

        print(f"Study IDs: {sorted(study_ids)}")

        if len(study_ids) > 1:
            print("WARNING: Cross-study duplicate detected")
        else:
            print("Same-study duplicate")

        # Print every image identifier in the group.
        for image in images:
            print(f"  Image: {image['image_id']}")

    # Count additional image copies beyond one per group.
    redundant_copies = sum(
        len(images) - 1
        for images in grouped_images.values()
    )

    print("\nSUMMARY")
    print("-" * 45)
    print(f"Exact duplicate groups: {len(grouped_images)}")
    print(f"Redundant image copies: {redundant_copies}")


def main():
    """Run the duplicate inspection."""

    print("Starting duplicate image inspection...")

    records = load_duplicate_records()

    inspect_duplicate_groups(records)

    print("\nDuplicate inspection completed.")


if __name__ == "__main__":
    main()