"""
File: 4.audit_images.py

Purpose:
    Audit chest X-ray PNG files for:
    1. Missing images
    2. Image decoding failures
    3. Image dimensions and formats
    4. Exact duplicate image content

Input:
    data/manifests/initial_manifest.csv

Outputs:
    data/manifests/image_audit.csv
    data/manifests/exact_duplicate_groups.csv

Note:
    This script does not modify or delete images.
"""

from pathlib import Path
from collections import defaultdict
from PIL import Image
import csv
import hashlib


# Set project paths relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
MANIFEST_FILE = MANIFEST_DIR / "initial_manifest.csv"

AUDIT_FILE = MANIFEST_DIR / "image_audit.csv"
DUPLICATE_FILE = MANIFEST_DIR / "exact_duplicate_groups.csv"


def calculate_sha256(image_path):
    """Calculate a file hash to detect byte-identical images."""

    sha256 = hashlib.sha256()

    # Read in chunks to avoid loading entire files into memory.
    with image_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def inspect_image(record):
    """Check image integrity and collect image metadata."""

    image_path = PROJECT_ROOT / record["image_path"]

    result = {
        "study_id": record["study_id"],
        "image_id": record["image_id"],
        "image_path": record["image_path"],
        "status": "valid",
        "width": "",
        "height": "",
        "mode": "",
        "format": "",
        "sha256": "",
        "error": "",
    }

    # Check whether the image exists.
    if not image_path.is_file():
        result["status"] = "missing"
        result["error"] = "Image file does not exist"
        return result

    try:
        # Verify the PNG file structure.
        with Image.open(image_path) as image:
            image.verify()

        # Reopen the file because verify() invalidates
        # the image object for subsequent pixel loading.
        with Image.open(image_path) as image:
            image.load()

            result["width"] = image.width
            result["height"] = image.height
            result["mode"] = image.mode
            result["format"] = image.format

        # Hash only images that pass decoding checks.
        result["sha256"] = calculate_sha256(image_path)

    except (OSError, ValueError) as error:
        result["status"] = "corrupted"
        result["error"] = str(error)

    return result


def save_csv(file_path, records, columns):
    """Save audit records with a consistent CSV schema."""

    with file_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def main():
    """Run the image audit and produce duplicate reports."""

    # Read the initial image-report manifest.
    with MANIFEST_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        manifest = list(csv.DictReader(file))

    if not manifest:
        raise ValueError("The input manifest is empty.")

    print("Starting chest X-ray image audit...")
    print(f"Image references to inspect: {len(manifest)}")

    audit_records = []
    hash_groups = defaultdict(list)

    for index, record in enumerate(manifest, start=1):

        # Validate this image and collect its metadata.
        result = inspect_image(record)
        audit_records.append(result)

        # Store valid images by their content hash.
        if result["status"] == "valid":
            hash_groups[result["sha256"]].append(result)

        # Display progress every 500 images.
        if index % 500 == 0:
            print(f"Inspected {index}/{len(manifest)} images")

    # Find identical images, including across studies.
    duplicate_records = []
    duplicate_group_count = 0
    cross_study_group_count = 0

    for image_hash, images in hash_groups.items():

        if len(images) < 2:
            continue

        duplicate_group_count += 1

        # A cross-study group requires special attention
        # when preventing train/test data leakage.
        study_ids = {item["study_id"] for item in images}
        cross_study = len(study_ids) > 1

        if cross_study:
            cross_study_group_count += 1

        for item in images:
            duplicate_records.append({
                "group_id": duplicate_group_count,
                "study_id": item["study_id"],
                "image_id": item["image_id"],
                "sha256": image_hash,
                "cross_study": cross_study,
            })

    # Export the complete image audit.
    save_csv(
        AUDIT_FILE,
        audit_records,
        [
            "study_id", "image_id", "image_path",
            "status", "width", "height",
            "mode", "format", "sha256", "error",
        ],
    )

    # Export exact duplicate groups separately.
    save_csv(
        DUPLICATE_FILE,
        duplicate_records,
        [
            "group_id", "study_id", "image_id",
            "sha256", "cross_study",
        ],
    )

    # Summarize inspection outcomes.
    valid_count = sum(
        row["status"] == "valid" for row in audit_records
    )

    missing_count = sum(
        row["status"] == "missing" for row in audit_records
    )

    corrupted_count = sum(
        row["status"] == "corrupted" for row in audit_records
    )

    print("\nIMAGE AUDIT SUMMARY")
    print("-" * 40)
    print(f"Total image references: {len(manifest)}")
    print(f"Valid images: {valid_count}")
    print(f"Missing images: {missing_count}")
    print(f"Corrupted images: {corrupted_count}")
    print(f"Exact duplicate groups: {duplicate_group_count}")
    print(f"Cross-study duplicate groups: {cross_study_group_count}")

    print(f"\nAudit saved: {AUDIT_FILE}")
    print(f"Duplicates saved: {DUPLICATE_FILE}")
    print("\nImage audit completed.")


if __name__ == "__main__":
    main()