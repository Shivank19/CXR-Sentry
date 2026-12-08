"""
File: 11.review_clean_dataset.py

Purpose:
    Perform a visual quality review of the cleaned IU
    Chest X-ray dataset before freezing its study manifest.

Inputs:
    data/manifests/clean_studies.csv
    data/manifests/study_selection_audit.csv
    data/manifests/resolved_image_views.csv

Outputs:
    outputs/selected_frontal_review.jpg
    outputs/excluded_view_review.jpg

Note:
    This script only reads dataset files.
    It does not change image labels or exclusions.
"""

from pathlib import Path
from collections import defaultdict, Counter
import csv
import random

from PIL import Image, ImageOps, ImageDraw


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = ROOT / "data" / "manifests"
OUTPUT_DIR = ROOT / "outputs"

CLEAN_FILE = MANIFEST_DIR / "clean_studies.csv"
AUDIT_FILE = MANIFEST_DIR / "study_selection_audit.csv"
VIEW_FILE = MANIFEST_DIR / "resolved_image_views.csv"

# Fixed seed ensures reproducible sampling.
RANDOM_SEED = 5526
RNG = random.Random(RANDOM_SEED)

# Number of studies sampled from each category.
SINGLE_FRONTAL_SAMPLE = 6
MULTIPLE_FRONTAL_SAMPLE = 6
EXCLUDED_SAMPLE = 8

# Contact-sheet configuration.
COLUMNS = 3
CELL_WIDTH = 390
CELL_HEIGHT = 350


# --------------------------------------------------
# 2. CSV LOADING
# --------------------------------------------------

def load_csv(path):
    """Read a CSV file into a list of dictionaries."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing required file: {path}"
        )

    with path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def sample_studies(records, count):
    """Select a reproducible random sample."""

    records = sorted(
        records,
        key=lambda row: row["study_id"]
    )

    return RNG.sample(
        records,
        min(count, len(records))
    )


# --------------------------------------------------
# 3. CREATE CONTACT SHEETS
# --------------------------------------------------

def create_contact_sheet(records, output_path):
    """
    Create a contact sheet with image IDs and view labels.

    Each record contains:
        image metadata
        review category
    """

    if not records:
        print(f"No records available for {output_path.name}")
        return

    rows = (len(records) + COLUMNS - 1) // COLUMNS

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, entry in enumerate(records):

        record = entry["image"]
        category = entry["category"]

        image_path = ROOT / record["image_path"]

        # Calculate the image's position on the grid.
        column = index % COLUMNS
        row = index // COLUMNS

        x = column * CELL_WIDTH
        y = row * CELL_HEIGHT

        try:
            # Resize only for visualization.
            # Original image files remain unchanged.
            with Image.open(image_path) as source:
                image = ImageOps.contain(
                    source.convert("RGB"),
                    (350, 265)
                )

            image_x = x + (CELL_WIDTH - image.width) // 2

            sheet.paste(image, (image_x, y + 5))

        except (OSError, ValueError) as error:
            print(f"Image error: {image_path}: {error}")
            continue

        # Include enough information to trace each image
        # back to its original XML study.
        draw.text(
            (x + 10, y + 277),
            f"Study: {record['study_id']}",
            fill="black"
        )

        draw.text(
            (x + 10, y + 295),
            record["image_id"],
            fill="black"
        )

        draw.text(
            (x + 10, y + 313),
            f"{category} | {record['view_label']}",
            fill="black"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sheet.save(output_path, quality=95)

    print(f"Saved: {output_path}")
    print(f"Images displayed: {len(records)}")


# --------------------------------------------------
# 4. SELECT RECORDS FOR REVIEW
# --------------------------------------------------

def main():
    """Generate reproducible quality-review samples."""

    print("Starting clean dataset visual review...")

    clean = load_csv(CLEAN_FILE)
    audit = load_csv(AUDIT_FILE)
    views = load_csv(VIEW_FILE)

    # Group all images by study.
    images_by_study = defaultdict(list)

    for image in views:
        images_by_study[image["study_id"]].append(image)

    # Build a direct lookup for selected frontal images.
    selected_by_study = {
        record["study_id"]: record
        for record in clean
    }

    image_lookup = {
        record["image_id"]: record
        for record in views
    }

    # Separate selected studies by frontal candidate count.
    single_frontal = [
        row for row in audit
        if row["status"] == "SELECTED"
        and int(row["frontal_candidates"]) == 1
    ]

    multiple_frontal = [
        row for row in audit
        if row["status"] == "SELECTED"
        and int(row["frontal_candidates"]) > 1
    ]

    excluded = [
        row for row in audit
        if row["status"] == "EXCLUDE_NO_VALID_FRONTAL"
    ]

    held = [
        row for row in audit
        if row["status"] == "HOLD_FOR_VIEW_REVIEW"
    ]

    # Sample selected studies from both categories.
    selected_samples = (
        sample_studies(
            single_frontal, SINGLE_FRONTAL_SAMPLE
        )
        + sample_studies(
            multiple_frontal, MULTIPLE_FRONTAL_SAMPLE
        )
    )

    selected_review = []

    for item in selected_samples:

        study_id = item["study_id"]

        selected_image = selected_by_study[study_id]

        # Retrieve the original image-level metadata.
        image = image_lookup[selected_image["image_id"]]

        category = (
            "MULTIPLE_CANDIDATES"
            if int(item["frontal_candidates"]) > 1
            else "SINGLE_CANDIDATE"
        )

        selected_review.append({
            "image": image,
            "category": category
        })

    # Sample excluded studies and include all their images.
    excluded_samples = sample_studies(
        excluded, EXCLUDED_SAMPLE
    )

    excluded_review = []

    for item in excluded_samples + held:

        study_id = item["study_id"]

        # Showing all images provides context for why
        # the study had no selected frontal candidate.
        for image in sorted(
            images_by_study[study_id],
            key=lambda row: row["image_id"]
        ):
            excluded_review.append({
                "image": image,
                "category": item["status"]
            })

    # --------------------------------------------------
    # 5. GENERATE OUTPUT FILES
    # --------------------------------------------------

    create_contact_sheet(
        selected_review,
        OUTPUT_DIR / "selected_frontal_review.jpg"
    )

    create_contact_sheet(
        excluded_review,
        OUTPUT_DIR / "excluded_view_review.jpg"
    )

    # Print the complete study-selection distribution.
    status_counts = Counter(
        row["status"] for row in audit
    )

    print("\nFINAL VISUAL REVIEW SUMMARY")
    print("-" * 45)

    print(f"Clean studies: {len(clean)}")
    print(f"Studies with multiple frontal candidates: {len(multiple_frontal)}")
    print(f"Studies excluded without valid frontal: {len(excluded)}")
    print(f"Studies held for review: {len(held)}")

    print("\nSelection statuses:")
    for status, count in sorted(status_counts.items()):
        print(f"  {status}: {count}")

    print("\nVisual review samples created.")
    print("No dataset files were modified.")


if __name__ == "__main__":
    main()