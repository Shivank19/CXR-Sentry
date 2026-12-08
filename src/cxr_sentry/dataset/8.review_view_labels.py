"""
File: 8.review_view_labels.py

Purpose:
    Investigate ambiguous frontal/lateral image labels.

    Identify images that:
    1. Appear in both official NLM view-label lists.
    2. Appear in neither official label list.

    Generate a contact sheet containing these images
    and the other images from their respective studies.

Inputs:
    data/manifests/initial_manifest.csv
    data/manifests/nlm_view_labels/frontal_final.csv
    data/manifests/nlm_view_labels/lateral_final.csv

Outputs:
    data/manifests/view_label_issues.csv
    outputs/ambiguous_view_review.png

Note:
    Original image files are never modified.
"""

from pathlib import Path
from collections import defaultdict
import csv

from PIL import Image, ImageDraw, ImageOps


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
LABEL_DIR = MANIFEST_DIR / "nlm_view_labels"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MANIFEST_FILE = MANIFEST_DIR / "initial_manifest.csv"
FRONTAL_FILE = LABEL_DIR / "frontal_final.csv"
LATERAL_FILE = LABEL_DIR / "lateral_final.csv"

ISSUES_FILE = MANIFEST_DIR / "view_label_issues.csv"
CONTACT_SHEET = OUTPUT_DIR / "ambiguous_view_review.png"

# Contact-sheet layout settings.
COLUMNS = 3
CELL_WIDTH = 390
CELL_HEIGHT = 345


# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

def load_manifest():
    """Load the complete image-report manifest."""

    with MANIFEST_FILE.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def load_view_ids(file_path):
    """
    Load official NLM image-view identifiers.

    NLM format:
        1_1_IM-0001-4001

    Local image format:
        CXR1_1_IM-0001-4001

    Normalize identifiers by adding 'CXR'.
    """

    image_ids = set()

    with file_path.open(
        "r", encoding="utf-8-sig"
    ) as file:

        for line in file:
            image_id = line.strip().strip('"')

            if not image_id:
                continue

            # Remove a possible image extension.
            if image_id.lower().endswith(".png"):
                image_id = image_id[:-4]

            # Match the naming convention of local PNG files.
            if not image_id.upper().startswith("CXR"):
                image_id = f"CXR{image_id}"

            image_ids.add(image_id)

    return image_ids


# ---------------------------------------------------------
# 3. IDENTIFY AMBIGUOUS IMAGE LABELS
# ---------------------------------------------------------

def get_view_status(image_id, frontal_ids, lateral_ids):
    """Determine an image's official view-label status."""

    is_frontal = image_id in frontal_ids
    is_lateral = image_id in lateral_ids

    if is_frontal and is_lateral:
        return "CONFLICT"

    if is_frontal:
        return "FRONTAL"

    if is_lateral:
        return "LATERAL"

    return "UNMATCHED"


def identify_issues(manifest, frontal_ids, lateral_ids):
    """Find conflicting and unmatched image labels."""

    issues = []
    study_images = defaultdict(list)

    for record in manifest:

        image_id = record["image_id"]
        study_id = record["study_id"]

        # Group images by study for contextual inspection.
        study_images[study_id].append(record)

        status = get_view_status(
            image_id, frontal_ids, lateral_ids
        )

        # Only conflicting and unmatched cases need review.
        if status in ("CONFLICT", "UNMATCHED"):

            issues.append({
                "study_id": study_id,
                "image_id": image_id,
                "image_path": record["image_path"],
                "issue": status,
                "manual_view": "",
                "review_notes": "",
            })

    return issues, study_images


# ---------------------------------------------------------
# 4. EXPORT REVIEW RECORDS
# ---------------------------------------------------------

def save_issues(issues):
    """Export ambiguous image IDs for manual review."""

    with ISSUES_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        columns = [
            "study_id",
            "image_id",
            "image_path",
            "issue",
            "manual_view",
            "review_notes",
        ]

        writer = csv.DictWriter(
            file, fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(issues)


# ---------------------------------------------------------
# 5. GENERATE IMAGE CONTACT SHEET
# ---------------------------------------------------------

def create_contact_sheet(
    issues, study_images, frontal_ids, lateral_ids
):
    """
    Display ambiguous images and their study companions.

    Images needing review are outlined in red.
    Other images are included to provide context.
    """

    affected_studies = {
        issue["study_id"] for issue in issues
    }

    # Collect all images from the affected studies.
    records = []

    for study_id in sorted(affected_studies):
        records.extend(
            sorted(
                study_images[study_id],
                key=lambda record: record["image_id"]
            )
        )

    if not records:
        print("No images require manual review.")
        return

    # Calculate the number of contact-sheet rows.
    rows = (len(records) + COLUMNS - 1) // COLUMNS

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(records):

        image_id = record["image_id"]
        study_id = record["study_id"]

        status = get_view_status(
            image_id, frontal_ids, lateral_ids
        )

        column = index % COLUMNS
        row = index // COLUMNS

        x = column * CELL_WIDTH
        y = row * CELL_HEIGHT

        # Highlight ambiguous images with a red border.
        needs_review = status in ("CONFLICT", "UNMATCHED")

        border_color = "red" if needs_review else "gray"

        draw.rectangle(
            [
                (x + 2, y + 2),
                (x + CELL_WIDTH - 3, y + CELL_HEIGHT - 3),
            ],
            outline=border_color,
            width=4 if needs_review else 1,
        )

        image_path = PROJECT_ROOT / record["image_path"]

        try:
            # Resize only for display, preserving aspect ratio.
            with Image.open(image_path) as source:
                image = ImageOps.contain(
                    source.convert("RGB"),
                    (350, 255),
                )

            # Center the X-ray within its grid cell.
            image_x = x + (CELL_WIDTH - image.width) // 2
            image_y = y + 8

            sheet.paste(image, (image_x, image_y))

        except (OSError, ValueError) as error:
            print(f"Cannot display {image_id}: {error}")

        # Add identifiers and official label status.
        draw.text(
            (x + 12, y + 270),
            f"Study: {study_id}",
            fill="black",
        )

        draw.text(
            (x + 12, y + 290),
            image_id,
            fill="black",
        )

        draw.text(
            (x + 12, y + 312),
            f"View: {status}",
            fill="red" if needs_review else "black",
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save without altering the original PNG files.
    sheet.save(CONTACT_SHEET)

    print(f"\nContact sheet saved: {CONTACT_SHEET}")
    print(f"Images displayed: {len(records)}")


# ---------------------------------------------------------
# 6. MAIN EXECUTION
# ---------------------------------------------------------

def main():
    """Run the complete ambiguous-view investigation."""

    print("Starting ambiguous view-label investigation...")

    manifest = load_manifest()

    frontal_ids = load_view_ids(FRONTAL_FILE)
    lateral_ids = load_view_ids(LATERAL_FILE)

    issues, study_images = identify_issues(
        manifest, frontal_ids, lateral_ids
    )

    # Count the types of ambiguous image labels.
    conflicts = [
        item for item in issues
        if item["issue"] == "CONFLICT"
    ]

    unmatched = [
        item for item in issues
        if item["issue"] == "UNMATCHED"
    ]

    affected_studies = {
        item["study_id"] for item in issues
    }

    print("\nAMBIGUOUS VIEW-LABEL SUMMARY")
    print("-" * 45)

    print(f"Conflicting images: {len(conflicts)}")
    print(f"Unmatched images: {len(unmatched)}")
    print(f"Affected studies: {len(affected_studies)}")

    print("\nImages requiring investigation:")

    for item in issues:
        print(
            f"  {item['image_id']} "
            f"| {item['study_id']} "
            f"| {item['issue']}"
        )

    # Export the review list.
    save_issues(issues)

    # Generate visual comparison for affected studies.
    create_contact_sheet(
        issues, study_images, frontal_ids, lateral_ids
    )

    print(f"\nReview CSV saved: {ISSUES_FILE}")
    print("\nInvestigation completed.")


if __name__ == "__main__":
    main()