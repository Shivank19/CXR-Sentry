"""
File: 9.resolve_view_labels.py

Purpose:
    Combine official NLM view labels with documented
    manual decisions for the eight ambiguous images.

Inputs:
    data/manifests/initial_manifest.csv
    data/manifests/nlm_view_labels/frontal_final.csv
    data/manifests/nlm_view_labels/lateral_final.csv

Output:
    data/manifests/resolved_image_views.csv

Important:
    - Original images and label files are not modified.
    - Questionable-quality images are held for review.
    - All decisions retain their source and explanation.
"""

from pathlib import Path
from collections import Counter
import csv


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = ROOT / "data" / "manifests"
LABEL_DIR = MANIFEST_DIR / "nlm_view_labels"

INPUT_FILE = MANIFEST_DIR / "initial_manifest.csv"
OUTPUT_FILE = MANIFEST_DIR / "resolved_image_views.csv"

FRONTAL_FILE = LABEL_DIR / "frontal_final.csv"
LATERAL_FILE = LABEL_DIR / "lateral_final.csv"


# --------------------------------------------------
# 2. DOCUMENTED MANUAL DECISIONS
# --------------------------------------------------

# These decisions are based on the contact sheet.
# The four visually unusable images are excluded
# provisionally from frontal-image selection.
#
# CXR3154 requires original-resolution quality review.

MANUAL_DECISIONS = {
    "CXR2084_IM-0715-1001-0002": (
        "UNKNOWN", "EXCLUDE",
        "Nearly blank image in contact sheet"
    ),
    "CXR2084_IM-0715-2001-0001": (
        "UNKNOWN", "EXCLUDE",
        "Nearly blank image in contact sheet"
    ),
    "CXR246_IM-0992-1003002": (
        "LATERAL", "ACCEPT",
        "Lateral projection on visual inspection"
    ),
    "CXR2560_IM-1064-4001": (
        "UNKNOWN", "EXCLUDE",
        "Severely washed-out image"
    ),
    "CXR3154_IM-1486-4004": (
        "FRONTAL", "ACCEPT",
        "Frontal projection confirmed on full-resolution visual review; "
        "image is readable and retained despite extensive opacity"
    ),
    "CXR3809_IM-1919-1003002": (
        "UNKNOWN", "EXCLUDE",
        "Severe image artifacts"
    ),
    "CXR788_IM-2328-1001": (
        "FRONTAL", "ACCEPT",
        "Frontal projection on visual inspection"
    ),
    "CXR800_IM-2334-4004-0002": (
        "FRONTAL", "ACCEPT",
        "Frontal projection on visual inspection"
    ),
}


# --------------------------------------------------
# 3. LOAD INPUT DATA
# --------------------------------------------------

def load_manifest():
    """Read all image-report relationships."""

    with INPUT_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def load_official_labels(file_path):
    """Normalize official NLM IDs to local image IDs."""

    image_ids = set()

    with file_path.open(
        "r", encoding="utf-8-sig"
    ) as file:

        for line in file:
            image_id = line.strip().strip('"')

            if not image_id:
                continue

            # Normalize the official identifier.
            if image_id.lower().endswith(".png"):
                image_id = image_id[:-4]

            if not image_id.upper().startswith("CXR"):
                image_id = "CXR" + image_id

            image_ids.add(image_id)

    return image_ids


# --------------------------------------------------
# 4. RESOLVE VIEW CLASSIFICATION
# --------------------------------------------------

def resolve_view(image_id, frontal_ids, lateral_ids):
    """Resolve an image's view and selection status."""

    in_frontal = image_id in frontal_ids
    in_lateral = image_id in lateral_ids

    # Record the original official label status.
    if in_frontal and in_lateral:
        original_status = "CONFLICT"
    elif in_frontal:
        original_status = "FRONTAL"
    elif in_lateral:
        original_status = "LATERAL"
    else:
        original_status = "UNMATCHED"

    # Resolve ambiguous cases using documented decisions.
    if original_status in ("CONFLICT", "UNMATCHED"):

        if image_id not in MANUAL_DECISIONS:
            raise ValueError(
                f"Unresolved ambiguous image: {image_id}"
            )

        view, quality, notes = MANUAL_DECISIONS[image_id]
        source = "MANUAL_CONTACT_SHEET_REVIEW"

    else:
        # Retain unambiguous official NLM labels.
        view = original_status
        quality = "NOT_VISUALLY_AUDITED"
        notes = "Official NLM label"
        source = "NLM"

    # Determine eligibility for later frontal selection.
    # CANDIDATE does not guarantee clinical image quality.
    if quality == "EXCLUDE":
        selection_status = "EXCLUDE"

    elif quality == "REVIEW":
        selection_status = "HOLD_FOR_REVIEW"

    elif view == "FRONTAL":
        selection_status = "CANDIDATE"

    else:
        selection_status = "NOT_FRONTAL"

    return {
        "nlm_status": original_status,
        "view_label": view,
        "label_source": source,
        "quality_status": quality,
        "selection_status": selection_status,
        "review_notes": notes,
    }


# --------------------------------------------------
# 5. EXPORT AND VALIDATE
# --------------------------------------------------

def main():
    """Resolve all images and export an auditable CSV."""

    print("Resolving chest X-ray view labels...")

    manifest = load_manifest()

    frontal_ids = load_official_labels(FRONTAL_FILE)
    lateral_ids = load_official_labels(LATERAL_FILE)

    results = []
    image_ids = set()

    for record in manifest:

        image_id = record["image_id"]

        # Ensure each image appears only once.
        if image_id in image_ids:
            raise ValueError(
                f"Duplicate image ID in manifest: {image_id}"
            )

        image_ids.add(image_id)

        resolution = resolve_view(
            image_id, frontal_ids, lateral_ids
        )

        # Preserve all original manifest columns.
        results.append({
            **record,
            **resolution,
        })

    # Verify that all documented manual decisions
    # correspond to actual dataset images.
    missing_overrides = (
        set(MANUAL_DECISIONS) - image_ids
    )

    if missing_overrides:
        raise ValueError(
            f"Manual IDs absent from manifest: {missing_overrides}"
        )

    # Write resolved image-view records.
    columns = list(results[0].keys())

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(results)

    # Summarize final view and selection distributions.
    views = Counter(
        row["view_label"] for row in results
    )

    selections = Counter(
        row["selection_status"] for row in results
    )

    print("\nRESOLVED VIEW SUMMARY")
    print("-" * 45)

    print(f"Total images: {len(results)}")

    for view, count in sorted(views.items()):
        print(f"{view}: {count}")

    print("\nSelection statuses:")

    for status, count in sorted(selections.items()):
        print(f"{status}: {count}")

    print(f"\nOutput saved: {OUTPUT_FILE}")
    print("View-label resolution completed.")


if __name__ == "__main__":
    main()