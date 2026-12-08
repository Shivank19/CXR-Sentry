"""
File: 6.inspect_view_metadata.py

Purpose:
    Investigate available chest X-ray view metadata.

    Analyze image captions, image counts per study,
    and image dimensions before developing a
    frontal-image selection strategy.

Inputs:
    data/manifests/initial_manifest.csv
    data/manifests/image_audit.csv

Output:
    Console summary of view-related metadata.

Important:
    Captions may describe an entire examination.
    They must not automatically be treated as
    image-specific frontal/lateral labels.

    This script does not modify dataset files.
"""

from pathlib import Path
from collections import Counter, defaultdict
import csv
import re


# Resolve project paths independently of the CMD directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

MANIFEST_FILE = MANIFEST_DIR / "initial_manifest.csv"
IMAGE_AUDIT_FILE = MANIFEST_DIR / "image_audit.csv"


def load_csv(file_path):
    """Load CSV records as dictionaries."""

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    with file_path.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def categorize_caption(caption):
    """
    Identify view terms appearing in an image caption.

    Note:
        This categorizes caption text only.
        It does not establish the view of an individual PNG.
    """

    text = (caption or "").upper()

    # Detect common frontal-view terminology.
    frontal_pattern = (
        r"\b(PA|AP|FRONTAL|"
        r"POSTEROANTERIOR|ANTEROPOSTERIOR)\b"
    )

    # Detect common lateral-view terminology.
    lateral_pattern = r"\b(LAT|LATERAL)\b"

    has_frontal = bool(
        re.search(frontal_pattern, text)
    )

    has_lateral = bool(
        re.search(lateral_pattern, text)
    )

    if has_frontal and has_lateral:
        return "Both frontal and lateral mentioned"

    if has_frontal:
        return "Frontal mentioned only"

    if has_lateral:
        return "Lateral mentioned only"

    return "No explicit view terminology"


def inspect_caption_metadata(manifest):
    """Summarize view terminology across image captions."""

    caption_categories = Counter()
    category_examples = defaultdict(list)

    for record in manifest:

        caption = record["caption"]
        category = categorize_caption(caption)

        caption_categories[category] += 1

        # Store a few examples for manual examination.
        if len(category_examples[category]) < 3:
            category_examples[category].append(
                (record["image_id"], caption[:110])
            )

    print("\n1. IMAGE CAPTION ANALYSIS")
    print("-" * 55)

    for category, count in sorted(
        caption_categories.items()
    ):
        print(f"\n{category}: {count}")

        for image_id, caption in category_examples[category]:
            print(f"  {image_id}: {caption}")


def inspect_study_structure(manifest):
    """Examine the number of images and captions per study."""

    study_images = defaultdict(list)
    study_captions = defaultdict(set)

    for record in manifest:

        study_id = record["study_id"]

        study_images[study_id].append(
            record["image_id"]
        )

        # Normalize whitespace for caption comparisons.
        normalized_caption = " ".join(
            record["caption"].lower().split()
        )

        study_captions[study_id].add(
            normalized_caption
        )

    # Count how many studies contain 1, 2, 3, etc. images.
    image_count_distribution = Counter(
        len(images)
        for images in study_images.values()
    )

    # Find studies where different images have
    # different XML captions.
    differing_caption_studies = [
        study_id
        for study_id, captions in study_captions.items()
        if len(captions) > 1
    ]

    print("\n2. STUDY STRUCTURE")
    print("-" * 55)

    print(f"Unique studies: {len(study_images)}")

    print("\nImages per study:")

    for count, num_studies in sorted(
        image_count_distribution.items()
    ):
        print(f"  {count} images: {num_studies} studies")

    print(
        "\nStudies with different image captions:",
        len(differing_caption_studies)
    )

    print(
        "Example study IDs:",
        differing_caption_studies[:10]
    )


def inspect_image_dimensions(image_audit):
    """Summarize image dimensions and pixel formats."""

    dimensions = Counter()
    modes = Counter()

    for record in image_audit:

        # Only inspect successfully decoded images.
        if record["status"] != "valid":
            continue

        width = record["width"]
        height = record["height"]

        dimensions[(width, height)] += 1
        modes[record["mode"]] += 1

    print("\n3. IMAGE DIMENSION ANALYSIS")
    print("-" * 55)

    print(f"Unique dimensions: {len(dimensions)}")

    print("\nTen most common dimensions:")

    for dimension, count in dimensions.most_common(10):
        print(f"  {dimension[0]} x {dimension[1]}: {count}")

    print("\nImage pixel modes:")

    for mode, count in modes.most_common():
        print(f"  {mode}: {count}")


def main():
    """Run the complete view metadata investigation."""

    print("Starting frontal-view metadata investigation...")

    manifest = load_csv(MANIFEST_FILE)
    image_audit = load_csv(IMAGE_AUDIT_FILE)

    print(f"Manifest image records: {len(manifest)}")
    print(f"Image audit records: {len(image_audit)}")

    # Perform independent metadata checks.
    inspect_caption_metadata(manifest)
    inspect_study_structure(manifest)
    inspect_image_dimensions(image_audit)

    print("\nView metadata investigation completed.")


if __name__ == "__main__":
    main()