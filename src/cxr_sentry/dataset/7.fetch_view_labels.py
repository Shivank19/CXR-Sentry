"""
File: 7.fetch_view_labels.py

Purpose:
    Download official NLM frontal/lateral image-view labels.

    Compare the downloaded labels against the image IDs
    in our IU Chest X-Ray dataset.

Input:
    data/manifests/initial_manifest.csv

Outputs:
    data/manifests/nlm_view_labels/frontal_final.csv
    data/manifests/nlm_view_labels/lateral_final.csv

Note:
    This script does not change or delete source images.
    Unmatched images will remain unclassified.
"""

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import csv
import re
import shutil


# Define paths relative to the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_FILE = (
    PROJECT_ROOT / "data" / "manifests" / "initial_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "manifests" / "nlm_view_labels"
)

# Official National Library of Medicine label files.
VIEW_URLS = {
    "frontal": (
        "https://data.lhncbc.nlm.nih.gov/public/"
        "chest-xray/frontal_final.csv"
    ),
    "lateral": (
        "https://data.lhncbc.nlm.nih.gov/public/"
        "chest-xray/lateral_final.csv"
    ),
}


def download_label_file(view_name, url):
    """Download one official view-label CSV file."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{view_name}_final.csv"

    # Reuse an existing nonempty download.
    if output_path.is_file() and output_path.stat().st_size > 0:
        print(f"Using existing file: {output_path.name}")
        return output_path

    print(f"Downloading {view_name} labels...")

    # Write to a temporary file so a failed download
    # cannot be mistaken for a complete label file.
    temporary_path = output_path.with_suffix(".tmp")

    try:
        request = Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
        )

        with urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as destination:
                shutil.copyfileobj(response, destination)

        if temporary_path.stat().st_size == 0:
            raise ValueError("Downloaded file is empty.")

        temporary_path.replace(output_path)

    except (HTTPError, URLError, OSError, ValueError):
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"Saved: {output_path}")

    return output_path


def load_manifest_image_ids():
    """Collect all local image IDs from our initial manifest."""

    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(MANIFEST_FILE)

    with MANIFEST_FILE.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        reader = csv.DictReader(file)

        return {
            row["image_id"].strip()
            for row in reader
            if row.get("image_id")
        }

def inspect_label_file(file_path):
    """
    Inspect the CSV and extract image identifiers.

    The regular expression supports identifiers such as
    CXR1_1_IM-0001-3001 and CXR100_IM-0002-1001.

    Display sample lines so we can confirm the
    official CSV format before finalizing our parser.
    """

    # Read the official label file.
    text = file_path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    # Remove empty lines and surrounding whitespace.
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    print(f"\nFile: {file_path.name}")
    print(f"Nonempty lines: {len(lines)}")

    print("First five lines:")
    for line in lines[:5]:
        print(f"  {line}")

    image_ids = set()
    invalid_entries = []

    # Validate the expected image identifier format.
    pattern = re.compile(
        r"^CXR[0-9_]+_IM-[A-Za-z0-9-]+$",
        flags=re.IGNORECASE
    )

    for line in lines:

        # Each official CSV line contains one image ID.
        image_id = line.strip().strip('"')

        # Remove a PNG extension if one is present.
        if image_id.lower().endswith(".png"):
            image_id = image_id[:-4]

        # Add the prefix used by our local image files.
        if not image_id.upper().startswith("CXR"):
            image_id = f"CXR{image_id}"

        # Accept only valid image identifiers.
        if pattern.fullmatch(image_id):
            image_ids.add(image_id)
        else:
            invalid_entries.append(line)

    print(f"Normalized unique image IDs: {len(image_ids)}")
    print(f"Invalid entries: {len(invalid_entries)}")

    # Display examples of unexpected entries for auditing.
    if invalid_entries:
        print("Example invalid entries:")
        for entry in invalid_entries[:5]:
            print(f"  {entry}")

    return image_ids


def main():
    """Download and inspect official view-label coverage."""

    print("Starting official NLM view-label investigation...")

    # Load image identifiers from our dataset.
    local_image_ids = load_manifest_image_ids()

    print(f"Local image IDs: {len(local_image_ids)}")

    label_sets = {}

    for view_name, url in VIEW_URLS.items():

        # Download the official CSV file.
        label_path = download_label_file(view_name, url)

        # Inspect its format and extract identifiers.
        label_sets[view_name] = inspect_label_file(label_path)

    frontal_ids = label_sets["frontal"]
    lateral_ids = label_sets["lateral"]

    # Match official identifiers against our local images.
    matched_frontal = local_image_ids & frontal_ids
    matched_lateral = local_image_ids & lateral_ids

    # Images found in both lists need investigation.
    conflicts = matched_frontal & matched_lateral

    # Images without either official label remain unresolved.
    classified_ids = matched_frontal | matched_lateral
    unmatched_ids = local_image_ids - classified_ids

    print("\nOFFICIAL VIEW-LABEL COVERAGE")
    print("-" * 45)

    print(f"Local images: {len(local_image_ids)}")
    print(f"Matched frontal: {len(matched_frontal)}")
    print(f"Matched lateral: {len(matched_lateral)}")
    print(f"Conflicting labels: {len(conflicts)}")
    print(f"Unmatched images: {len(unmatched_ids)}")

    print("\nExample unmatched IDs:")
    for image_id in sorted(unmatched_ids)[:10]:
        print(f"  {image_id}")

    print("\nInvestigation complete.")


if __name__ == "__main__":
    main()