"""
File: 10.build_clean_studies.py

Purpose:
    Generate one image-report pair per eligible study.

Inputs:
    data/manifests/resolved_image_views.csv
    data/manifests/image_audit.csv

Outputs:
    data/manifests/clean_studies.csv
    data/manifests/study_selection_audit.csv

Selection rules:
    - Require nonempty report target text.
    - Require a valid, existing frontal PNG.
    - Exclude images marked EXCLUDE or HOLD_FOR_REVIEW.
    - Select the alphabetically first eligible image ID
      when multiple frontal candidates exist.
    - Preserve excluded studies in the audit.

Note:
    This is metadata-based eligibility, not a guarantee
    of clinical image quality.
"""

from pathlib import Path
from collections import defaultdict, Counter
import csv


# ---------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = ROOT / "data" / "manifests"

VIEW_FILE = MANIFEST_DIR / "resolved_image_views.csv"
IMAGE_AUDIT_FILE = MANIFEST_DIR / "image_audit.csv"

CLEAN_FILE = MANIFEST_DIR / "clean_studies.csv"
SELECTION_AUDIT_FILE = (
    MANIFEST_DIR / "study_selection_audit.csv"
)


# ---------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------

def read_csv(path):
    """Load a CSV file as a list of dictionaries."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    with path.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path, records, fieldnames):
    """Save records using a consistent column order."""

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


def group_by_study(records):
    """Group image records by their study identifiers."""

    grouped = defaultdict(list)

    for record in records:
        grouped[record["study_id"]].append(record)

    return grouped


def is_eligible_image(record, image_audit):
    """
    Check whether an image is eligible for selection.

    Both official/manual view status and image integrity
    must pass.
    """

    image_id = record["image_id"]

    # Only confirmed frontal candidates can be selected.
    if record["view_label"] != "FRONTAL":
        return False

    if record["selection_status"] != "CANDIDATE":
        return False

    # Check image integrity from our previous audit.
    audit_record = image_audit.get(image_id)

    if audit_record is None:
        return False

    if audit_record["status"] != "valid":
        return False

    # Confirm the original PNG is still available.
    image_path = ROOT / record["image_path"]

    return image_path.is_file()


# ---------------------------------------------------
# 3. SELECT ONE IMAGE PER STUDY
# ---------------------------------------------------

def build_clean_dataset(view_records, image_audit):
    """Select eligible frontal image-report pairs."""

    grouped = group_by_study(view_records)

    clean_records = []
    audit_records = []

    for study_id, records in sorted(grouped.items()):

        # A study should have a consistent target report
        # across all its image records.
        target_texts = {
            record["target_text"].strip()
            for record in records
        }

        if len(target_texts) != 1:
            raise ValueError(
                f"Inconsistent target text for {study_id}"
            )

        target_text = next(iter(target_texts))

        # Identify valid frontal candidates.
        candidates = [
            record
            for record in records
            if is_eligible_image(record, image_audit)
        ]

        # Track candidates separately from images on hold.
        held_images = [
            record for record in records
            if record["selection_status"]
            == "HOLD_FOR_REVIEW"
        ]

        selected = None

        if not target_text:
            status = "EXCLUDE_EMPTY_REPORT"

        elif candidates:

            # Use a documented deterministic selection rule.
            # We do not infer view from filename suffixes.
            selected = sorted(
                candidates,
                key=lambda row: row["image_id"]
            )[0]

            status = "SELECTED"

        elif held_images:
            status = "HOLD_FOR_VIEW_REVIEW"

        else:
            status = "EXCLUDE_NO_VALID_FRONTAL"

        # Record a complete per-study selection audit.
        audit_records.append({
            "study_id": study_id,
            "status": status,
            "total_images": len(records),
            "frontal_candidates": len(candidates),
            "held_images": len(held_images),
            "selected_image_id": (
                selected["image_id"]
                if selected else ""
            ),
        })

        if selected is None:
            continue

        # Export only the columns needed for downstream work.
        clean_records.append({
            "study_id": study_id,
            "image_id": selected["image_id"],
            "image_path": selected["image_path"],
            "report_file": selected["report_file"],
            "findings": selected["findings"],
            "impression": selected["impression"],
            "target_text": selected["target_text"],
            "view_label": selected["view_label"],
            "label_source": selected["label_source"],
        })

    return clean_records, audit_records


# ---------------------------------------------------
# 4. VALIDATE OUTPUT
# ---------------------------------------------------

def validate_clean_dataset(clean_records):
    """Check basic integrity of the cleaned dataset."""

    study_ids = [
        row["study_id"] for row in clean_records
    ]

    image_ids = [
        row["image_id"] for row in clean_records
    ]

    # Every study must appear exactly once.
    assert len(study_ids) == len(set(study_ids)), (
        "Duplicate study IDs found"
    )

    # Every selected image must be unique.
    assert len(image_ids) == len(set(image_ids)), (
        "Duplicate selected image IDs found"
    )

    for record in clean_records:

        assert record["target_text"].strip(), (
            "Empty target text detected"
        )

        assert record["view_label"] == "FRONTAL", (
            "Non-frontal image detected"
        )

        assert (ROOT / record["image_path"]).is_file(), (
            "Missing selected image"
        )


# ---------------------------------------------------
# 5. MAIN WORKFLOW
# ---------------------------------------------------

def main():
    """Generate and validate the clean study manifest."""

    print("Starting clean study selection...")

    view_records = read_csv(VIEW_FILE)
    image_records = read_csv(IMAGE_AUDIT_FILE)

    # Build a lookup for image-integrity results.
    image_audit = {
        row["image_id"]: row
        for row in image_records
    }

    if len(image_audit) != len(image_records):
        raise ValueError(
            "Repeated image IDs in image audit"
        )

    if len(view_records) != len(image_records):
        raise ValueError(
            "Image audit and view manifest counts differ"
        )

    clean_records, audit_records = build_clean_dataset(
        view_records, image_audit
    )

    # Validate before writing final outputs.
    validate_clean_dataset(clean_records)

    # Save selected image-report pairs.
    clean_columns = [
        "study_id",
        "image_id",
        "image_path",
        "report_file",
        "findings",
        "impression",
        "target_text",
        "view_label",
        "label_source",
    ]

    write_csv(
        CLEAN_FILE,
        clean_records,
        clean_columns
    )

    # Preserve eligibility and exclusion decisions.
    audit_columns = [
        "study_id",
        "status",
        "total_images",
        "frontal_candidates",
        "held_images",
        "selected_image_id",
    ]

    write_csv(
        SELECTION_AUDIT_FILE,
        audit_records,
        audit_columns
    )

    # Summarize study-level selection outcomes.
    statuses = Counter(
        row["status"] for row in audit_records
    )

    multiple_frontal = sum(
        int(row["frontal_candidates"]) > 1
        for row in audit_records
    )

    print("\nCLEAN STUDY SELECTION SUMMARY")
    print("-" * 45)

    print(f"Studies evaluated: {len(audit_records)}")
    print(f"Selected studies: {len(clean_records)}")

    for status, count in sorted(statuses.items()):
        print(f"{status}: {count}")

    print(
        "Studies with multiple frontal candidates:",
        multiple_frontal
    )

    print(f"\nClean manifest: {CLEAN_FILE}")
    print(f"Selection audit: {SELECTION_AUDIT_FILE}")

    print("\nValidation passed.")
    print("Clean study selection completed.")


if __name__ == "__main__":
    main()