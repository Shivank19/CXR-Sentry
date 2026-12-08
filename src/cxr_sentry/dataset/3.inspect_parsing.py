"""
File: 3.inspect_parsing.py

Purpose:
    Investigate issues identified during XML parsing.

Inputs:
    data/manifests/initial_manifest.csv
    data/manifests/parsing_issues.csv

Output:
    Console summary of issue categories, missing
    report records, duplicate study IDs, and
    empty training targets.

Note:
    This script only inspects data.
    It does not modify or delete any files.
"""

from pathlib import Path
from collections import Counter, defaultdict
import csv


# Define paths relative to the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
REPORT_DIR = PROJECT_ROOT / "data" / "raw" / "reports"

MANIFEST_FILE = MANIFEST_DIR / "initial_manifest.csv"
ISSUES_FILE = MANIFEST_DIR / "parsing_issues.csv"


def load_csv(file_path):
    """Read CSV records as dictionaries."""

    if not file_path.is_file():
        raise FileNotFoundError(f"Missing file: {file_path}")

    with file_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def categorize_issue(issue):
    """Group individual issues into meaningful categories."""

    if issue.startswith("XML parsing failed"):
        return "XML parsing failure"

    if issue.startswith("Missing PNG"):
        return "Missing PNG image"

    # Other issue messages are already category names.
    return issue


def inspect_issues(issues):
    """Count issues and display representative examples."""

    grouped = defaultdict(list)

    for record in issues:
        category = categorize_issue(record["issue"])
        grouped[category].append(record["report_file"])

    print("\n1. PARSING ISSUE BREAKDOWN")
    print("-" * 45)

    for category, report_files in sorted(grouped.items()):
        print(f"{category}: {len(report_files)}")
        print(f"  Examples: {report_files[:5]}")


def inspect_report_coverage(manifest):
    """Find XML reports absent from the exported manifest."""

    # Get all XML report filenames from the original dataset.
    original_reports = {
        path.name for path in REPORT_DIR.rglob("*.xml")
    }

    # Get report filenames represented in the manifest.
    exported_reports = {
        row["report_file"] for row in manifest
    }

    missing_reports = original_reports - exported_reports

    print("\n2. REPORT COVERAGE")
    print("-" * 45)

    print(f"Original XML reports: {len(original_reports)}")
    print(f"Reports in manifest: {len(exported_reports)}")
    print(f"Reports without manifest rows: {len(missing_reports)}")

    print("Examples:", sorted(missing_reports)[:10])


def inspect_study_ids(manifest):
    """Identify study IDs associated with multiple XML files."""

    study_to_reports = defaultdict(set)

    for row in manifest:
        study_to_reports[row["study_id"]].add(
            row["report_file"]
        )

    # A study having several images is normal.
    # We flag only IDs linked to multiple distinct XML files.
    repeated_studies = {
        study_id: files
        for study_id, files in study_to_reports.items()
        if len(files) > 1
    }

    print("\n3. STUDY IDENTIFIER CHECK")
    print("-" * 45)

    print(f"Unique study IDs: {len(study_to_reports)}")
    print(
        "Study IDs linked to multiple XML files:",
        len(repeated_studies)
    )

    for study_id, files in list(
        sorted(repeated_studies.items())
    )[:5]:
        print(f"  {study_id}: {sorted(files)}")


def inspect_training_targets(manifest):
    """Check how many records lack usable report text."""

    empty_rows = [
        row for row in manifest
        if not row["target_text"].strip()
    ]

    # Count studies, not just image rows, because one
    # radiology report may be linked to multiple images.
    empty_studies = {
        row["study_id"] for row in empty_rows
    }

    image_counts = Counter(
        row["image_id"] for row in manifest
    )

    repeated_image_ids = {
        image_id: count
        for image_id, count in image_counts.items()
        if count > 1
    }

    print("\n4. DATA QUALITY CHECK")
    print("-" * 45)

    print(f"Manifest image rows: {len(manifest)}")
    print(f"Rows with empty target text: {len(empty_rows)}")
    print(f"Studies with empty target text: {len(empty_studies)}")
    print(
        "Image IDs appearing multiple times:",
        len(repeated_image_ids)
    )


def main():
    """Run all initial dataset quality checks."""

    print("Starting parsing audit...")

    manifest = load_csv(MANIFEST_FILE)
    issues = load_csv(ISSUES_FILE)

    inspect_issues(issues)
    inspect_report_coverage(manifest)
    inspect_study_ids(manifest)
    inspect_training_targets(manifest)

    print("\nParsing audit completed.")


if __name__ == "__main__":
    main()