"""
File: parse_reports.py

Purpose:
    Parse IU Chest X-Ray XML reports and create
    an initial image-report manifest.

Inputs:
    data/raw/reports/
    data/raw/images/

Outputs:
    data/manifests/initial_manifest.csv
    data/manifests/parsing_issues.csv

Note:
    Image views are not yet classified.
    Frontal image selection happens after auditing.
"""

from pathlib import Path
import csv
import xml.etree.ElementTree as ET


# Resolve paths relative to the project directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = PROJECT_ROOT / "data" / "raw" / "reports"
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"
OUTPUT_DIR = PROJECT_ROOT / "data" / "manifests"


def extract_sections(root):
    """Extract Findings and Impression from an XML report."""

    sections = {
        "FINDINGS": "",
        "IMPRESSION": "",
    }

    # Find labeled report sections within the XML.
    for element in root.iter("AbstractText"):

        label = (element.get("Label") or "").upper()

        if label in sections:
            # Normalize whitespace without changing clinical wording.
            text = " ".join("".join(element.itertext()).split())
            sections[label] = text

    return sections


def build_manifest():
    """Match XML reports to their referenced PNG images."""

    records = []
    issues = []

    report_files = sorted(REPORT_DIR.rglob("*.xml"))

    if not report_files:
        raise FileNotFoundError("No XML reports found.")

    print(f"XML reports discovered: {len(report_files)}")

    for report_path in report_files:

        try:
            # Parse the XML document.
            root = ET.parse(report_path).getroot()

        except ET.ParseError as error:
            issues.append({
                "report_file": report_path.name,
                "issue": f"XML parsing failed: {error}",
            })
            continue

        # Obtain the official study identifier.
        uid_element = root.find("uId")

        study_id = (
            uid_element.get("id")
            if uid_element is not None
            else None
        )

        if not study_id:
            issues.append({
                "report_file": report_path.name,
                "issue": "Missing study ID",
            })
            continue

        # Extract the report text.
        sections = extract_sections(root)

        findings = sections["FINDINGS"]
        impression = sections["IMPRESSION"]

        # Combine available sections as the training target.
        target_parts = []

        if findings:
            target_parts.append(f"Findings: {findings}")

        if impression:
            target_parts.append(f"Impression: {impression}")

        target_text = "\n".join(target_parts)

        if not target_text:
            issues.append({
                "report_file": report_path.name,
                "issue": "Empty Findings and Impression",
            })

        # Each parentImage element identifies an associated image.
        image_nodes = root.findall("parentImage")

        if not image_nodes:
            issues.append({
                "report_file": report_path.name,
                "issue": "No image references",
            })

        for image_node in image_nodes:

            image_id = image_node.get("id")

            if not image_id:
                issues.append({
                    "report_file": report_path.name,
                    "issue": "Missing image ID",
                })
                continue

            # Store relative paths for portability.
            image_relative_path = (
                Path("data") / "raw" / "images"
                / f"{image_id}.png"
            )

            image_path = PROJECT_ROOT / image_relative_path
            image_exists = image_path.is_file()

            if not image_exists:
                issues.append({
                    "report_file": report_path.name,
                    "issue": f"Missing PNG: {image_id}",
                })

            records.append({
                "study_id": study_id,
                "image_id": image_id,
                "image_path": image_relative_path.as_posix(),
                "report_file": report_path.name,
                "caption": image_node.findtext(
                    "caption", default=""
                ),
                "findings": findings,
                "impression": impression,
                "target_text": target_text,
                "image_exists": image_exists,
                # Do not infer frontal/lateral from filenames.
                "view_status": "unverified",
            })

    return report_files, records, issues


def save_csv(path, rows, columns):
    """Save records to CSV with consistent column ordering."""

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    """Run XML parsing and export initial manifests."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_files, records, issues = build_manifest()

    # Save all discovered image-report relationships.
    manifest_path = OUTPUT_DIR / "initial_manifest.csv"

    save_csv(
        manifest_path,
        records,
        [
            "study_id",
            "image_id",
            "image_path",
            "report_file",
            "caption",
            "findings",
            "impression",
            "target_text",
            "image_exists",
            "view_status",
        ],
    )

    # Save issues for the later cleaning and audit stage.
    issues_path = OUTPUT_DIR / "parsing_issues.csv"

    save_csv(
        issues_path,
        issues,
        ["report_file", "issue"],
    )

    # Print basic validation statistics.
    unique_studies = {r["study_id"] for r in records}
    matched_images = sum(r["image_exists"] for r in records)

    print("\nDATASET PARSING SUMMARY")
    print("------------------------------")
    print(f"XML files: {len(report_files)}")
    print(f"Unique study IDs: {len(unique_studies)}")
    print(f"Image references: {len(records)}")
    print(f"Existing image references: {matched_images}")
    print(f"Parsing/audit issues: {len(issues)}")

    print(f"\nManifest saved: {manifest_path}")
    print(f"Issues saved: {issues_path}")


if __name__ == "__main__":
    main()
