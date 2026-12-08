"""
File: inspect_views.py

Purpose:
    Create a contact sheet of chest X-ray images referenced
    by five sample XML reports.

Input:
    data/raw/images/
    data/raw/reports/

Output:
    outputs/view_inspection_sample.jpg
"""

from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageOps


# Define project paths relative to this script.
# This allows execution from Visual Studio or CMD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"
REPORT_DIR = PROJECT_ROOT / "data" / "raw" / "reports"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Configuration for the contact sheet.
NUM_REPORTS = 5
NUM_COLUMNS = 3
CELL_WIDTH = 340
CELL_HEIGHT = 350


def collect_image_records():
    """Collect image IDs and paths from sample XML reports."""

    records = []

    # Find XML reports, including those in nested folders.
    report_files = sorted(REPORT_DIR.rglob("*.xml"))[:NUM_REPORTS]

    if not report_files:
        raise FileNotFoundError("No XML reports were found.")

    for report_path in report_files:

        # Parse each XML document.
        root = ET.parse(report_path).getroot()

        # Each parentImage element references a radiology image.
        for image_node in root.findall("parentImage"):

            image_id = image_node.get("id")

            if not image_id:
                continue

            image_path = IMAGE_DIR / f"{image_id}.png"

            # Skip missing images while reporting the problem.
            if not image_path.is_file():
                print(f"Missing image: {image_path}")
                continue

            records.append(
                {
                    "study_id": report_path.stem,
                    "image_id": image_id,
                    "image_path": image_path,
                }
            )

    return records


def create_contact_sheet(records):
    """Combine sample X-rays into one labeled image."""

    if not records:
        raise ValueError("No valid image records were collected.")

    # Calculate how many rows are needed.
    num_rows = (
        len(records) + NUM_COLUMNS - 1
    ) // NUM_COLUMNS

    sheet_width = NUM_COLUMNS * CELL_WIDTH
    sheet_height = num_rows * CELL_HEIGHT

    # Initialize a white contact sheet.
    contact_sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        color="white",
    )

    draw = ImageDraw.Draw(contact_sheet)

    for index, record in enumerate(records):

        # Identify the image's position on the grid.
        column = index % NUM_COLUMNS
        row = index // NUM_COLUMNS

        x = column * CELL_WIDTH
        y = row * CELL_HEIGHT

        try:
            # Open and convert the X-ray to RGB for visualization.
            with Image.open(record["image_path"]) as source:
                image = ImageOps.contain(
                    source.convert("RGB"),
                    (310, 290),
                )

        except (OSError, ValueError) as exc:
            print(f"Unable to open {record['image_id']}: {exc}")
            continue

        # Center the image inside its contact-sheet cell.
        image_x = x + (CELL_WIDTH - image.width) // 2
        image_y = y + 5

        contact_sheet.paste(image, (image_x, image_y))

        # Label images to support frontal/lateral inspection.
        draw.text(
            (x + 10, y + 300),
            f"Study: {record['study_id']}",
            fill="black",
        )

        draw.text(
            (x + 10, y + 320),
            record["image_id"],
            fill="black",
        )

    # Create the output directory if necessary.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "view_inspection_sample.jpg"

    # Save the contact sheet without modifying source images.
    contact_sheet.save(output_path, quality=95)

    return output_path


def main():
    """Run the sample image inspection workflow."""

    print("Starting chest X-ray view inspection...")

    records = collect_image_records()

    print(f"Matched sample images: {len(records)}")

    output_path = create_contact_sheet(records)

    print(f"Contact sheet saved to: {output_path}")
    print("Inspection complete.")


if __name__ == "__main__":
    main()