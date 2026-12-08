"""
File: 16.predict_chexpert.py

Purpose:
    Generate raw CheXpert DenseNet-121 prediction logits
    for one frozen IU Chest X-ray dataset partition.

Inputs:
    data/splits/{split_name}.csv
    data/raw/images/*.png

Output:
    outputs/verifier/raw_logits/{split_name}.csv

Each output row contains:
    - Study ID
    - Image ID
    - Dataset split
    - One raw logit per supported finding

Notes:
    - Uses Intel Arc XPU when available.
    - Images are processed with preprocessing.py.
    - No labels or reports are used for prediction.
    - No model training or calibration occurs.
"""

from pathlib import Path
import argparse
import csv
import re

import torch
import torchxrayvision as xrv

from dataset import make_dataloader


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "outputs" / "verifier" / "raw_logits"

MODEL_WEIGHTS = "densenet121-res224-chex"

VALID_SPLITS = (
    "train",
    "dev",
    "prob_cal",
    "risk_cal",
    "test",
)


# --------------------------------------------------
# 2. COMMAND-LINE ARGUMENTS
# --------------------------------------------------

def parse_arguments():
    """Read the dataset split and batch size from CMD."""

    parser = argparse.ArgumentParser(
        description="Run CheXpert DenseNet inference."
    )

    parser.add_argument(
        "--split",
        choices=VALID_SPLITS,
        required=True,
        help="Frozen dataset partition to process.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Images per inference batch (default: 4).",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    return args


# --------------------------------------------------
# 3. LOAD CLASSIFIER
# --------------------------------------------------

def load_classifier(device):
    """Load the frozen CheXpert DenseNet-121 classifier."""

    print("Loading CheXpert DenseNet-121...")

    model = xrv.models.DenseNet(
        weights=MODEL_WEIGHTS,
        apply_sigmoid=False,
    )

    # Disable operating-point transformations.
    # We want raw logits for later calibration.
    model.op_threshs = None

    model.eval()
    model.to(device)

    return model


def make_finding_columns(model):
    """
    Map supported findings to their output indices.

    The model produces 18 output positions, but
    some pathology names are empty for these weights.
    Only named outputs will be saved.
    """

    findings = []

    for index, name in enumerate(model.pathologies):

        if not name:
            continue

        # Convert names into predictable CSV columns:
        # 'Lung Opacity' -> 'logit_lung_opacity'
        safe_name = re.sub(
            r"[^a-z0-9]+",
            "_",
            name.lower(),
        ).strip("_")

        findings.append({
            "index": index,
            "name": name,
            "column": f"logit_{safe_name}",
        })

    if not findings:
        raise ValueError("No supported findings found.")

    return findings


# --------------------------------------------------
# 4. RUN BATCH INFERENCE
# --------------------------------------------------

def predict_split(split_name, batch_size):
    """Generate raw logits for every image in one split."""

    device = torch.device(
        "xpu" if torch.xpu.is_available() else "cpu"
    )

    print("Starting CheXpert batch inference...")
    print(f"Dataset split: {split_name}")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")

    # Frozen classifier: weights are not updated.
    model = load_classifier(device)

    findings = make_finding_columns(model)

    print(f"Supported findings: {len(findings)}")

    # Disable shuffling so predictions remain aligned
    # with the corresponding image identifiers.
    loader = make_dataloader(
        split_name,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Save the prediction outputs in a separate
    # directory from training and evaluation data.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / f"{split_name}.csv"

    columns = [
        "study_id",
        "image_id",
        "split",
    ] + [
        finding["column"]
        for finding in findings
    ]

    prediction_count = 0
    seen_studies = set()

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()

        # inference_mode avoids gradient tracking
        # and reduces memory usage.
        with torch.inference_mode():

            for batch_number, batch in enumerate(
                loader, start=1
            ):

                images = batch["image"].to(device)

                # Execute the classifier on Intel Arc.
                logits = model(images)

                # Copy predictions back to CPU
                # for validation and CSV serialization.
                logits = logits.detach().cpu()

                expected_shape = (
                    images.shape[0],
                    len(model.pathologies),
                )

                if tuple(logits.shape) != expected_shape:
                    raise ValueError(
                        f"Unexpected model output shape: "
                        f"{tuple(logits.shape)}"
                    )

                if not torch.isfinite(logits).all().item():
                    raise ValueError(
                        "Non-finite model logits detected."
                    )

                for index, study_id in enumerate(
                    batch["study_id"]
                ):

                    if study_id in seen_studies:
                        raise ValueError(
                            f"Duplicate study: {study_id}"
                        )

                    seen_studies.add(study_id)

                    row = {
                        "study_id": study_id,
                        "image_id": batch["image_id"][index],
                        "split": split_name,
                    }

                    # Preserve original output positions.
                    for finding in findings:

                        score = logits[
                            index,
                            finding["index"],
                        ].item()

                        row[finding["column"]] = (
                            f"{score:.8f}"
                        )

                    writer.writerow(row)
                    prediction_count += 1

                # Print occasional progress updates.
                if batch_number % 10 == 0:
                    print(
                        f"Processed {prediction_count}/"
                        f"{len(loader.dataset)} images"
                    )

    # Confirm we produced exactly one row per study.
    if prediction_count != len(loader.dataset):
        raise ValueError(
            f"Expected {len(loader.dataset)} rows, "
            f"got {prediction_count}"
        )

    print("\nBATCH INFERENCE SUMMARY")
    print("-" * 45)
    print(f"Split: {split_name}")
    print(f"Images processed: {prediction_count}")
    print(f"Findings saved: {len(findings)}")
    print(f"Device used: {device}")
    print(f"Output file: {output_path}")
    print("Batch inference: PASSED")


# --------------------------------------------------
# 5. MAIN
# --------------------------------------------------

def main():
    """Run prediction using CMD-selected options."""

    args = parse_arguments()

    predict_split(
        split_name=args.split,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()