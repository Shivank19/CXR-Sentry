"""
File: 15.test_chexpert_model.py

Purpose:
    Load the pretrained CheXpert DenseNet-121 classifier
    and test inference on one IU Chest X-ray image.

Model:
    TorchXRayVision DenseNet-121
    Pretrained weights: densenet121-res224-chex

Hardware:
    Intel Arc XPU when available, otherwise CPU.

Output:
    Console summary of model loading, supported
    findings, inference shape, and raw prediction scores.

Note:
    Raw scores are not calibrated probabilities.
    No training or dataset modification is performed.
"""

from pathlib import Path
import csv

import torch
import torchxrayvision as xrv

from preprocessing import preprocess_xray


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

TRAIN_CSV = ROOT / "data" / "splits" / "train.csv"

MODEL_WEIGHTS = "densenet121-res224-chex"

DEVICE = torch.device(
    "xpu" if torch.xpu.is_available() else "cpu"
)


# --------------------------------------------------
# 2. LOAD ONE TEST IMAGE
# --------------------------------------------------

def load_sample_image():
    """Load the first training image for inference."""

    with TRAIN_CSV.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        record = next(csv.DictReader(file))

    image_path = ROOT / record["image_path"]

    # Reuse our validated preprocessing pipeline.
    image = preprocess_xray(image_path)

    # Add batch dimension: [1, 224, 224]
    # becomes [1, 1, 224, 224].
    image = image.unsqueeze(0)

    return record["study_id"], image


# --------------------------------------------------
# 3. LOAD PRETRAINED CLASSIFIER
# --------------------------------------------------

def load_classifier():
    """Load CheXpert-trained DenseNet-121 weights."""

    print("Loading pretrained CheXpert DenseNet-121...")

    # We need raw logits for later probability calibration.
    model = xrv.models.DenseNet(
        weights=MODEL_WEIGHTS,
        apply_sigmoid=False
    )

    # Disable the library's default operating-point
    # rescaling so that output contains raw logits.
    model.op_threshs = None

    # Disable training behavior such as dropout.
    model.eval()

    # Move the model onto Intel Arc or CPU.
    model = model.to(DEVICE)

    return model


# --------------------------------------------------
# 4. RUN INFERENCE
# --------------------------------------------------

def main():
    """Test the classifier on one actual chest X-ray."""

    print("Starting CheXpert classifier test...")
    print(f"Device: {DEVICE}")

    # Load pretrained model.
    model = load_classifier()

    print("Model loaded successfully.")
    print(f"Pretrained weights: {MODEL_WEIGHTS}")

    # Display the findings supported by the weights.
    supported = [
        name for name in model.pathologies if name
    ]

    print("\nSUPPORTED CHEXPERT FINDINGS")
    print("-" * 45)

    for finding in supported:
        print(f"  {finding}")

    # Load a sample X-ray.
    study_id, image = load_sample_image()

    # Transfer the image tensor to the GPU.
    image = image.to(DEVICE)

    print(f"\nTesting study: {study_id}")
    print(f"Input tensor shape: {tuple(image.shape)}")

    # No gradients are required during inference.
    with torch.inference_mode():
        output = model(image)

    # Synchronize before checking the output on Intel GPU.
    if DEVICE.type == "xpu":
        torch.xpu.synchronize()

    # Move results to CPU for inspection.
    output = output.cpu()

    assert output.shape == (
        1, len(model.pathologies)
    )

    assert torch.isfinite(output).all().item()

    print(f"Output tensor shape: {tuple(output.shape)}")

    print("\nRAW MODEL SCORES (LOGITS)")
    print("-" * 45)

    # Empty pathology names correspond to outputs
    # not trained for this particular weight set.
    for index, finding in enumerate(model.pathologies):

        if not finding:
            continue

        score = output[0, index].item()

        print(f"{finding}: {score:.4f}")

    print("\nCheXpert DenseNet-121 inference: PASSED")
    print(f"Execution device: {DEVICE}")


if __name__ == "__main__":
    main()