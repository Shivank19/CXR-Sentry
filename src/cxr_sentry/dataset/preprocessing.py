"""
File: preprocessing.py

Purpose:
    Prepare chest X-ray images for a pretrained
    TorchXRayVision DenseNet-121 encoder.

Input:
    Path to a PNG image.

Output:
    PyTorch tensor of shape (1, 224, 224).

Processing:
    1. Convert to grayscale.
    2. Apply TorchXRayVision normalization.
    3. Center-crop to a square.
    4. Resize to 224 x 224.
    5. Convert to a float32 PyTorch tensor.

The original PNG files are not modified.
"""

from pathlib import Path

import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

IMAGE_SIZE = 224

# Reuse TorchXRayVision's standard transformations.
CENTER_CROP = xrv.datasets.XRayCenterCrop()
RESIZE = xrv.datasets.XRayResizer(IMAGE_SIZE)


# --------------------------------------------------
# 2. PREPROCESSING FUNCTION
# --------------------------------------------------

def preprocess_xray(image_path):
    """
    Load and preprocess one chest X-ray.

    Args:
        image_path:
            Path to the original PNG image.

    Returns:
        torch.Tensor:
            Float32 tensor with shape (1, 224, 224).

    Raises:
        FileNotFoundError:
            If the image does not exist.

        ValueError:
            If the processed image is invalid.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image does not exist: {image_path}"
        )

    # Load the original PNG and convert it
    # to a single grayscale channel.
    with Image.open(image_path) as image:
        grayscale = image.convert("L")

        image_array = np.asarray(
            grayscale,
            dtype=np.float32
        )

    # Convert 8-bit pixel intensities from [0, 255]
    # to the [-1024, 1024] range expected by
    # pretrained TorchXRayVision models.
    #
    # reshape=True adds the channel dimension,
    # changing [H, W] into [1, H, W].
    normalized = xrv.utils.normalize(
        image_array,
        maxval=255,
        reshape=True
    )

    # Crop around the image center using
    # TorchXRayVision's standard transformation.
    cropped = CENTER_CROP(normalized)

    # Resize to the encoder's target resolution.
    resized = RESIZE(cropped)

    # Ensure the data is float32 and stored
    # contiguously in memory.
    resized = np.ascontiguousarray(
        resized,
        dtype=np.float32
    )

    # Convert the NumPy array into a PyTorch tensor.
    tensor = torch.from_numpy(resized)

    # Validate the shape and numerical values.
    if tensor.shape != (1, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Unexpected tensor shape: {tensor.shape}"
        )

    if not torch.isfinite(tensor).all():
        raise ValueError(
            f"Invalid pixel values: {image_path}"
        )

    return tensor