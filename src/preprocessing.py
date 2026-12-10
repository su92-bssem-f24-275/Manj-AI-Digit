"""Convert drawn and uploaded images to the MNIST model input format."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _as_grayscale(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("L"), dtype=np.uint8)

    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("The uploaded image is empty.")
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    elif array.ndim == 3 and array.shape[-1] in (3, 4):
        if np.issubdtype(array.dtype, np.floating) and float(array.max()) <= 1.0:
            array = array * 255.0
        array = np.asarray(Image.fromarray(np.clip(array, 0, 255).astype("uint8")).convert("L"))
    elif array.ndim != 2:
        raise ValueError("Image must be grayscale, RGB, or RGBA.")

    if np.issubdtype(array.dtype, np.floating) and array.size and float(array.max()) <= 1.0:
        array = array * 255.0
    return np.clip(array, 0, 255).astype("uint8")


def preprocess_image(image: Image.Image | np.ndarray) -> np.ndarray:
    """Return a normalized (1, 28, 28, 1) image using MNIST conventions.

    The foreground is inferred from the border color, then cropped, resized
    proportionally to fit within 20x20 pixels, and centered on a 28x28 canvas.
    """
    grayscale = _as_grayscale(image)
    if grayscale.ndim != 2 or min(grayscale.shape) < 1:
        raise ValueError("Image must have non-zero width and height.")

    border = np.concatenate(
        (grayscale[0, :], grayscale[-1, :], grayscale[:, 0], grayscale[:, -1])
    )
    background_is_light = float(np.median(border)) >= 127.5
    contrast = 255 - grayscale if background_is_light else grayscale
    peak = int(contrast.max())
    if peak < 20:
        raise ValueError("No digit was detected. Draw or upload a non-blank digit.")

    threshold = max(10, int(peak * 0.12))
    foreground = np.where(contrast >= threshold, contrast, 0).astype("uint8")
    rows, columns = np.nonzero(foreground)
    if not len(rows):
        raise ValueError("No digit was detected. Draw or upload a non-blank digit.")

    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(columns.min()), int(columns.max()) + 1
    cropped = Image.fromarray(foreground[top:bottom, left:right], mode="L")

    scale = min(20 / cropped.width, 20 / cropped.height)
    resized_size = (
        max(1, int(round(cropped.width * scale))),
        max(1, int(round(cropped.height * scale))),
    )
    resized = cropped.resize(resized_size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), color=0)
    offset = ((28 - resized.width) // 2, (28 - resized.height) // 2)
    canvas.paste(resized, offset)

    return (np.asarray(canvas, dtype="float32") / 255.0)[None, ..., None]
