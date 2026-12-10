"""Prediction helpers shared by the app and tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np
from PIL import Image

from src.preprocessing import preprocess_image

if TYPE_CHECKING:
    from tensorflow import keras


class PredictionResult(TypedDict):
    digit: int
    confidence: float
    probabilities: list[float]
    processed_image: np.ndarray


def predict_digit(
    model: keras.Model, image: Image.Image | np.ndarray
) -> PredictionResult:
    """Predict a digit and return all ten probabilities plus processed input."""
    processed = preprocess_image(image)
    raw_probabilities = np.asarray(model.predict(processed, verbose=0), dtype="float64")
    if raw_probabilities.shape != (1, 10):
        raise ValueError("The model must return one probability for each digit 0–9.")
    probabilities = raw_probabilities[0]
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("The model returned invalid prediction probabilities.")

    digit = int(np.argmax(probabilities))
    return {
        "digit": digit,
        "confidence": float(probabilities[digit]),
        "probabilities": probabilities.tolist(),
        "processed_image": processed[0, :, :, 0],
    }
