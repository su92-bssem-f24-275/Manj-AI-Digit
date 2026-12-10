"""Small command-line prediction utility for one image."""

from __future__ import annotations

import argparse

from config import MODEL_PATH
from src.model import load_trained_model
from src.prediction import predict_digit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to a digit image")
    args = parser.parse_args()

    from PIL import Image

    model = load_trained_model(MODEL_PATH)
    result = predict_digit(model, Image.open(args.image))
    print(f"Predicted digit: {result['digit']}")
    print(f"Confidence: {result['confidence']:.2%}")
    for digit, probability in enumerate(result["probabilities"]):
        print(f"{digit}: {probability:.2%}")


if __name__ == "__main__":
    main()
