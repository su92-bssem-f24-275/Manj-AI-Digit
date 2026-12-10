import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.prediction import predict_digit


class FixedOutputModel:
    def predict(self, images: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.input_shape = images.shape
        return np.array([[0.01, 0.02, 0.03, 0.04, 0.80, 0.02, 0.02, 0.02, 0.02, 0.02]])


class PredictionTests(unittest.TestCase):
    def test_prediction_includes_digit_confidence_and_all_probabilities(self) -> None:
        image = Image.new("L", (64, 64), color=255)
        ImageDraw.Draw(image).line((20, 10, 20, 55), fill=0, width=8)
        model = FixedOutputModel()

        result = predict_digit(model, image)

        self.assertEqual(result["digit"], 4)
        self.assertAlmostEqual(result["confidence"], 0.8)
        self.assertEqual(len(result["probabilities"]), 10)
        self.assertEqual(model.input_shape, (1, 28, 28, 1))
        self.assertEqual(result["processed_image"].shape, (28, 28))

    def test_blank_image_is_rejected_before_model_inference(self) -> None:
        with self.assertRaisesRegex(ValueError, "No digit was detected"):
            predict_digit(FixedOutputModel(), Image.new("L", (40, 40), color=0))


if __name__ == "__main__":
    unittest.main()
