import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.preprocessing import preprocess_image


class PreprocessingTests(unittest.TestCase):
    def make_digit(self, background: int, foreground: int) -> Image.Image:
        image = Image.new("L", (120, 120), color=background)
        draw = ImageDraw.Draw(image)
        draw.line((35, 25, 35, 95), fill=foreground, width=12)
        draw.line((35, 25, 75, 25), fill=foreground, width=12)
        draw.line((35, 60, 68, 60), fill=foreground, width=12)
        return image

    def test_normalizes_and_centers_dark_ink_on_light_background(self) -> None:
        result = preprocess_image(self.make_digit(255, 0))
        self.assertEqual(result.shape, (1, 28, 28, 1))
        self.assertEqual(result.dtype, np.float32)
        self.assertGreater(float(result.max()), 0.9)
        self.assertTrue(np.all((result >= 0.0) & (result <= 1.0)))

    def test_accepts_light_ink_on_dark_background(self) -> None:
        result = preprocess_image(self.make_digit(0, 255))
        self.assertEqual(result.shape, (1, 28, 28, 1))
        self.assertGreater(float(result.max()), 0.9)

    def test_rejects_blank_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "No digit was detected"):
            preprocess_image(Image.new("RGB", (50, 50), color="white"))

    def test_rejects_invalid_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "grayscale, RGB, or RGBA"):
            preprocess_image(np.zeros((10, 10, 2), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
