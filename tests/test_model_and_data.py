import unittest
from pathlib import Path

import numpy as np

from config import MODEL_PATH
from src.data_loader import get_dataset_summary
from src.model import load_trained_model


class ModelAndDataTests(unittest.TestCase):
    def test_dataset_summary_uses_observed_labels(self) -> None:
        y_train = np.array([0, 0, 3, 9, 9])
        y_test = np.array([1, 9])
        summary = get_dataset_summary(y_train, y_test)
        self.assertEqual(summary["training_images"], 5)
        self.assertEqual(summary["testing_images"], 2)
        self.assertEqual(summary["class_distribution"]["0"], 2)
        self.assertEqual(summary["class_distribution"]["3"], 1)

    @unittest.skipUnless(
        (Path.home() / ".keras" / "datasets" / "mnist.npz").is_file(),
        "MNIST is not cached; training downloads it.",
    )
    def test_loads_cached_mnist_with_expected_shapes(self) -> None:
        from src.data_loader import load_mnist

        (x_train, y_train), (x_test, y_test) = load_mnist()
        self.assertEqual(x_train.shape, (60000, 28, 28, 1))
        self.assertEqual(y_train.shape, (60000,))
        self.assertEqual(x_test.shape, (10000, 28, 28, 1))
        self.assertEqual(y_test.shape, (10000,))

    def test_missing_model_has_actionable_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "python train.py"):
            load_trained_model(Path("missing-model-for-test.keras"))

    @unittest.skipUnless(MODEL_PATH.is_file(), "Train the model to run this integration test.")
    def test_loads_trained_model(self) -> None:
        model = load_trained_model(MODEL_PATH)
        self.assertEqual(model.input_shape, (None, 28, 28, 1))
        self.assertEqual(model.output_shape, (None, 10))


if __name__ == "__main__":
    unittest.main()
