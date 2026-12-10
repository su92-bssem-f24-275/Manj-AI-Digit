"""Load and prepare the MNIST dataset."""

from __future__ import annotations

import numpy as np


def load_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load MNIST and return normalized image arrays and integer labels."""
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return (x_train, y_train.astype("int64")), (x_test, y_test.astype("int64"))


def get_dataset_summary(
    y_train: np.ndarray, y_test: np.ndarray
) -> dict[str, object]:
    """Return observed dataset sizes and class counts."""
    return {
        "training_images": int(len(y_train)),
        "testing_images": int(len(y_test)),
        "class_distribution": {
            str(digit): int(np.count_nonzero(y_train == digit))
            for digit in range(10)
        },
    }
