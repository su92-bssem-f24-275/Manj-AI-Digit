"""Evaluation metrics and visualizations generated from real model runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from config import RESULTS_DIR

if TYPE_CHECKING:
    from tensorflow import keras
    from tensorflow.keras.callbacks import History


def evaluate_model(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    history: History,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, object]:
    """Evaluate the model and persist observed metrics and plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    predictions = np.asarray(model.predict(x_test, verbose=0)).argmax(axis=1)
    report = classification_report(
        y_test,
        predictions,
        labels=list(range(10)),
        target_names=[str(i) for i in range(10)],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=list(range(10)))
    values = history.history
    metrics: dict[str, object] = {
        "test_images": int(len(y_test)),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "classification_report": report,
        "training_history": {
            key: [float(value) for value in sequence]
            for key, sequence in values.items()
        },
    }

    accuracy_figure, accuracy_axis = plt.subplots(figsize=(8, 5))
    for key in ("accuracy", "val_accuracy"):
        if key in values:
            accuracy_axis.plot(values[key], label=key.replace("_", " ").title())
    accuracy_axis.set(xlabel="Epoch", ylabel="Accuracy", title="Training and Validation Accuracy")
    accuracy_axis.legend()
    accuracy_figure.tight_layout()
    accuracy_figure.savefig(results_dir / "accuracy.png", dpi=150)
    plt.close(accuracy_figure)

    loss_figure, loss_axis = plt.subplots(figsize=(8, 5))
    for key in ("loss", "val_loss"):
        if key in values:
            loss_axis.plot(values[key], label=key.replace("_", " ").title())
    loss_axis.set(xlabel="Epoch", ylabel="Loss", title="Training and Validation Loss")
    loss_axis.legend()
    loss_figure.tight_layout()
    loss_figure.savefig(results_dir / "loss.png", dpi=150)
    plt.close(loss_figure)

    matrix_figure, matrix_axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=matrix_axis)
    matrix_axis.set(xlabel="Predicted digit", ylabel="True digit", title="MNIST Test Confusion Matrix")
    matrix_figure.tight_layout()
    matrix_figure.savefig(results_dir / "confusion_matrix.png", dpi=150)
    plt.close(matrix_figure)

    text_report = classification_report(
        y_test,
        predictions,
        labels=list(range(10)),
        target_names=[str(i) for i in range(10)],
        zero_division=0,
    )
    (results_dir / "classification_report.txt").write_text(text_report, encoding="utf-8")
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics
