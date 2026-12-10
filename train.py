"""Train the MNIST CNN and generate actual evaluation outputs."""

from __future__ import annotations

import argparse
import json

import tensorflow as tf
from tensorflow import keras

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.data_loader import get_dataset_summary, load_mnist
from src.evaluation import evaluate_model
from src.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive integers.")

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    (x_train, y_train), (x_test, y_test) = load_mnist()
    summary = get_dataset_summary(y_train, y_test)
    model = build_model()
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )
    model.save(str(MODEL_PATH))
    metrics = evaluate_model(model, x_test, y_test, history, RESULTS_DIR)
    metrics["dataset"] = summary
    metrics["epochs_requested"] = args.epochs
    metrics["batch_size"] = args.batch_size
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Trained model saved to: {MODEL_PATH}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4%}")
    print(f"Evaluation outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
