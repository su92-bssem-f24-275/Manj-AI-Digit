"""Streamlit dashboard for the MNIST handwritten digit recognizer."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import keras
import streamlit as st
import tensorflow as tf
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from config import (
    DATABASE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RESULTS_DIR,
)
from src.database import (
    add_prediction,
    clear_predictions,
    export_predictions_csv,
    get_predictions,
    initialize_database,
)
from src.data_loader import get_dataset_summary, load_mnist
from src.model import load_trained_model
from src.prediction import predict_digit


st.set_page_config(
    page_title="Digit AI | Handwritten Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_styles() -> None:
    css_path = Path(__file__).parent / "assets" / "custom.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_trained_model(MODEL_PATH)


@st.cache_data
def get_mnist_data():
    return load_mnist()


def read_metrics() -> dict[str, object] | None:
    if not METRICS_PATH.is_file():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def show_training_requirement() -> None:
    st.warning(
        "The trained model is not available yet. From the project folder, run "
        "`python train.py` (or `python train.py --epochs 5`) and then refresh this page."
    )


def home_page(metrics: dict[str, object] | None) -> None:
    st.title("AI Handwritten Digit Recognition - Updated")
    st.write(
        "Recognize handwritten digits from 0 to 9 using a Convolutional Neural "
        "Network trained on the MNIST dataset."
    )
    data = metrics.get("dataset", {}) if metrics else {}
    training_images = data.get("training_images", "Run training to load")
    testing_images = data.get("testing_images", "Run training to load")
    accuracy = metrics.get("test_accuracy") if metrics else None
    status = "Trained and evaluated" if metrics else (
        "Model file found; evaluation pending" if MODEL_PATH.is_file() else "Training required"
    )

    left, middle, right = st.columns(3)
    left.metric("Training images", f"{training_images:,}" if isinstance(training_images, int) else training_images)
    middle.metric("Test images", f"{testing_images:,}" if isinstance(testing_images, int) else testing_images)
    right.metric("Test accuracy", f"{accuracy:.2%}" if isinstance(accuracy, (int, float)) else "Not measured")
    st.info(f"Model status: **{status}**")

    st.subheader("CNN architecture")
    st.code(
        "28×28×1 input → Conv2D(32) → MaxPool → Conv2D(64) → MaxPool\n"
        "→ Flatten → Dense(128) → Dropout(0.3) → Softmax(10)",
        language="text",
    )
    st.caption("Use the navigation menu to recognize a digit, inspect model results, or review prediction history.")


def recognition_page() -> None:
    st.title("Digit Recognition")
    st.write("Draw a single digit or upload an image. The model processes it using the same normalized 28×28 input format.")
    if not MODEL_PATH.is_file():
        show_training_requirement()
        return

    try:
        model = get_model()
    except (OSError, ValueError) as error:
        st.error(f"Could not load the trained model: {error}")
        return

    draw_column, upload_column = st.columns(2)
    with draw_column:
        st.subheader("Draw a digit")
        if "canvas_version" not in st.session_state:
            st.session_state.canvas_version = 0
        canvas = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=18,
            stroke_color="#111827",
            background_color="#FFFFFF",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key=f"digit_canvas_{st.session_state.canvas_version}",
        )
        if st.button("Clear drawing"):
            st.session_state.canvas_version += 1
            st.session_state.pop("last_result", None)
            st.rerun()

    with upload_column:
        st.subheader("Or upload an image")
        uploaded_file = st.file_uploader(
            "Choose a PNG, JPG, or JPEG image",
            type=["png", "jpg", "jpeg"],
            key="digit_upload",
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded image", width=220)

    selected_image = None
    input_type = "drawn"
    if uploaded_file is not None:
        try:
            selected_image = Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGBA")
            input_type = "uploaded"
        except (OSError, ValueError) as error:
            st.error(f"Unable to read the uploaded image: {error}")
    elif canvas.image_data is not None:
        selected_image = canvas.image_data


    if st.button("Predict digit", type="primary"):
        if selected_image is None:
            st.warning("Draw a digit or upload an image first.")
        else:
            try:
                result = predict_digit(model, selected_image)
                add_prediction(
                    DATABASE_PATH,
                    result["digit"],
                    result["confidence"],
                    input_type,
                )
                st.session_state.last_result = result
            except (ValueError, OSError) as error:
                st.error(str(error))

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        result_column, image_column = st.columns([1, 2])
        with result_column:
            st.metric("Predicted digit", str(result["digit"]))
            st.metric("Confidence", f"{result['confidence']:.2%}")
        with image_column:
            st.image(
                result["processed_image"],
                caption="Processed 28 × 28 input",
                width=180,
                clamp=True,
            )
        probability_frame = pd.DataFrame(
            {
                "Digit": [str(i) for i in range(10)],
                "Probability": result["probabilities"],
            }
        ).set_index("Digit")
        st.subheader("Probability for each digit")
        st.bar_chart(probability_frame)


def performance_page(metrics: dict[str, object] | None) -> None:
    st.title("Model Performance")
    if metrics is None:
        st.info("Evaluation metrics will appear here after `python train.py` completes.")
        return
    accuracy = float(metrics["test_accuracy"])
    loss = float(metrics["test_loss"])
    train_history = metrics.get("training_history", {})
    accuracy_history = train_history.get("accuracy", [])
    validation_accuracy = train_history.get("val_accuracy", [])
    columns = st.columns(3)
    columns[0].metric("Test accuracy", f"{accuracy:.2%}")
    columns[1].metric("Test loss", f"{loss:.4f}")
    columns[2].metric("Test images", f"{int(metrics['test_images']):,}")

    if accuracy_history:
        st.subheader("Training accuracy")
        st.line_chart(
            pd.DataFrame(
                {
                    "Training": accuracy_history,
                    "Validation": validation_accuracy,
                }
            )
        )
    for chart_name, title in (
        ("accuracy.png", "Accuracy plot"),
        ("loss.png", "Loss plot"),
        ("confusion_matrix.png", "Confusion matrix"),
    ):
        chart_path = RESULTS_DIR / chart_name
        if chart_path.is_file():
            st.subheader(title)
            st.image(str(chart_path), use_container_width=True)
    report_path = RESULTS_DIR / "classification_report.txt"
    if report_path.is_file():
        st.subheader("Classification report")
        st.code(report_path.read_text(encoding="utf-8"), language="text")


def dataset_page() -> None:
    st.title("MNIST Dataset Explorer")
    st.write("Inspect the official MNIST split and one actual training example for each digit class.")
    if not st.button("Load MNIST dataset"):
        st.caption("Loading accesses the local Keras cache or downloads MNIST on first use.")
        return
    with st.spinner("Loading MNIST..."):
        (x_train, y_train), (x_test, y_test) = get_mnist_data()
    summary = get_dataset_summary(y_train, y_test)
    train_column, test_column = st.columns(2)
    train_column.metric("Training images", f"{summary['training_images']:,}")
    test_column.metric("Test images", f"{summary['testing_images']:,}")
    distribution = pd.DataFrame(
        {
            "Digit": [str(i) for i in range(10)],
            "Training examples": [
                summary["class_distribution"][str(i)] for i in range(10)
            ],
        }
    ).set_index("Digit")
    st.subheader("Training class distribution")
    st.bar_chart(distribution)

    st.subheader("One training sample per digit")
    samples = []
    for digit in range(10):
        sample_index = int((y_train == digit).argmax())
        samples.append((digit, x_train[sample_index, :, :, 0]))
    columns = st.columns(5)
    for index, (digit, sample) in enumerate(samples):
        columns[index % 5].image(sample, caption=f"Digit {digit}", width=110, clamp=True)


def history_page() -> None:
    st.title("Prediction History")
    initialize_database(DATABASE_PATH)
    records = get_predictions(DATABASE_PATH)
    if records:
        frame = pd.DataFrame(records)
        frame["confidence"] = frame["confidence"].map(lambda value: f"{value:.2%}")
        st.dataframe(frame, use_container_width=True, hide_index=True)
        st.download_button(
            "Download history as CSV",
            data=export_predictions_csv(DATABASE_PATH),
            file_name="digit_prediction_history.csv",
            mime="text/csv",
        )
        if st.button("Clear history", type="secondary"):
            clear_predictions(DATABASE_PATH)
            st.rerun()
    else:
        st.info("No predictions have been saved yet.")


def about_page() -> None:
    st.title("About the Project")
    st.markdown(
        """
### Introduction
This application classifies handwritten numerical digits with a CNN trained on
the MNIST handwritten-digit dataset.

### Objectives
- Prepare user drawings and images in a consistent MNIST-style format.
- Train and evaluate an understandable convolutional neural network.
- Present actual model probabilities, evaluation results, and persistent history.

### Dataset and workflow
MNIST contains grayscale 28 × 28 images in ten classes. The training workflow
loads and normalizes its official train/test splits, fits a CNN with a validation
split, and evaluates only against the held-out test split. Inference converts an
input to grayscale, determines its foreground from the border, crops and centers
the digit, and scales it to 28 × 28 pixels.

### CNN in brief
Convolution layers learn local patterns such as strokes and curves. Max pooling
reduces spatial dimensions. Dense layers combine those features, and softmax
produces a probability for each digit.

### Technologies
Python, TensorFlow/Keras, NumPy, Pillow, scikit-learn, Matplotlib, Seaborn,
Streamlit, Streamlit Drawable Canvas, Pandas, and SQLite.

### Future enhancements
Support multi-digit segmentation, additional writing styles and alphabets,
model quantization, and deployment behind an authenticated service.
"""
    )


def render_footer() -> None:
    st.markdown(
        '<div class="app-footer">Developed By Mohsin Manj</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    load_styles()
    initialize_database(DATABASE_PATH)
    metrics = read_metrics()
    with st.sidebar:
        st.title("Digit AI")
        page = st.radio(
            "Navigate",
            [
                "Home Dashboard",
                "Digit Recognition",
                "Dataset Explorer",
                "Model Performance",
                "Prediction History",
                "About Project",
            ],
        )
        st.caption("MNIST · CNN · Local application")
        st.sidebar.write("TensorFlow:", tf.__version__)
        st.sidebar.write("Keras:", keras.__version__)
        model_file = Path(MODEL_PATH)
        st.sidebar.write("Model path:", str(model_file.resolve()))
        st.sidebar.write("Model exists:", model_file.is_file())

        if model_file.is_file():
            st.sidebar.write("Model size:", model_file.stat().st_size)
            model_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
            st.sidebar.write("Model SHA256:", model_hash)

    if page == "Home Dashboard":
        home_page(metrics)
    elif page == "Digit Recognition":
        recognition_page()
    elif page == "Dataset Explorer":
        dataset_page()
    elif page == "Model Performance":
        performance_page(metrics)
    elif page == "Prediction History":
        history_page()
    else:
        about_page()
    render_footer()


if __name__ == "__main__":
    main()
