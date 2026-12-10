# AI-Based Handwritten Digit Recognition Using Deep Learning

**University project report template — BS Software Engineering, 5th Semester**

> **Results integrity:** Model metrics and screenshots are intentionally not
> fabricated. Run `python train.py`, then replace the marked result fields using
> `results/metrics.json`, generated figures, and screenshots captured from the
> local application.

## Abstract

This project implements a local application for recognizing handwritten digits
from zero to nine. A Convolutional Neural Network (CNN) is trained with the
training split of the MNIST dataset and evaluated against its held-out test split.
The application accepts a mouse/touch drawing or an uploaded image, preprocesses
the image into a centered 28 × 28 grayscale input, and displays the model's
predicted class and probabilities. A Streamlit interface presents evaluation
results, while SQLite stores real prediction events and supports CSV export.
The implementation separates data loading, preprocessing, model construction,
training, evaluation, inference, and persistence so that each part can be tested
and understood independently.

**Keywords:** handwritten digit recognition, CNN, deep learning, MNIST,
TensorFlow, Streamlit

## Acknowledgement template

I would like to express my gratitude to **[Supervisor Name]** for guidance and
feedback during this project. I also thank **[Department/Institution]**, my
classmates, and family for their support. The MNIST dataset and the open-source
software communities made this educational implementation possible.

## Table of contents

1. Introduction
2. Literature Review
3. System Analysis and Design
4. Implementation
5. Results and Testing
6. Conclusion and Future Work
7. References
8. Appendix

## Chapter 1: Introduction

### 1.1 Background

Handwritten digit recognition maps a human-written digit image to one of ten
numeric classes. It is a useful introductory computer-vision problem because
digits vary in shape, stroke width, slant, and writing style. Deep learning,
especially convolutional neural networks, can learn visual features directly
from labeled examples.

### 1.2 Problem statement

Manual digit entry is slow and can introduce transcription errors. A system is
needed that can accept a digit image, apply consistent preprocessing, produce a
machine-learned classification with per-class scores, and let a user review
previous predictions.

### 1.3 Objectives

- Load and preprocess MNIST train/test data.
- Build and train a CNN using TensorFlow/Keras.
- Evaluate the model with held-out data and standard classification metrics.
- Recognize user-drawn and uploaded single-digit images.
- Persist prediction history locally and export it as CSV.
- Provide beginner-friendly setup instructions and tests.

### 1.4 Scope

The system targets one digit per image (classes 0–9) and runs locally on Windows.
It is an educational demonstration, not a financial, medical, identity, or
high-assurance recognition system. Multi-digit segmentation, cloud hosting, and
authentication are outside the current scope.

### 1.5 Significance

The project demonstrates the end-to-end software lifecycle for a small AI
application: data handling, model training, inference, evaluation, user
interaction, persistence, and validation.

## Chapter 2: Literature Review

### 2.1 Handwritten digit recognition

Recognition is challenging because the same digit can be written with different
slants, proportions, stroke thicknesses, and connections. A classifier must learn
features that generalize across these variations.

### 2.2 Machine learning and deep learning

Machine learning estimates patterns from examples. Traditional workflows often
depend on hand-engineered features. Deep learning uses layered neural networks
to learn feature representations and decision boundaries from data.

### 2.3 Convolutional neural networks

A convolution applies learned filters across local image regions, detecting
patterns such as edges and curves. Pooling reduces spatial dimensions and
increases tolerance to small shifts. Dense layers combine extracted features.
Softmax converts output logits into class probabilities.

### 2.4 MNIST dataset

MNIST is a standard collection of grayscale handwritten digit images with ten
classes and 28 × 28 pixel dimensions. Its conventional split contains 60,000
training images and 10,000 test images. The project loads these splits using
Keras and records the observed counts in the generated metrics file.

### 2.5 Existing approaches

Digit classifiers range from linear models and support-vector machines to
multilayer perceptrons and CNNs. CNNs are a natural fit for images because
convolution preserves local spatial structure and shares filter weights across
locations. This project uses a compact CNN to keep training and explanation
manageable for an introductory university project.

## Chapter 3: System Analysis and Design

### 3.1 Functional requirements

1. Load and normalize MNIST data.
2. Train a CNN with configurable epochs and batch size.
3. Evaluate on unseen test images and save metrics/figures.
4. Accept a drawn or uploaded single-digit image.
5. Reject blank or invalid input with an understandable message.
6. Show a prediction, confidence, all ten probabilities, and processed input.
7. Save predictions in SQLite and export or clear history.
8. Display model status and actual evaluation artifacts.

### 3.2 Non-functional requirements

- Run locally on Windows with Python 3.11.
- Keep modules reusable and tests focused.
- Avoid reporting accuracy before an actual evaluation.
- Use clear errors for a missing model or invalid input.
- Keep image processing consistent between upload and drawing flows.

### 3.3 Use cases

```mermaid
flowchart LR
    User --> Dashboard[View dashboard]
    User --> Draw[Draw digit]
    User --> Upload[Upload digit image]
    Draw --> Predict[Request prediction]
    Upload --> Predict
    Predict --> Results[View digit and probabilities]
    Predict --> History[Save prediction]
    User --> Review[Review or export history]
    Trainer[Project developer] --> Train[Train and evaluate CNN]
    Train --> Artifacts[Model, metrics, and plots]
    Artifacts --> Dashboard
```

### 3.4 System architecture

```mermaid
flowchart TD
    UI[Streamlit UI] --> Prep[Image preprocessing]
    Prep --> Inference[TensorFlow CNN inference]
    Inference --> UI
    Inference --> SQLite[(Prediction history)]
    Trainer[train.py] --> Loader[MNIST loader]
    Loader --> CNN[CNN training]
    CNN --> Evaluation[Held-out evaluation]
    CNN --> ModelFile[models/*.keras]
    Evaluation --> Results[results/*]
    ModelFile --> UI
    Results --> UI
```

### 3.5 Data flow and activity

1. User draws or uploads one image.
2. The application converts it to grayscale and infers foreground polarity from
   the border.
3. Foreground is cropped, scaled proportionally, centered, and normalized.
4. The trained model returns ten class scores.
5. The interface shows the maximum-score digit and every class score.
6. The event (digit, confidence, timestamp, input source) is written to SQLite.

Training is separate from application startup: load/normalize MNIST, fit with a
validation split and early stopping, save the model, evaluate the test split, and
write real plots and metrics.

## Chapter 4: Implementation

### 4.1 Technologies

Python 3.11, TensorFlow/Keras, NumPy, Pandas, Pillow, scikit-learn, Matplotlib,
Seaborn, Streamlit, Streamlit Drawable Canvas, SQLite, and `unittest`.

### 4.2 Dataset preparation and preprocessing

`src/data_loader.py` loads MNIST, converts pixels to `float32` in [0, 1], adds a
single channel dimension, and retains integer labels. User input is processed by
`src/preprocessing.py`: grayscale conversion, border-based polarity selection,
blank detection, bounding-box crop, aspect-preserving resize to fit 20 × 20, and
centering on a 28 × 28 black canvas.

### 4.3 CNN and training

The model accepts 28 × 28 × 1 images and uses two convolution/max-pooling blocks
(32 and 64 filters), a 128-unit ReLU dense layer, 0.3 dropout, and a 10-unit
softmax output. It is compiled with Adam, sparse categorical cross-entropy, and
accuracy. Training uses a 10% validation split, early stopping, and a best
validation-loss checkpoint.

### 4.4 Evaluation

`src/evaluation.py` evaluates held-out data and generates accuracy/loss plots,
confusion matrix, classification report, and JSON metrics. Metrics must be copied
from the generated artifacts after training.

### 4.5 Web application and database

`app.py` provides dashboard, recognition, performance, history, and about
sections. `src/database.py` creates the local SQLite table, records successful
predictions, displays records, exports CSV, and clears history.

## Chapter 5: Results and Testing

### 5.1 Actual experimental results

Complete this section only after running training:

| Measure | Actual value |
|---|---|
| Training images observed | See `dataset.training_images` in `results/metrics.json` |
| Test images observed | See `dataset.testing_images` in `results/metrics.json` |
| Test accuracy | See `test_accuracy` in `results/metrics.json` |
| Test loss | See `test_loss` in `results/metrics.json` |
| Per-class precision/recall/F1 | `results/classification_report.txt` |

Insert generated `accuracy.png`, `loss.png`, and `confusion_matrix.png` here.
Attach screenshots captured from the running local application; do not use
mockups as evidence of actual execution.

### 5.2 Test cases

| Test | Expected outcome |
|---|---|
| Preprocess a digit on a light background | Batch shape `(1, 28, 28, 1)`, values in [0, 1] |
| Preprocess a digit on a dark background | Foreground becomes positive MNIST-style input |
| Submit a blank image | Clear `ValueError`, no model call |
| Predict with a ten-class output | Digit, confidence, and ten probabilities are returned |
| Save and retrieve a history event | Stored class, input type, and timestamp are present |
| Export and clear history | CSV includes saved rows; clear removes them |
| Load absent model | Actionable message tells user to train first |
| Load trained model | Input/output shapes are 28×28×1 and ten classes |

Run all unit tests with `python -m unittest discover -s tests -v`. The trained
model loading test runs only once a model artifact exists.

## Chapter 6: Conclusion and Future Work

The project provides a modular local application that connects MNIST training,
CNN inference, image preprocessing, actual evaluation, a Streamlit dashboard,
and local prediction history. Its outputs are generated from execution rather
than hard-coded experimental claims.

Possible extensions include multi-digit detection and segmentation, data
augmentation for diverse handwriting, model quantization for low-powered
devices, user-managed datasets, accessibility improvements, and controlled
deployment with authentication.

## References

1. Y. LeCun, C. Cortes, and C. J. C. Burges, “The MNIST Database of Handwritten
   Digits,” Yann LeCun's MNIST database, http://yann.lecun.com/exdb/mnist/.
2. F. Chollet, *Deep Learning with Python*, 2nd ed., Manning Publications, 2021.
3. TensorFlow, “Keras: The Python deep learning API,”
   https://www.tensorflow.org/guide/keras.
4. Streamlit, “Streamlit documentation,” https://docs.streamlit.io/.
5. scikit-learn, “Metrics and scoring,”
   https://scikit-learn.org/stable/modules/model_evaluation.html.

## Appendix: execution commands

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
streamlit run app.py
python -m unittest discover -s tests -v
```
