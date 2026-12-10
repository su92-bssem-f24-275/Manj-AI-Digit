"""Build an 18-slide PowerPoint using the current project artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentation" / "AI_Handwritten_Digit_Recognition.pptx"
METRICS = ROOT / "results" / "metrics.json"
RESULTS = ROOT / "results"

NAVY = RGBColor(17, 24, 39)
BLUE = RGBColor(37, 99, 235)
PALE = RGBColor(239, 246, 255)
INK = RGBColor(31, 41, 55)
WHITE = RGBColor(255, 255, 255)
MUTED = RGBColor(100, 116, 139)


def add_background(slide, color=PALE) -> None:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def add_text(slide, text, x, y, width, height, size=22, color=INK, bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(0.08)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.04)
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return box


def add_base_slide(prs, title, section="AI DIGIT RECOGNITION"):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide)
    add_text(slide, section.upper(), 0.65, 0.28, 8.5, 0.35, 10, BLUE, True)
    add_text(slide, title, 0.65, 0.76, 12.0, 0.7, 28, NAVY, True)
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.52), Inches(1.1), Inches(0.06)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()
    add_text(slide, f"{len(prs.slides):02d}", 12.35, 7.05, 0.45, 0.25, 10, MUTED)
    return slide


def add_bullets(slide, bullets, x=0.9, y=1.95, width=11.4, height=4.8, size=22):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(0.16)
    frame.vertical_anchor = MSO_ANCHOR.TOP
    for index, text in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"- {text}"
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = INK
        paragraph.space_after = Pt(16)
    return box


def add_combined_results_slide(prs):
    slide = add_base_slide(prs, "Accuracy and Confusion Matrix")
    artifacts = (
        ("accuracy.png", 0.75, "Training accuracy plot"),
        ("confusion_matrix.png", 6.8, "Confusion matrix"),
    )
    for image_name, x, label in artifacts:
        image_path = RESULTS / image_name
        if image_path.is_file():
            slide.shapes.add_picture(
                str(image_path), Inches(x), Inches(1.9), width=Inches(5.75)
            )
        else:
            add_text(slide, f"{label}\n\nRun python train.py to generate this actual result.", x, 2.4, 5.7, 1.8, 18, MUTED)
    return slide


def main() -> None:
    metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else None
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, NAVY)
    add_text(slide, "BS SOFTWARE ENGINEERING · SEMESTER 5", 0.85, 0.8, 10.8, 0.4, 13, RGBColor(147, 197, 253), True)
    add_text(slide, "AI-Based Handwritten\nDigit Recognition", 0.85, 1.65, 11.5, 2.0, 34, WHITE, True)
    add_text(slide, "Using Deep Learning and Convolutional Neural Networks", 0.9, 4.1, 10.8, 0.8, 21, RGBColor(203, 213, 225))
    add_text(slide, "[Student Name]  ·  [Supervisor]  ·  [Institution]", 0.9, 6.35, 11.0, 0.5, 14, WHITE)

    slides = [
        ("Introduction", ["Recognize one handwritten digit (0–9) from a drawing or uploaded image.", "Use a CNN trained on the MNIST dataset.", "Show model probabilities, evaluation, and locally stored history."]),
        ("Problem Statement", ["Manual transcription can be slow and error-prone.", "Writing varies in size, slant, and stroke thickness.", "The system must preprocess inputs consistently and report actual model output."]),
        ("Project Objectives", ["Load and normalize MNIST.", "Train and evaluate a CNN on a held-out test split.", "Build an interactive local dashboard with prediction history and CSV export."]),
        ("Existing System", ["Manual digit entry requires a person to interpret every image.", "Rule-based image processing can be fragile across writing styles.", "This project learns image features from labeled examples."]),
        ("Proposed System", ["One-digit canvas and upload workflows.", "Shared grayscale, crop, resize, center, and normalization pipeline.", "TensorFlow inference, SQLite history, and actual test metrics."]),
        ("Technologies Used", ["Python 3.11 · TensorFlow/Keras · NumPy · Pillow", "Streamlit · Streamlit Drawable Canvas · Pandas · SQLite", "scikit-learn · Matplotlib · Seaborn · unittest"]),
        ("MNIST Dataset", ["Grayscale images, 28 × 28 pixels, ten classes.", "The conventional split contains 60,000 train and 10,000 test images.", "Loaded split counts and class distribution are recorded/displayed by the app."]),
        ("CNN Architecture", ["Input: 28 × 28 × 1 grayscale image.", "Conv2D(32) → MaxPool → Conv2D(64) → MaxPool.", "Flatten → Dense(128, ReLU) → Dropout(0.3) → Softmax(10)."]),
        ("System Workflow", ["Load and normalize training data.", "Train with validation monitoring and early stopping.", "Evaluate held-out test data; save metrics, plots, and model.", "Preprocess user input, infer, display probabilities, and persist the event."]),
        ("Implementation Screenshots", ["Capture screenshots from the locally running application.", "Suggested: dashboard, drawing and prediction, performance, and history pages.", "No screenshots are embedded unless real image files are supplied."]),
        ("Model Training Results", [
            f"Test accuracy: {float(metrics['test_accuracy']):.2%}" if metrics else "Test accuracy: pending an actual training run.",
            f"Test loss: {float(metrics['test_loss']):.4f}" if metrics else "Test loss: pending an actual training run.",
            f"Test examples evaluated: {int(metrics['test_images']):,}" if metrics else "No experimental result has been generated yet.",
            "Values are read from results/metrics.json." if metrics else "Run python train.py; do not present pending values as results.",
        ]),
        ("Accuracy and Confusion Matrix", ["The chart uses the recorded training/validation history.", "The confusion matrix uses predictions on the held-out MNIST test split.", "A chart is embedded only if the corresponding generated file exists."]),
        ("Live Application Demonstration", ["Open the project terminal and run streamlit run app.py.", "Draw or upload one digit, then select Predict digit.", "Review the predicted class, confidence, probability chart, and history entry."]),
        ("Conclusion", ["Implemented a modular end-to-end digit recognition application.", "Connected training, inference, evaluation, web UI, and persistent history.", "All reported scores depend on a real model run."]),
        ("Future Enhancements", ["Segment multiple digits in a single image.", "Expand training examples for diverse handwriting.", "Explore model quantization, accessibility, and secured deployment."]),
        ("References", ["LeCun, Cortes & Burges, MNIST database.", "TensorFlow/Keras documentation.", "Streamlit and scikit-learn documentation.", "See docs/project_report.md for links and report details."]),
    ]
    for title, bullets in slides[:9]:
        add_bullets(add_base_slide(prs, title), bullets)

    add_bullets(add_base_slide(prs, "Implementation Screenshots"), slides[9][1])
    add_bullets(add_base_slide(prs, "Model Training Results"), slides[10][1])
    add_combined_results_slide(prs)
    add_bullets(add_base_slide(prs, "Live Application Demonstration"), slides[12][1])
    add_bullets(add_base_slide(prs, "Conclusion"), slides[13][1])
    add_bullets(add_base_slide(prs, "Future Enhancements"), slides[14][1])
    add_bullets(add_base_slide(prs, "References"), slides[15][1])

    end = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(end, NAVY)
    add_text(end, "THANK YOU", 1.2, 2.2, 11.0, 1.0, 38, WHITE, True)
    add_text(end, "Questions & Discussion", 1.25, 3.55, 10.5, 0.7, 23, RGBColor(191, 219, 254))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(f"Presentation saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
