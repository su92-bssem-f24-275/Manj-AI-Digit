"""Project paths and training defaults."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
ASSETS_DIR = ROOT_DIR / "assets"
DATABASE_PATH = DATA_DIR / "predictions.sqlite3"
MODEL_PATH = MODEL_DIR / "handwritten_digit_model.keras"
METRICS_PATH = RESULTS_DIR / "metrics.json"

IMAGE_SIZE = 28
NUM_CLASSES = 10
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 128
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42

for directory in (MODEL_DIR, DATA_DIR, RESULTS_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
