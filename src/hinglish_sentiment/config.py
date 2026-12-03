"""Names and folders for the Hinglish sentiment project.

Nothing in this file downloads data or trains a model.
"""

from pathlib import Path

PROJECT_NAME = "hinglish-sentiment-analysis"

# The three classes the future model will predict.
# The order is fixed so a label number always means the same class.
LABELS = ("negative", "neutral", "positive")
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}

# MuRIL base, pretrained on Indian languages including Roman-script Hindi.
# Fine-tuned by scripts/train_muril.py.
MURIL_MODEL_NAME = "google/muril-base-cased"
CANDIDATE_MODEL_NAME = MURIL_MODEL_NAME

# Multilingual BERT, cased WordPiece. Fine-tuned by scripts/train_mbert.py.
MBERT_MODEL_NAME = "google-bert/bert-base-multilingual-cased"

# XLM-RoBERTa base. Fine-tuned by scripts/train_xlmr.py.
XLM_ROBERTA_MODEL_NAME = "FacebookAI/xlm-roberta-base"

# One of the Hinglish datasets collected by scripts/collect_datasets.py.
CANDIDATE_DATASET_NAME = "shae2977/hinglish-youtube-sentiments-dataset"

# Local project folders. In Colab these are created under Google Drive instead.
DATA_DIR = Path("data")
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"

# Permanent Colab location after Google Drive is mounted.
COLAB_PROJECT_DIR = Path("/content/drive/MyDrive") / PROJECT_NAME

FOLDER_NAMES = (
    "data/raw",
    "data/processed",
    "models",
    "outputs/figures",
    "notebooks",
)
