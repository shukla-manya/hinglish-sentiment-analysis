"""Fine-tune FacebookAI/xlm-roberta-base on the Hinglish splits.

    python3 scripts/train_xlmr.py

The test CSV is loaded and not scored. Validation loss chooses the saved epoch.
An unfinished checkpoint in models/xlm-roberta-hinglish is continued.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.train_classifier import main_for  # noqa: E402


if __name__ == "__main__":
    sys.exit(main_for("xlmr"))
