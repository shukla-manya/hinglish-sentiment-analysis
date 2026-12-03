"""Fine-tune google-bert/bert-base-multilingual-cased on the Hinglish splits.

    python3 scripts/train_mbert.py

Uses mBERT's own tokenizer and the same splits and training settings as
scripts/train_xlmr.py. The test CSV is loaded and not scored.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.train_classifier import main_for  # noqa: E402


if __name__ == "__main__":
    sys.exit(main_for("mbert"))
