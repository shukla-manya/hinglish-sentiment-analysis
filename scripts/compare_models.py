"""Compare the three saved Hinglish sentiment models.

    python3 scripts/compare_models.py

Reads the training reports. It does not train and does not score the test split.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.compare_models import main  # noqa: E402


if __name__ == "__main__":
    sys.exit(main())
