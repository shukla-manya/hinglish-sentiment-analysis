"""Score the saved models on the untouched test split.

    python3 scripts/evaluate_test.py

Reads test.csv only. Each model uses the tokenizer saved in its own folder.
The command stops if any of the three saved models or training reports is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.evaluate_test import evaluate_test, print_summary  # noqa: E402


def main() -> int:
    summary = evaluate_test()
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
