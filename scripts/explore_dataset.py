"""Create EDA charts for the combined Hinglish sentiment CSV.

The original file is only read:

    python3 scripts/explore_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.explore import explore_dataset  # noqa: E402


def main() -> int:
    summary = explore_dataset()
    print("Rows:", summary["rows"])
    print("Sentiment counts:", summary["sentiment_counts"])
    print("Sentiment percent:", summary["sentiment_percent"])
    print("Largest/smallest class ratio:", summary["imbalance_ratio_largest_to_smallest"])
    print("Mean words:", summary["word_count"]["overall_mean"], "median:", summary["word_count"]["overall_median"])
    print("Code-mixing overall:", summary["code_mixing"]["overall_counts"])
    print("Emoji sentences:", summary["emoji"]["sentences_with_unicode_emoji"])
    print("Slang sentences:", summary["slang"]["sentences_with_slang"])
    print("Original CSV unchanged:", summary["original_csv_unchanged"])
    print("Summary:", summary["summary_path"])
    print("Figures:")
    for path in summary["figures"]:
        print(" ", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
