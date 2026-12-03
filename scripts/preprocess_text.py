"""Lightly clean Hinglish text for a later transformer classifier.

    python3 scripts/preprocess_text.py

The source CSV is only read. Cleaned rows are written to a new file.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.preprocess import preprocess_dataset  # noqa: E402


def main() -> int:
    report = preprocess_dataset()
    print("Rows read:", report["rows_read"])
    print("Missing text removed:", report["missing_text_removed"])
    print("Empty after cleaning removed:", report["empty_after_cleaning_removed"])
    print("Rows that contained a URL:", report["rows_with_url"])
    print("Rows that contained an HTML tag:", report["rows_with_html_tag"])
    print("Exact duplicate rows removed:", report["exact_duplicate_rows_removed"])
    print("Texts removed because labels disagreed:", report["conflicting_texts_removed"])
    print("Rows saved:", report["rows_saved"])
    print("Sentiment counts:", report["sentiment_counts"])
    print("Source unchanged:", report["source_unchanged"])
    print("Saved:", report["output_csv"])
    print()
    print("Before and after:")
    for example in report["examples"]:
        print(f"[{example['sentiment']} {example['source_id']}]")
        print("  before:", example["before"])
        print("  after: ", example["after"])
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
