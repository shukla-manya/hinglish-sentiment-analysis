"""Download licensed Hinglish datasets, standardize their labels, and save one CSV.

Run from any directory:

    python3 scripts/collect_datasets.py

The command reads published labels only. It does not train a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.collect import collect_datasets  # noqa: E402


def main() -> int:
    report = collect_datasets()
    print("Combined Hinglish sentiment table")
    print("Rows saved:", report["rows_saved"])
    print("Sentiment counts:", report["sentiment_counts"])
    print("Empty text removed:", report["empty_text_removed"])
    print("Missing sentiment removed:", report["missing_sentiment_removed"])
    print("Unrecognized sentiment removed:", report["unknown_sentiment_removed"])
    print("Duplicate rows removed:", report["duplicate_rows_removed"])
    print("Texts removed because their labels disagreed:", report["conflicting_texts_removed"])
    print()
    print("Rows kept by source and split:")
    print(json.dumps(report["counts_by_source_and_split"], indent=2))
    print()
    print("Saved files:")
    for name, path in report["files"].items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
