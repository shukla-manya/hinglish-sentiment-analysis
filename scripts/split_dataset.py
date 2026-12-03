"""Split the cleaned Hinglish CSV into train, validation, and test.

    python3 scripts/split_dataset.py

The test CSV is written and then left alone. This command does not train.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.split_data import split_dataset  # noqa: E402


def main() -> int:
    report = split_dataset()
    print("Rows read:", report["rows_read"])
    print("Equivalent copies kept in the same split:", report["equivalent_rows_kept_together"])
    print("Groups held out because equivalent text had different labels:", report["conflicting_groups_held_out"])
    print("Rows held out with those groups:", report["conflicting_rows_held_out"])
    print("Source unchanged:", report["source_unchanged"])
    print("Test used for training or tuning:", report["test_used_for_training_or_tuning"])
    print()
    for split_name in ("train", "validation", "test"):
        info = report["distributions"][split_name]
        print(f"{split_name}: {info['rows']} rows ({report['row_fractions'][split_name]:.1%})")
        print("  counts:", info["counts"])
        print("  percent:", info["percent"])
        print("  file:", report["files"][split_name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
