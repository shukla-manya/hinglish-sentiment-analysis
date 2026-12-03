"""Build paired rewrites from the untouched test split.

    python3 scripts/build_robustness_set.py

Writes data/robustness/robustness_test_pairs.csv with verification_status
pending. Scoring refuses those rows until a reviewer marks them pass or fail.
This command does not train.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.robustness_verified import propose_pairs, print_proposal, write_candidates  # noqa: E402


def main() -> int:
    frame = propose_pairs()
    write_candidates(frame)
    print_proposal(frame)
    return 0


if __name__ == "__main__":
    sys.exit(main())
