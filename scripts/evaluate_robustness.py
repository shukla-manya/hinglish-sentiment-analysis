"""Score spelling, slang, and informal rewrites.

    python3 scripts/evaluate_robustness.py --check-only
    python3 scripts/evaluate_robustness.py

--check-only confirms the word lists and counts test-set hits. It does not
load a model and does not write a score. The full command scores every saved
model and omits a model that has no saved weights.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.robustness import evaluate_robustness, print_coverage, print_report, verify_probes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        print_coverage(verify_probes())
        return 0
    print_report(evaluate_robustness())
    return 0


if __name__ == "__main__":
    sys.exit(main())
