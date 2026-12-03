"""Score the reviewed robustness pairs. This command does not train.

    python3 scripts/evaluate_verified_robustness.py

It scores a model only when that model's saved weights and held-out training
report exist. It names a most robust model only when all three models are scored.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.robustness_verified import evaluate_verified  # noqa: E402


def main() -> int:
    report = evaluate_verified()
    print("Passed pairs:", report["verification"]["passed"])
    print("Failed review:", report["verification"]["failed"])
    print("Trained on transformed sentences:", report["trained_on_transformed_sentences"])
    for model in report["models"]:
        print(model["display_name"])
        print(f"  Clean accuracy {model['clean_accuracy']:.4f}  noisy accuracy {model['noisy_accuracy']:.4f}")
        print(f"  Clean macro F1 {model['clean_macro_f1']:.4f}  noisy macro F1 {model['noisy_macro_f1']:.4f}")
        print(f"  Accuracy drop {model['accuracy_drop']:.4f}  macro F1 drop {model['macro_f1_drop']:.4f}")
    print("Most robust by macro F1 drop:", report["most_robust_by_macro_f1_drop"])
    print("Report:", report["paths"]["report_json"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
