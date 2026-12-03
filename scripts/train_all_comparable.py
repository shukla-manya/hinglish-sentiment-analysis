"""Finish XLM-RoBERTa if needed, then fine-tune MuRIL and mBERT.

    python3 scripts/train_all_comparable.py

Each model runs in its own process so the GPU memory from one run is released
before the next. The comparison is written only after all three reports exist.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "train_xlmr.py",
    "train_muril.py",
    "train_mbert.py",
    "compare_models.py",
)


def main() -> int:
    for name in SCRIPTS:
        print(f"\n=== {name} ===", flush=True)
        completed = subprocess.run(
            [sys.executable, "-u", str(ROOT / "scripts" / name)],
            cwd=ROOT,
            check=False,
        )
        if completed.returncode != 0:
            print(f"{name} failed with exit code {completed.returncode}.", flush=True)
            return completed.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
