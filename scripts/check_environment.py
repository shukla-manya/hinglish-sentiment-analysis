"""Check Python, libraries, and the compute device.

Run from the project folder:

    python3 scripts/check_environment.py

This script installs nothing and trains nothing. In Google Colab, use
notebooks/01_environment_setup.ipynb so the install cells can run there.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hinglish_sentiment.config import (  # noqa: E402
    CANDIDATE_DATASET_NAME,
    CANDIDATE_MODEL_NAME,
    LABEL2ID,
    PROJECT_NAME,
)
from hinglish_sentiment.environment import (  # noqa: E402
    create_project_directories,
    library_versions,
    missing_libraries,
    python_summary,
    running_in_colab,
    select_device,
)


def main() -> int:
    print(PROJECT_NAME)
    print("Python:", python_summary())
    print("Running in Google Colab:", "yes" if running_in_colab() else "no")
    print("Label numbers:", LABEL2ID)
    print("Candidate dataset for a later step:", CANDIDATE_DATASET_NAME)
    print("Candidate model for a later step:", CANDIDATE_MODEL_NAME)

    missing = missing_libraries()
    if missing:
        print()
        print("These libraries still need to be installed:")
        for name in missing:
            print(f"  - {name}")
        print()
        print("This report is expected before installation.")
        print("Open notebooks/01_environment_setup.ipynb in Google Colab and run all cells.")
        print("To install the same libraries on this computer:")
        print("  python3 -m pip install -r requirements.txt")
        return 1

    print()
    print("Installed libraries:")
    for name, version in library_versions().items():
        print(f"  {name}: {version}")

    device, detail = select_device()
    print()
    print("Selected device:", device)
    print("Device detail:", detail)

    print()
    print("Project folders:")
    for path in create_project_directories(ROOT):
        print(f"  {path}")

    print()
    print("Setup check finished. No model was trained.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
