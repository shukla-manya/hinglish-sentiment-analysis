"""Environment checks for setup. These functions do not train a model."""

from __future__ import annotations

import sys
from pathlib import Path

# Import name used by Python, then the name used by pip.
REQUIRED_LIBRARIES = (
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("datasets", "datasets"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("nltk", "nltk"),
)


def python_summary() -> str:
    """Return the running Python version and the program path."""
    return f"{sys.version.split()[0]} ({sys.executable})"


def missing_libraries() -> list[str]:
    """Return pip package names that cannot be imported."""
    missing = []
    for module_name, pip_name in REQUIRED_LIBRARIES:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(pip_name)
    return missing


def library_versions() -> dict[str, str]:
    """Return the installed version of every required library."""
    versions = {}
    for module_name, pip_name in REQUIRED_LIBRARIES:
        module = __import__(module_name)
        versions[pip_name] = getattr(module, "__version__", "installed")
    return versions


def select_device() -> tuple[object, str]:
    """Pick a GPU when one exists, otherwise the CPU.

    Google Colab with a GPU runtime reports CUDA. A Mac reports MPS.
    A machine with neither reports CPU.
    """
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return torch.device("cuda"), f"NVIDIA GPU via CUDA: {name} ({memory_gb:.1f} GB)"

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps"), "Apple GPU via MPS"

    return torch.device("cpu"), "CPU"


def running_in_colab() -> bool:
    """Return True when this code is running inside Google Colab."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def create_project_directories(root: Path) -> list[Path]:
    """Create the project folders and return their paths."""
    from hinglish_sentiment.config import FOLDER_NAMES

    created = []
    for name in FOLDER_NAMES:
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        created.append(path)
    return created
