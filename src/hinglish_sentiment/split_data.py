"""Split the cleaned Hinglish CSV into train, validation, and test.

Equivalent sentences stay in one split. The test split is only written to disk.
This module does not train a model or choose any training setting from the test rows.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CSV = PROJECT_ROOT / "data" / "processed" / "hinglish_sentiment_preprocessed.csv"
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
REPORT_JSON = SPLIT_DIR / "split_report.json"

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_STATE = 42
SENTIMENT_ORDER = ("negative", "neutral", "positive")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def equivalence_key(text: object) -> str:
    """Key for sentences that are the same aside from case, emoji, and punctuation.

    Letters and numbers stay, so Romanized Hindi stays part of the identity.
    No words are translated or replaced. The saved sentence text is not changed.
    """
    compacted = []
    for character in str(text).casefold():
        category = unicodedata.category(character)
        if category.startswith("L") or category.startswith("N"):
            compacted.append(character)
        else:
            compacted.append(" ")
    return re.sub(r"\s+", " ", "".join(compacted)).strip()


def _distribution(frame: pd.DataFrame) -> dict:
    counts = frame["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
    total = int(len(frame))
    return {
        "rows": total,
        "counts": {label: int(counts[label]) for label in SENTIMENT_ORDER},
        "percent": {
            label: round(100 * int(counts[label]) / total, 2) if total else 0.0
            for label in SENTIMENT_ORDER
        },
    }


def split_dataset(source: Path = SOURCE_CSV) -> dict:
    """Write three CSVs. The cleaned source file is not edited."""
    if not source.exists():
        raise FileNotFoundError(f"Missing {source}. Run scripts/preprocess_text.py first.")
    before_hash = file_sha256(source)
    frame = pd.read_csv(source)
    expected = ["text", "sentiment", "source", "split", "source_id", "license"]
    if list(frame.columns) != expected:
        raise RuntimeError(f"Unexpected columns: {list(frame.columns)}")
    unknown = sorted(set(frame["sentiment"]) - set(SENTIMENT_ORDER))
    if unknown:
        raise RuntimeError(f"Unexpected sentiment labels: {unknown}")

    frame = frame.rename(columns={"split": "source_split"})
    frame["equivalence_key"] = frame["text"].map(equivalence_key)
    if frame["equivalence_key"].eq("").any():
        raise RuntimeError("A sentence has no letters or numbers left in its equivalence key.")

    label_count = frame.groupby("equivalence_key")["sentiment"].nunique()
    conflict_keys = set(label_count[label_count.gt(1)].index)
    conflicts = frame.loc[frame["equivalence_key"].isin(conflict_keys)].copy()
    usable = frame.loc[~frame["equivalence_key"].isin(conflict_keys)].copy()

    groups = (
        usable.groupby("equivalence_key", as_index=False)
        .agg(sentiment=("sentiment", "first"), rows=("text", "size"))
    )
    if groups["sentiment"].nunique() < 2:
        raise RuntimeError("Stratified splitting needs more than one sentiment.")

    train_groups, held_out_groups = train_test_split(
        groups,
        test_size=VALIDATION_FRACTION + TEST_FRACTION,
        random_state=RANDOM_STATE,
        stratify=groups["sentiment"],
    )
    validation_groups, test_groups = train_test_split(
        held_out_groups,
        test_size=TEST_FRACTION / (VALIDATION_FRACTION + TEST_FRACTION),
        random_state=RANDOM_STATE,
        stratify=held_out_groups["sentiment"],
    )

    split_by_key = {}
    split_by_key.update(dict.fromkeys(train_groups["equivalence_key"], "train"))
    split_by_key.update(dict.fromkeys(validation_groups["equivalence_key"], "validation"))
    split_by_key.update(dict.fromkeys(test_groups["equivalence_key"], "test"))
    usable["split"] = usable["equivalence_key"].map(split_by_key)
    if usable["split"].isna().any():
        raise RuntimeError("Some usable sentences were not assigned to a split.")

    leaked = (
        usable.groupby("equivalence_key")["split"].nunique().gt(1).sum()
    )
    if int(leaked) != 0:
        raise RuntimeError("An equivalence group crossed splits.")

    columns = ["text", "sentiment", "source", "source_split", "source_id", "license"]
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    distributions = {}
    for split_name in ("train", "validation", "test"):
        part = usable.loc[usable["split"].eq(split_name), columns].reset_index(drop=True)
        path = SPLIT_DIR / f"{split_name}.csv"
        part.to_csv(path, index=False)
        paths[split_name] = str(path)
        distributions[split_name] = _distribution(part)

    if conflicts.empty:
        conflict_path = None
    else:
        conflict_path = SPLIT_DIR / "equivalent_label_conflicts.csv"
        conflicts[columns].to_csv(conflict_path, index=False)

    after_hash = file_sha256(source)
    if before_hash != after_hash:
        raise RuntimeError("The processed source CSV changed during the split.")

    report = {
        "source_csv": str(source),
        "source_sha256": before_hash,
        "source_unchanged": True,
        "random_state": RANDOM_STATE,
        "target_fractions": {
            "train": TRAIN_FRACTION,
            "validation": VALIDATION_FRACTION,
            "test": TEST_FRACTION,
        },
        "equivalence": (
            "Sentences that match after case-folding and removal of emoji and punctuation "
            "share one split. The saved text still contains emoji and punctuation. "
            "No augmented copies were present in the processed CSV."
        ),
        "rows_read": int(len(frame)),
        "equivalence_groups": int(frame["equivalence_key"].nunique()),
        "groups_with_equivalent_copies": int(usable.groupby("equivalence_key").size().gt(1).sum()),
        "equivalent_rows_kept_together": int(usable.duplicated("equivalence_key").sum()),
        "conflicting_groups_held_out": int(len(conflict_keys)),
        "conflicting_rows_held_out": int(len(conflicts)),
        "conflicts_csv": str(conflict_path) if conflict_path else None,
        "files": paths,
        "distributions": distributions,
        "row_fractions": {
            name: round(info["rows"] / len(usable), 4) for name, info in distributions.items()
        },
        "test_used_for_training_or_tuning": False,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
