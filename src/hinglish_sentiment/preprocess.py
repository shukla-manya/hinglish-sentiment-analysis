"""Light cleaning for Hinglish text before a transformer classifier.

The cleaner removes broken web addresses, a few real HTML tags, control
characters, and repeated spaces. It keeps emoji, punctuation, negation words,
and Romanized Hindi. It does not translate and it does not delete stopwords.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CSV = PROJECT_ROOT / "data" / "processed" / "hinglish_sentiment.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "hinglish_sentiment_preprocessed.csv"
EXAMPLES_CSV = PROJECT_ROOT / "data" / "processed" / "preprocess_examples.csv"
CONFLICTS_CSV = PROJECT_ROOT / "data" / "processed" / "hinglish_preprocess_conflicts.csv"
REPORT_JSON = PROJECT_ROOT / "data" / "processed" / "preprocess_report.json"

SOURCE_PRIORITY = {
    "semeval2020_task9_hinglish": 0,
    "hinglish_youtube_comments": 1,
    "mendeley_hinglish_wtp7htm3ss": 2,
}
SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2, "all": 3}

# Only tags that are markup. "< Ash >" and similar names are left untouched.
HTML_TAG_RE = re.compile(
    r"<\s*/?\s*(?:br|p|div|span|b|i|em|strong|u|ul|ol|li|img|table|tr|td|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)
ELLIPSIS = r"(?:\u2026|\.\.\.|â€¦)"
URL_RE = re.compile(
    rf"""(?ix)
    (?:https?://|www\.)[^\s<>]+
    |
    https?\s+//\s+
    (?:
        youtu\s*\.\s*be(?:\s*/\s*[A-Za-z0-9_-]+)?
        |
        you(?:tu)?\s*{ELLIPSIS}
        |
        (?:tco|tc|t\s+co|t\s*\.\s*co|t\s*\.\s*c|t\s+c|t)(?![A-Za-z])
        (?:\s*/\s*[A-Za-z0-9_-]+)?
        (?:\s*/)?
        (?:\s*{ELLIPSIS})?
    )
    |
    (?<![A-Za-z@])https?\s*(?:{ELLIPSIS}|//\s*{ELLIPSIS}|/\s*{ELLIPSIS})
    |
    (?<![A-Za-z@])https?\s*:\s*(?:europa|commerce|www)\b(?:\s+\S+){{0,16}}
    """
)
WHITESPACE_RE = re.compile(r"\s+")
EMOJI_OR_JOINER = {"\u200d", "\ufe0f"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _keep_character(character: str) -> bool:
    """Drop control and invisible characters. Keep emoji joiners and punctuation."""
    if character in EMOJI_OR_JOINER:
        return True
    category = unicodedata.category(character)
    return not category.startswith("C")


def clean_hinglish(text: object) -> str:
    """Return lightly cleaned text. An empty string means the sentence should be dropped."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = html.unescape(str(text))
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = "".join(character for character in cleaned if _keep_character(character))
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def _check_cleaner() -> None:
    """Fail before any file is written if the cleaner damages text it must keep."""
    kept = clean_hinglish("Yeh movie bahut acchi nahi thi!!! 😂🇮🇳 Don't go.")
    for piece in ("nahi", "Don't", "!!!", "😂", "🇮🇳", "acchi", "movie"):
        if piece not in kept:
            raise RuntimeError(f"The cleaner removed {piece!r} from {kept!r}.")
    samples = {
        "hello https // tco / Tz2jjBpqh0": "hello",
        "hello https // t co / zaJH5eadxm": "hello",
        "hello https // t . co / sdsexkeqq3": "hello",
        "hello https // t . co / vm0qSN9hbX sis": "hello sis",
        "hello https // t c …": "hello",
        "hello https // t . co /…": "hello",
        "Yadavhttps // youtu . be / hTpid2R6zQE Ye hai": "Yadav Ye hai",
        "nahi hunda . http …": "nahi hunda .",
        "Alerts - https â€¦": "Alerts -",
        "mitron https //…": "mitron",
        "source http : commerce orissa gov": "source",
        "@ http _ Suleman Hanji": "@ http _ Suleman Hanji",
        "pac < br > second nahi": "pac second nahi",
        "< Ash > friend": "< Ash > friend",
        "line\t\n  break   hai": "line break hai",
    }
    for raw, expected in samples.items():
        actual = clean_hinglish(raw)
        if actual != expected:
            raise RuntimeError(f"Expected {expected!r}, got {actual!r}, from {raw!r}.")


def preprocess_dataset(source: Path = SOURCE_CSV) -> dict:
    """Clean the combined CSV and write a new file. The source file is not edited."""
    _check_cleaner()
    if not source.exists():
        raise FileNotFoundError(f"Missing {source}. Run scripts/collect_datasets.py first.")
    before_hash = file_sha256(source)
    frame = pd.read_csv(source)
    expected = ["text", "sentiment", "source", "split", "source_id", "license"]
    if list(frame.columns) != expected:
        raise RuntimeError(f"Unexpected columns: {list(frame.columns)}")

    original_rows = int(len(frame))
    missing_text = int(frame["text"].isna().sum())
    frame["text_before"] = frame["text"].fillna("").astype(str)
    frame["text"] = frame["text_before"].map(clean_hinglish)
    empty_after = frame["text"].eq("")
    removed_empty = int(empty_after.sum())
    kept = frame.loc[~empty_after].copy()

    kept["source_rank"] = kept["source"].map(SOURCE_PRIORITY).fillna(len(SOURCE_PRIORITY))
    kept["split_rank"] = kept["split"].map(SPLIT_PRIORITY).fillna(len(SPLIT_PRIORITY))
    kept = kept.sort_values(["text", "source_rank", "split_rank", "source_id"], kind="mergesort")
    sentiment_counts = kept.groupby("text")["sentiment"].nunique()
    conflict_texts = set(sentiment_counts[sentiment_counts.gt(1)].index)
    conflict_rows = kept.loc[kept["text"].isin(conflict_texts)].copy()
    clean_pool = kept.loc[~kept["text"].isin(conflict_texts)].copy()
    duplicate_rows = int(clean_pool.duplicated("text").sum())
    clean = clean_pool.drop_duplicates("text", keep="first")

    output = clean[["text", "sentiment", "source", "split", "source_id", "license"]].reset_index(drop=True)
    output_dir = OUTPUT_CSV.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_CSV, index=False)

    if conflict_rows.empty:
        if CONFLICTS_CSV.exists():
            CONFLICTS_CSV.unlink()
    else:
        conflict_rows[["text", "sentiment", "source", "split", "source_id", "text_before"]].to_csv(
            CONFLICTS_CSV, index=False
        )

    examples = _select_examples(clean)
    examples.to_csv(EXAMPLES_CSV, index=False)

    after_hash = file_sha256(source)
    if before_hash != after_hash:
        raise RuntimeError("The source CSV changed during preprocessing.")
    url_rows = int(frame["text_before"].map(lambda value: URL_RE.search(value) is not None).sum())
    html_rows = int(frame["text_before"].map(lambda value: HTML_TAG_RE.search(value) is not None).sum())
    report = {
        "source_csv": str(source),
        "source_sha256": before_hash,
        "source_unchanged": True,
        "output_csv": str(OUTPUT_CSV),
        "rows_read": original_rows,
        "missing_text_removed": missing_text,
        "empty_after_cleaning_removed": removed_empty,
        "rows_with_url": url_rows,
        "rows_with_html_tag": html_rows,
        "exact_duplicate_rows_removed": duplicate_rows,
        "conflicting_texts_removed": int(conflict_texts.__len__()),
        "rows_saved": int(len(output)),
        "sentiment_counts": output["sentiment"].value_counts().astype(int).to_dict(),
        "examples_csv": str(EXAMPLES_CSV),
        "conflicts_csv": str(CONFLICTS_CSV) if conflict_texts else None,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["examples"] = examples.to_dict(orient="records")
    return report


def _select_examples(clean: pd.DataFrame) -> pd.DataFrame:
    """Pick real rows that show what the cleaner changes and what it keeps."""
    changed = clean.loc[clean["text"].ne(clean["text_before"])].copy()
    chosen_indexes: list[int] = []

    def take(mask: pd.Series) -> None:
        matches = changed.loc[mask & ~changed.index.isin(chosen_indexes)]
        if not matches.empty:
            chosen_indexes.append(int(matches.index[0]))

    before = changed["text_before"]
    take(before.str.contains(r"https?\s+//", regex=True))
    take(before.str.contains(r"<\s*br\s*>", case=False, regex=True))
    take(before.str.contains("😂") & before.str.contains(r"\bnahi\b", case=False, regex=True))
    take(before.str.contains("!!!") | before.str.contains(r"n't", case=False, regex=True))
    take(before.str.contains(r"\s{2,}", regex=True))
    if len(chosen_indexes) < 4:
        for index in changed.index:
            if int(index) not in chosen_indexes:
                chosen_indexes.append(int(index))
            if len(chosen_indexes) >= 5:
                break
    examples = clean.loc[chosen_indexes, ["source_id", "sentiment", "text_before", "text"]].copy()
    return examples.rename(columns={"text_before": "before", "text": "after"})
