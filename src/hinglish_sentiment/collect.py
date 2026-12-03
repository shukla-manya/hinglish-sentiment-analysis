"""Download licensed Hinglish sentiment datasets and combine their published labels.

This module never assigns a sentiment that was not already in the source file.
A row whose label is missing, unrecognized, or contradicted by another copy of
the same text is left out of the combined CSV and recorded in the report.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from hinglish_sentiment.config import LABELS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

SENTIMENT_BY_TEXT = {label: label for label in LABELS}

SENTIMIX_PAGE = "https://zenodo.org/records/3974927"
SENTIMIX_DOI = "10.5281/zenodo.3974927"
SENTIMIX_ZIP_URL = (
    "https://zenodo.org/api/records/3974927/files/"
    "Semeval_2020_task9_data.zip/content"
)
SENTIMIX_MD5 = "4d93553c213b3a966b6d55b7a7c03be7"
SENTIMIX_DIR = RAW_ROOT / "sentimix"
SENTIMIX_HINGLISH = SENTIMIX_DIR / "Semeval_2020_task9_data" / "Hinglish"

YOUTUBE_DATASET_ID = "shae2977/hinglish-youtube-sentiments-dataset"
YOUTUBE_REVISION = "84abda5e30d082a66c251fc46513cb89ce866cbb"
YOUTUBE_PAGE = f"https://huggingface.co/datasets/{YOUTUBE_DATASET_ID}"

MENDELEY_PAGE = "https://data.mendeley.com/datasets/wtp7htm3ss/1"
MENDELEY_DOI = "10.17632/wtp7htm3ss.1"
MENDELEY_FILE_URL = (
    "https://data.mendeley.com/public-files/datasets/wtp7htm3ss/files/"
    "dafb5ce5-3c10-4a6b-8881-5d65312cfd80/file_downloaded"
)
MENDELEY_SHA256 = "42c6212486ab532e97ce2dd0ade94acbe6d102cf787a2936c093c82e61cb5f53"
MENDELEY_PATH = RAW_ROOT / "mendeley" / "Hinglish.csv"
MENDELEY_LABEL_CODE = {"negative": 0, "neutral": 1, "positive": 2}

COMBINED_CSV = PROCESSED_ROOT / "hinglish_sentiment.csv"
CONFLICTS_CSV = PROCESSED_ROOT / "hinglish_sentiment_conflicts.csv"
REPORT_JSON = PROCESSED_ROOT / "collection_report.json"

# When the same text appears more than once, keep the earlier source.
SOURCE_PRIORITY = (
    "semeval2020_task9_hinglish",
    "hinglish_youtube_comments",
    "mendeley_hinglish_wtp7htm3ss",
)


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    urlretrieve(url, temporary)
    temporary.replace(destination)


def standardize_sentiment(value: object) -> str | None:
    """Return negative, neutral, or positive. Return None when the source has no such label."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().lower()
    if text == "" or text == "nan":
        return None
    return SENTIMENT_BY_TEXT.get(text)


def parse_sentimix_conll(path: Path, sentiment_in_meta: bool) -> pd.DataFrame:
    """Read one SentiMix CoNLL file.

    A record starts with a meta line and continues as one token per line:

        meta <tweet id> <sentiment>     # sentiment is absent in the test file
        token <language tag>
        token <language tag>

    A blank line ends the record. The sentence is the tokens joined by spaces,
    which is how the published file separated them.
    """
    records: list[dict[str, object]] = []
    source_id: str | None = None
    raw_sentiment: str | None = None
    tokens: list[str] = []

    def flush() -> None:
        nonlocal source_id, raw_sentiment, tokens
        if source_id is None:
            return
        records.append(
            {
                "source_id": source_id,
                "raw_sentiment": raw_sentiment,
                "text": " ".join(tokens).strip(),
            }
        )
        source_id = None
        raw_sentiment = None
        tokens = []

    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip() == "":
            flush()
            continue
        parts = line.split("\t")
        if parts[0] == "meta":
            flush()
            if len(parts) < 2 or parts[1].strip() == "":
                raise ValueError(f"{path.name}:{line_number} has a meta line without a tweet id")
            source_id = parts[1].strip()
            raw_sentiment = parts[2].strip() if len(parts) >= 3 else None
            if sentiment_in_meta and not raw_sentiment:
                raise ValueError(f"{path.name}:{line_number} has a meta line without a sentiment")
            if not sentiment_in_meta and raw_sentiment is not None:
                raise ValueError(f"{path.name}:{line_number} was expected to be unlabeled")
            continue
        if source_id is None:
            raise ValueError(f"{path.name}:{line_number} has a token before the first meta line")
        tokens.append(parts[0])
    flush()
    return pd.DataFrame.from_records(records)


def load_sentimix() -> pd.DataFrame:
    """Download the Zenodo release when needed, then keep the Hinglish portion only."""
    zip_path = SENTIMIX_DIR / "Semeval_2020_task9_data.zip"
    if not zip_path.exists() or file_hash(zip_path, "md5") != SENTIMIX_MD5:
        download(SENTIMIX_ZIP_URL, zip_path)
    actual_md5 = file_hash(zip_path, "md5")
    if actual_md5 != SENTIMIX_MD5:
        raise RuntimeError(
            "The SentiMix download does not match the Zenodo MD5 "
            f"{SENTIMIX_MD5}. Found {actual_md5}. No rows were created from it."
        )
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(SENTIMIX_DIR)

    frames = []
    split_files = {
        "train": (SENTIMIX_HINGLISH / "Hinglish_train_14k_split_conll.txt", True),
        "validation": (SENTIMIX_HINGLISH / "Hinglish_dev_3k_split_conll.txt", True),
        "test": (SENTIMIX_HINGLISH / "Hinglish_test_unalbelled_conll_updated.txt", False),
    }
    for split, (path, sentiment_in_meta) in split_files.items():
        frame = parse_sentimix_conll(path, sentiment_in_meta=sentiment_in_meta)
        frame["split"] = split
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)

    expected_counts = {"train": 14000, "validation": 3000, "test": 3000}
    actual_counts = combined["split"].value_counts().to_dict()
    if actual_counts != expected_counts:
        raise RuntimeError(
            "The Hinglish CoNLL files did not produce the published 14,000/3,000/3,000 rows. "
            f"Found {actual_counts}."
        )
    if combined.duplicated(["split", "source_id"]).any():
        raise RuntimeError("A SentiMix split repeats a tweet id. Rows were not merged by guesswork.")

    labels = pd.read_csv(SENTIMIX_HINGLISH / "Hinglish_test_labels.txt", dtype=str)
    if list(labels.columns) != ["Uid", "Sentiment"]:
        raise RuntimeError(f"Unexpected SentiMix test-label columns: {list(labels.columns)}")
    if labels["Uid"].duplicated().any():
        raise RuntimeError("SentiMix test labels repeat a tweet id. Labels were not guessed.")
    label_by_id = dict(zip(labels["Uid"].str.strip(), labels["Sentiment"].str.strip(), strict=True))
    test_rows = combined["split"].eq("test")
    missing_ids = [
        source_id for source_id in combined.loc[test_rows, "source_id"] if source_id not in label_by_id
    ]
    if missing_ids:
        raise RuntimeError(
            "Some SentiMix test tweets have no published label. "
            f"Examples: {missing_ids[:10]}. Those labels were not invented."
        )
    combined.loc[test_rows, "raw_sentiment"] = combined.loc[test_rows, "source_id"].map(label_by_id)
    combined["source"] = "semeval2020_task9_hinglish"
    combined["license"] = "CC BY 4.0"
    return combined[["text", "raw_sentiment", "source", "split", "source_id", "license"]]


def load_youtube() -> pd.DataFrame:
    """Load the published Hugging Face table. Its card example uses a different, wrong id."""
    from datasets import load_dataset

    dataset = load_dataset(YOUTUBE_DATASET_ID, revision=YOUTUBE_REVISION)
    if list(dataset.keys()) != ["train"]:
        raise RuntimeError(
            "The YouTube dataset no longer has exactly one published split. "
            f"Found {list(dataset.keys())}. It was not renamed or split automatically."
        )
    frame = dataset["train"].to_pandas()
    if len(frame) != 3190:
        raise RuntimeError(
            "The pinned YouTube revision did not contain 3,190 comments. "
            f"Found {len(frame)}. The table was not padded or trimmed."
        )
    expected = {"video_id", "comment", "likes", "sentiment"}
    if set(frame.columns) != expected:
        raise RuntimeError(f"Unexpected YouTube columns: {list(frame.columns)}")
    frame = frame.rename(columns={"comment": "text", "sentiment": "raw_sentiment"})
    frame["source"] = "hinglish_youtube_comments"
    frame["split"] = "all"
    frame["source_id"] = [
        f"{video_id}:{row_number}" for row_number, video_id in enumerate(frame["video_id"])
    ]
    frame["license"] = "CC BY 4.0"
    return frame[["text", "raw_sentiment", "source", "split", "source_id", "license"]]


def load_mendeley() -> pd.DataFrame:
    """Download the Mendeley CSV when needed and use its sentiment word, not a guessed label."""
    if not MENDELEY_PATH.exists() or file_hash(MENDELEY_PATH, "sha256") != MENDELEY_SHA256:
        download(MENDELEY_FILE_URL, MENDELEY_PATH)
    actual_sha = file_hash(MENDELEY_PATH, "sha256")
    if actual_sha != MENDELEY_SHA256:
        raise RuntimeError(
            "The Mendeley download does not match the published SHA-256 "
            f"{MENDELEY_SHA256}. Found {actual_sha}."
        )
    frame = pd.read_csv(MENDELEY_PATH)
    if len(frame) != 2766:
        raise RuntimeError(
            "The checked Mendeley file did not contain 2,766 rows. "
            f"Found {len(frame)}."
        )
    expected = ["Unnamed: 0", "text", "sentiment", "label"]
    if list(frame.columns) != expected:
        raise RuntimeError(f"Unexpected Mendeley columns: {list(frame.columns)}")
    frame = frame.rename(columns={"Unnamed: 0": "source_id", "sentiment": "raw_sentiment"})
    standardized = frame["raw_sentiment"].map(standardize_sentiment)
    expected_code = standardized.map(MENDELEY_LABEL_CODE)
    mismatch = expected_code.isna() | expected_code.ne(frame["label"])
    if bool(mismatch.any()):
        examples = frame.loc[mismatch, ["source_id", "raw_sentiment", "label"]].head(10)
        raise RuntimeError(
            "Mendeley rows disagree between the sentiment word and the numeric label. "
            f"Examples:\n{examples.to_string(index=False)}\nNo replacement label was chosen."
        )
    frame["source"] = "mendeley_hinglish_wtp7htm3ss"
    frame["split"] = "all"
    frame["license"] = "CC BY 4.0"
    frame["source_id"] = frame["source_id"].astype(str)
    return frame[["text", "raw_sentiment", "source", "split", "source_id", "license"]]


def duplicate_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def build_combined_table() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return the clean table, the conflicting-text table, and an audit report."""
    source_frames = {
        "semeval2020_task9_hinglish": load_sentimix(),
        "hinglish_youtube_comments": load_youtube(),
        "mendeley_hinglish_wtp7htm3ss": load_mendeley(),
    }
    raw = pd.concat(source_frames.values(), ignore_index=True)
    raw["text"] = raw["text"].fillna("").map(lambda value: str(value).strip())
    raw["sentiment"] = raw["raw_sentiment"].map(standardize_sentiment)

    empty_text = raw["text"].eq("")
    missing_sentiment = raw["raw_sentiment"].map(
        lambda value: value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == ""
    )
    unknown_sentiment = ~missing_sentiment & raw["sentiment"].isna() & ~empty_text
    usable = raw.loc[~empty_text & raw["sentiment"].notna()].copy()
    usable["duplicate_key"] = usable["text"].map(duplicate_key)
    usable["source_rank"] = usable["source"].map({name: index for index, name in enumerate(SOURCE_PRIORITY)})
    usable = usable.sort_values(["duplicate_key", "source_rank", "split", "source_id"], kind="mergesort")

    sentiment_counts = usable.groupby("duplicate_key")["sentiment"].nunique()
    conflict_keys = set(sentiment_counts[sentiment_counts.gt(1)].index)
    conflict_rows = usable.loc[usable["duplicate_key"].isin(conflict_keys)].copy()
    clean_pool = usable.loc[~usable["duplicate_key"].isin(conflict_keys)].copy()
    removed_duplicates = int(clean_pool.duplicated("duplicate_key").sum())
    clean = clean_pool.drop_duplicates("duplicate_key", keep="first")
    clean = clean.drop(columns=["raw_sentiment", "duplicate_key", "source_rank"])
    clean = clean[["text", "sentiment", "source", "split", "source_id", "license"]].reset_index(drop=True)

    conflict_records = []
    for _, group in conflict_rows.groupby("duplicate_key", sort=False):
        conflict_records.append(
            {
                "text": group.iloc[0]["text"],
                "sentiments": " | ".join(sorted(group["sentiment"].unique())),
                "sources": " | ".join(group["source"] + ":" + group["split"] + ":" + group["source_id"]),
                "copies": int(len(group)),
            }
        )
    conflict_frame = pd.DataFrame(conflict_records, columns=["text", "sentiments", "sources", "copies"])
    by_source = {
        source: _source_audit(frame, raw.loc[raw["source"].eq(source)])
        for source, frame in source_frames.items()
    }
    report = {
        "rows_read": int(len(raw)),
        "rows_saved": int(len(clean)),
        "empty_text_removed": int(empty_text.sum()),
        "missing_sentiment_removed": int((missing_sentiment & ~empty_text).sum()),
        "unknown_sentiment_removed": int(unknown_sentiment.sum()),
        "duplicate_rows_removed": int(removed_duplicates),
        "conflicting_texts_removed": int(len(conflict_frame)),
        "sentiment_counts": clean["sentiment"].value_counts().reindex(list(LABELS), fill_value=0).astype(int).to_dict(),
        "counts_by_source_and_split": _counts_by_source_and_split(clean),
        "sources": by_source,
        "excluded": excluded_sources(),
        "attribution": attribution(),
    }
    return clean, conflict_frame, report


def _source_audit(source_frame: pd.DataFrame, raw_slice: pd.DataFrame) -> dict:
    del raw_slice
    standardized = source_frame["raw_sentiment"].map(standardize_sentiment)
    return {
        "rows_read": int(len(source_frame)),
        "published_sentiment_counts": {
            str(label): int(count)
            for label, count in source_frame["raw_sentiment"].value_counts(dropna=False).items()
        },
        "recognized_label_rows": int(standardized.notna().sum()),
    }


def _counts_by_source_and_split(clean: pd.DataFrame) -> dict:
    if clean.empty:
        return {}
    counted = clean.groupby(["source", "split", "sentiment"], observed=True).size()
    result: dict[str, dict[str, dict[str, int]]] = {}
    for (source, split, sentiment), count in counted.items():
        result.setdefault(source, {}).setdefault(split, {})[sentiment] = int(count)
    return result


def excluded_sources() -> list[dict[str, str]]:
    """Datasets that were inspected and deliberately not downloaded into the CSV."""
    return [
        {
            "name": "SentiMix Spanglish",
            "reason": (
                "The same Zenodo zip contains Spanish-English tweets. "
                "They are not Hinglish. The zip also has no Spanglish test labels; "
                "the README points to a different LinCE release for those labels."
            ),
        },
        {
            "name": "dhruv0808/indic_sentiment_analyzer",
            "reason": (
                "The public rows are English and Indian languages in their own scripts. "
                "They are not Roman-script Hinglish. The dataset card still contains unfinished template text."
            ),
        },
        {
            "name": "airzipm/sentiment-dataset-en-hi-hinglish-v2",
            "reason": (
                "The Hugging Face record has no license field, and the visible rows are mostly English reviews. "
                "It was not downloaded."
            ),
        },
        {
            "name": "Mendeley Hinglish Language Corpus, DOI 10.17632/vdtcp2yt9n",
            "reason": (
                "The description says much of the text was generated by language models, "
                "and the release is not a Positive/Negative/Neutral sentiment dataset."
            ),
        },
        {
            "name": "HinglishNLP tweet-id release",
            "reason": (
                "That release shares tweet ids for unlabeled language-model text. "
                "Retrieving the text needs a separate X API, and those tweets have no sentiment labels."
            ),
        },
        {
            "name": "data/raw/sample_sentences.csv",
            "reason": "Those six sentences were written for the setup lesson. They are not a published annotated corpus.",
        },
    ]


def attribution() -> list[dict[str, str]]:
    return [
        {
            "source": "semeval2020_task9_hinglish",
            "license": "CC BY 4.0",
            "citation": (
                "Parth Patwa, Gustavo Aguilar, Sudipta Kar, Suraj Pandey, Srinivas PYKL, "
                "Björn Gambäck, Tanmoy Chakraborty, Thamar Solorio, and Amitava Das. "
                "SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets. "
                f"Zenodo, {SENTIMIX_DOI}."
            ),
            "url": SENTIMIX_PAGE,
            "provenance": (
                "Organizers collected tweets whose tokens matched a Hindi word list, "
                "removed words shared with English, and asked bilingual annotators for the tweet-level sentiment. "
                "Word-level language tags were produced by an automatic tool. "
                "The release contains train, validation, and test text. "
                "Test sentiment is stored in a separate label file and was joined by tweet id."
            ),
        },
        {
            "source": "hinglish_youtube_comments",
            "license": "CC BY 4.0",
            "citation": (
                "shae2977. Hinglish YouTube Comments Sentiment Dataset. "
                f"Hugging Face, revision {YOUTUBE_REVISION}."
            ),
            "url": YOUTUBE_PAGE,
            "provenance": (
                "The publisher says comments were scraped from Indian entertainment videos, "
                "filtered to Roman-script Hinglish, and labeled manually in Label Studio by one annotator. "
                "This copy uses the publisher's released table. YouTube was not scraped again. "
                "The dataset card's load example names shae2977/hinglish-youtube-comments-dataset; "
                "that id is wrong. The published id is shae2977/hinglish-youtube-sentiments-dataset."
            ),
        },
        {
            "source": "mendeley_hinglish_wtp7htm3ss",
            "license": "CC BY 4.0",
            "citation": (
                "Adeeb Karbhari Adeeb, Jawad Roshan, Riyan Malakji, Gitanjali Shinde, "
                f"Grishma Bobhate, and Sonal Fantangare. Hinglish_dataset. Mendeley Data, {MENDELEY_DOI}."
            ),
            "url": MENDELEY_PAGE,
            "provenance": (
                "The publishers say 2,766 Roman-script sentences from public online sources were manually "
                "labeled positive, negative, or neutral. The file also stores a numeric code that matches "
                "those words exactly: negative 0, neutral 1, positive 2. "
                "Many sentences read as Romanized formal or religious prose, so this source is broader "
                "than short social-media comments."
            ),
        },
    ]


def save_outputs(
    clean: pd.DataFrame,
    conflicts: pd.DataFrame,
    report: dict,
) -> dict[str, str]:
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    clean.to_csv(COMBINED_CSV, index=False)
    if conflicts.empty:
        if CONFLICTS_CSV.exists():
            CONFLICTS_CSV.unlink()
    else:
        conflicts.to_csv(CONFLICTS_CSV, index=False)
    report["files"] = {
        "combined_csv": str(COMBINED_CSV),
        "conflicts_csv": str(CONFLICTS_CSV) if not conflicts.empty else None,
        "report_json": str(REPORT_JSON),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report["files"]


def collect_datasets() -> dict:
    clean, conflicts, report = build_combined_table()
    save_outputs(clean, conflicts, report)
    return report
