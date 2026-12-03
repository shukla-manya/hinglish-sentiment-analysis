"""Exploratory charts for the combined Hinglish sentiment CSV.

The original CSV is opened read-only. This module writes figures and a summary
JSON under outputs/. It does not assign sentiment to any sentence.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from hinglish_sentiment.lexicons import (
    AMBIGUOUS,
    ENGLISH,
    FUNCTION_WORDS,
    HINDI,
    SLANG,
    URL_JUNK,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "hinglish_sentiment.csv"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "eda"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "eda" / "eda_summary.json"

SENTIMENT_ORDER = ("negative", "neutral", "positive")
PALETTE = {"negative": "#c4554e", "neutral": "#7a7a7a", "positive": "#2a9d8f"}
SOURCE_LABELS = {
    "semeval2020_task9_hinglish": "SentiMix",
    "hinglish_youtube_comments": "YouTube",
    "mendeley_hinglish_wtp7htm3ss": "Mendeley",
}
WORD_RE = re.compile(r"[A-Za-z']+")
EMOJI_BLOCKS = (
    (0x1F300, 0x1FAFF),
    (0x2600, 0x27BF),
    (0x1F1E6, 0x1F1FF),
)
MOJIBAKE_RE = re.compile(r"ðŸ|â€")
HISTOGRAM_WORD_LIMIT = 40


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def word_tokens(text: str) -> list[str]:
    """Letter tokens used for length, frequency, and the language lists."""
    tokens = []
    for token in WORD_RE.findall(text.lower()):
        if len(token) < 2 or token in URL_JUNK:
            continue
        tokens.append(token)
    return tokens


def is_laughter(token: str) -> bool:
    if token in {"lol", "lmao", "lmfao", "rofl", "roflmao"}:
        return True
    if len(token) < 4:
        return False
    letters = set(token)
    if letters <= {"h", "a"} and token.count("a") >= 2 and token.count("h") >= 2:
        return True
    if letters <= {"h", "e"} and token.count("e") >= 2 and token.count("h") >= 2:
        return True
    return False


def emoji_characters(text: str) -> list[str]:
    found = []
    for character in text:
        code = ord(character)
        if code in {0xFE0F, 0x200D}:
            continue
        if any(start <= code <= end for start, end in EMOJI_BLOCKS) or code == 0x2764:
            found.append(character)
    return found


def emoji_name(character: str) -> str:
    try:
        name = unicodedata.name(character)
    except ValueError:
        name = f"U+{ord(character):X}"
    return name.title()


def language_bucket(token: str) -> str:
    in_hindi = token in HINDI
    in_english = token in ENGLISH
    if token in AMBIGUOUS or (in_hindi and in_english):
        return "ambiguous"
    if in_hindi:
        return "hindi"
    if in_english:
        return "english"
    return "other"


def mix_category(hindi_count: int, english_count: int) -> str:
    if hindi_count and english_count:
        return "code-mixed"
    if hindi_count:
        return "Hindi list only"
    if english_count:
        return "English list only"
    return "no listed word"


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/collect_datasets.py before the exploration."
        )
    frame = pd.read_csv(path)
    expected = ["text", "sentiment", "source", "split", "source_id", "license"]
    if list(frame.columns) != expected:
        raise RuntimeError(f"Unexpected columns: {list(frame.columns)}")
    unknown = sorted(set(frame["sentiment"]) - set(SENTIMENT_ORDER))
    if unknown:
        raise RuntimeError(f"Unexpected sentiment labels: {unknown}")
    frame["text"] = frame["text"].astype(str)
    frame["source_label"] = frame["source"].map(SOURCE_LABELS).fillna(frame["source"])
    return frame


def add_text_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add length and list-count columns. The original file is not written."""
    tokens = frame["text"].map(word_tokens)
    frame = frame.copy()
    frame["word_count"] = tokens.map(len)
    frame["character_count"] = frame["text"].str.len()
    frame["hindi_words"] = tokens.map(lambda row: sum(language_bucket(token) == "hindi" for token in row))
    frame["english_words"] = tokens.map(lambda row: sum(language_bucket(token) == "english" for token in row))
    frame["mix_category"] = [
        mix_category(hindi, english)
        for hindi, english in zip(frame["hindi_words"], frame["english_words"], strict=True)
    ]
    recognized = frame["hindi_words"] + frame["english_words"]
    frame["hindi_share"] = (frame["hindi_words"] / recognized).where(recognized > 0)
    frame["emoji_count"] = frame["text"].map(lambda text: len(emoji_characters(text)))
    frame["has_emoji"] = frame["emoji_count"].gt(0)
    frame["has_mojibake"] = frame["text"].map(lambda text: MOJIBAKE_RE.search(text) is not None)
    frame["slang_count"] = tokens.map(
        lambda row: sum(is_laughter(token) or token in SLANG for token in row)
    )
    frame["has_slang"] = frame["slang_count"].gt(0)
    frame.attrs["tokens"] = tokens
    return frame


def _save(figure: plt.Figure, filename: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _ordered_sentiment(frame: pd.DataFrame) -> pd.DataFrame:
    copy = frame.copy()
    copy["sentiment"] = pd.Categorical(copy["sentiment"], SENTIMENT_ORDER, ordered=True)
    return copy


def plot_class_counts(frame: pd.DataFrame) -> Path:
    counts = frame["sentiment"].value_counts().reindex(SENTIMENT_ORDER)
    total = int(counts.sum())
    plot_frame = counts.rename_axis("sentiment").reset_index(name="sentences")
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=plot_frame,
        x="sentiment",
        y="sentences",
        hue="sentiment",
        palette=PALETTE,
        legend=False,
        ax=axis,
    )
    balanced = total / len(SENTIMENT_ORDER)
    axis.axhline(balanced, color="#333333", linestyle="--", linewidth=1)
    axis.set_title("Sentiment class counts")
    axis.set_xlabel("Sentiment")
    axis.set_ylabel("Number of sentences")
    for bar, sentiment in zip(axis.patches, SENTIMENT_ORDER, strict=True):
        count = int(counts[sentiment])
        percent = 100 * count / total
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n{percent:.1f}%",
            ha="center",
            va="bottom",
        )
    axis.set_ylim(0, counts.max() * 1.22)
    ratio = counts.max() / counts.min()
    axis.text(
        0.0,
        -0.22,
        f"Dashed line: equal share, {balanced:,.0f} sentences. "
        f"Largest class / smallest class = {ratio:.2f}. "
        "Source: data/processed/hinglish_sentiment.csv.",
        transform=axis.transAxes,
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "01_class_counts.png")


def plot_counts_by_source(frame: pd.DataFrame) -> Path:
    counts = (
        frame.groupby(["source_label", "sentiment"], observed=True)
        .size()
        .rename("sentences")
        .reset_index()
    )
    totals = counts.groupby("source_label")["sentences"].transform("sum")
    counts["percent"] = 100 * counts["sentences"] / totals
    counts["sentiment"] = pd.Categorical(counts["sentiment"], SENTIMENT_ORDER, ordered=True)
    source_order = ["SentiMix", "YouTube", "Mendeley"]
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=counts,
        x="source_label",
        y="percent",
        hue="sentiment",
        order=source_order,
        hue_order=SENTIMENT_ORDER,
        palette=PALETTE,
        ax=axis,
    )
    axis.axhline(100 / 3, color="#333333", linestyle="--", linewidth=1)
    axis.set_title("Sentiment share inside each source dataset")
    axis.set_xlabel("Source dataset")
    axis.set_ylabel("Share of that source (%)")
    axis.legend(title="Sentiment")
    axis.text(
        0.0,
        -0.24,
        "Dashed line: an equal 33.3% share. Percentages compare balance. "
        "SentiMix contributes most of the combined row count.",
        transform=axis.transAxes,
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "02_class_counts_by_source.png")


def plot_length(frame: pd.DataFrame) -> Path:
    shown = frame.loc[frame["word_count"].le(HISTOGRAM_WORD_LIMIT)].copy()
    shown = _ordered_sentiment(shown)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(
        data=shown,
        x="word_count",
        hue="sentiment",
        hue_order=SENTIMENT_ORDER,
        palette=PALETTE,
        bins=20,
        element="step",
        stat="density",
        common_norm=False,
        fill=False,
        ax=axes[0],
    )
    axes[0].set_title("Word-count distribution")
    axes[0].set_xlabel(f"Word count, sentences with at most {HISTOGRAM_WORD_LIMIT} words")
    axes[0].set_ylabel("Density")

    summary = (
        frame.groupby("sentiment", observed=True)["word_count"]
        .agg(mean="mean", median="median")
        .reindex(SENTIMENT_ORDER)
        .reset_index()
        .melt(id_vars="sentiment", var_name="statistic", value_name="words")
    )
    sns.barplot(
        data=summary,
        x="sentiment",
        y="words",
        hue="statistic",
        order=SENTIMENT_ORDER,
        palette={"mean": "#1f4e79", "median": "#8fbf9f"},
        ax=axes[1],
    )
    axes[1].set_title("Average word count by sentiment")
    axes[1].set_xlabel("Sentiment")
    axes[1].set_ylabel("Words per sentence")
    axes[1].legend(title="Statistic")
    hidden = int(frame["word_count"].gt(HISTOGRAM_WORD_LIMIT).sum())
    figure.text(
        0.01,
        -0.02,
        "A word is a letter token of at least two letters. Emoji and punctuation are not words. "
        f"The histogram hides {hidden:,} sentences longer than {HISTOGRAM_WORD_LIMIT} words; "
        "the mean and median use every sentence.",
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "03_sentence_length.png")


def plot_length_by_source(frame: pd.DataFrame) -> Path:
    summary = (
        frame.groupby(["source_label", "sentiment"], observed=True)["word_count"]
        .mean()
        .rename("mean_words")
        .reset_index()
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=summary,
        x="source_label",
        y="mean_words",
        hue="sentiment",
        order=["SentiMix", "YouTube", "Mendeley"],
        hue_order=SENTIMENT_ORDER,
        palette=PALETTE,
        ax=axis,
    )
    axis.set_title("Mean word count by source and sentiment")
    axis.set_xlabel("Source dataset")
    axis.set_ylabel("Mean word count")
    axis.legend(title="Sentiment")
    axis.text(
        0.0,
        -0.22,
        "YouTube comments are shorter than SentiMix and Mendeley. "
        "Inside Mendeley, positive sentences are the longest, so source and sentiment both affect length.",
        transform=axis.transAxes,
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "04_length_by_source.png")


def _token_counts(tokens: pd.Series, drop_function: bool) -> Counter:
    counts: Counter[str] = Counter()
    for row in tokens:
        for token in row:
            if drop_function and token in FUNCTION_WORDS:
                continue
            counts[token] += 1
    return counts


def plot_top_words(tokens: pd.Series, filename: str, title: str, drop_function: bool, limit: int = 15) -> Path:
    counts = _token_counts(tokens, drop_function=drop_function)
    top = counts.most_common(limit)
    plot_frame = pd.DataFrame(top, columns=["word", "count"]).iloc[::-1]
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.barplot(data=plot_frame, x="count", y="word", color="#1f4e79", ax=axis)
    axis.set_title(title)
    axis.set_xlabel("Number of occurrences")
    axis.set_ylabel("Word")
    figure.tight_layout()
    return _save(figure, filename)


def plot_words_by_sentiment(frame: pd.DataFrame, tokens: pd.Series, limit: int = 8) -> Path:
    rows = []
    for sentiment in SENTIMENT_ORDER:
        selected = tokens.loc[frame["sentiment"].eq(sentiment)]
        for word, count in _token_counts(selected, drop_function=True).most_common(limit):
            rows.append({"sentiment": sentiment, "word": word, "count": count})
    plot_frame = pd.DataFrame(rows)
    figure, axes = plt.subplots(1, 3, figsize=(14, 5.5), sharex=False)
    for axis, sentiment in zip(axes, SENTIMENT_ORDER, strict=True):
        part = plot_frame.loc[plot_frame["sentiment"].eq(sentiment)].iloc[::-1]
        sns.barplot(data=part, x="count", y="word", color=PALETTE[sentiment], ax=axis)
        axis.set_title(sentiment)
        axis.set_xlabel("Occurrences")
        axis.set_ylabel("Word" if sentiment == "negative" else "")
    figure.suptitle("Frequent content words inside each sentiment", y=1.02)
    figure.text(
        0.01,
        -0.04,
        "Shared grammatical words such as hai, ki, the, and is are omitted here so class differences are visible.",
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "06_content_words_by_sentiment.png")


def plot_hindi_content_words(tokens: pd.Series, limit: int = 15) -> Path:
    counts: Counter[str] = Counter()
    for row in tokens:
        for token in row:
            if token in HINDI and token not in FUNCTION_WORDS:
                counts[token] += 1
    top = counts.most_common(limit)
    plot_frame = pd.DataFrame(top, columns=["word", "count"]).iloc[::-1]
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.barplot(data=plot_frame, x="count", y="word", color="#1f4e79", ax=axis)
    axis.set_title("Common Roman-Hindi content words from a fixed list")
    axis.set_xlabel("Number of occurrences")
    axis.set_ylabel("Word in the Hindi list")
    axis.text(
        0.0,
        -0.18,
        "Only words in the project's Roman-Hindi list are counted. Grammatical words such as hai and ki are omitted. "
        "Spellings outside the list are not shown.",
        transform=axis.transAxes,
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "07_roman_hindi_content_words.png")


def plot_code_mixing(frame: pd.DataFrame) -> Path:
    category_order = ["code-mixed", "Hindi list only", "English list only", "no listed word"]
    counts = (
        frame.groupby(["sentiment", "mix_category"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=list(SENTIMENT_ORDER), columns=category_order)
    )
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    figure, axis = plt.subplots(figsize=(9, 5.5))
    colors = ["#1f4e79", "#c47b2b", "#2a9d8f", "#bdbdbd"]
    left = pd.Series(0.0, index=shares.index)
    for category, color in zip(category_order, colors, strict=True):
        axis.barh(shares.index.astype(str), shares[category], left=left, color=color, label=category)
        left = left + shares[category]
    axis.set_xlim(0, 100)
    axis.set_xlabel("Share of sentences (%)")
    axis.set_ylabel("Sentiment")
    axis.set_title("Hindi-English code-mixing by a fixed word list")
    axis.legend(title="Sentence type", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    axis.text(
        0.0,
        -0.28,
        "Code-mixed means at least one Roman-Hindi list word and one English list word. "
        "Ambiguous spellings such as to, me, and ho decide neither language. "
        "This is a dictionary check, not a full language identifier.",
        transform=axis.transAxes,
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "08_code_mixing.png")


def plot_emoji(frame: pd.DataFrame) -> Path:
    rates = frame.groupby("sentiment", observed=True)["has_emoji"].mean().reindex(SENTIMENT_ORDER) * 100
    rate_frame = rates.rename_axis("sentiment").reset_index(name="percent")
    emoji_counts: Counter[str] = Counter()
    for text in frame["text"]:
        emoji_counts.update(emoji_characters(text))
    top = emoji_counts.most_common(10)
    top_frame = pd.DataFrame(
        [{"emoji": emoji_name(character), "count": count} for character, count in top]
    ).iloc[::-1]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.barplot(
        data=rate_frame,
        x="sentiment",
        y="percent",
        hue="sentiment",
        palette=PALETTE,
        legend=False,
        order=SENTIMENT_ORDER,
        ax=axes[0],
    )
    axes[0].set_title("Sentences that contain a Unicode emoji")
    axes[0].set_xlabel("Sentiment")
    axes[0].set_ylabel("Share of sentences (%)")
    sns.barplot(data=top_frame, x="count", y="emoji", color="#1f4e79", ax=axes[1])
    axes[1].set_title("Ten most common emoji characters")
    axes[1].set_xlabel("Occurrences")
    axes[1].set_ylabel("Emoji")
    mojibake = int(frame["has_mojibake"].sum())
    figure.text(
        0.01,
        -0.06,
        f"{mojibake:,} sentences contain SentiMix's already-corrupted emoji bytes. "
        "Those characters are not counted as emoji.",
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "09_emoji.png")


def plot_slang(frame: pd.DataFrame, tokens: pd.Series) -> Path:
    rates = frame.groupby("sentiment", observed=True)["has_slang"].mean().reindex(SENTIMENT_ORDER) * 100
    rate_frame = rates.rename_axis("sentiment").reset_index(name="percent")
    slang_counts: Counter[str] = Counter()
    for row in tokens:
        collapsed = False
        for token in row:
            if is_laughter(token):
                if not collapsed:
                    slang_counts["laughter (haha/hehe/lol)"] += 1
                    collapsed = True
            elif token in SLANG:
                slang_counts[token] += 1
    top = slang_counts.most_common(10)
    top_frame = pd.DataFrame(top, columns=["term", "count"]).iloc[::-1]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.barplot(
        data=rate_frame,
        x="sentiment",
        y="percent",
        hue="sentiment",
        palette=PALETTE,
        legend=False,
        order=SENTIMENT_ORDER,
        ax=axes[0],
    )
    axes[0].set_title("Sentences with a listed slang term")
    axes[0].set_xlabel("Sentiment")
    axes[0].set_ylabel("Share of sentences (%)")
    sns.barplot(data=top_frame, x="count", y="term", color="#1f4e79", ax=axes[1])
    axes[1].set_title("Most common listed slang")
    axes[1].set_xlabel("Sentences containing the term")
    axes[1].set_ylabel("Slang term")
    figure.text(
        0.01,
        -0.05,
        "Slang is a fixed list plus laughter spellings. Terms outside that list are not counted.",
        fontsize=9,
    )
    figure.tight_layout()
    return _save(figure, "10_slang.png")


def build_summary(frame: pd.DataFrame, tokens: pd.Series, dataset_hash: str) -> dict:
    counts = frame["sentiment"].value_counts().reindex(SENTIMENT_ORDER)
    total = int(len(frame))
    by_source = (
        frame.groupby(["source", "sentiment"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(SENTIMENT_ORDER))
    )
    length = frame.groupby("sentiment", observed=True)[["word_count", "character_count"]].agg(["mean", "median"])
    mix = (
        frame.groupby(["sentiment", "mix_category"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(list(SENTIMENT_ORDER))
    )
    return {
        "dataset": str(DATASET_PATH),
        "dataset_sha256": dataset_hash,
        "rows": total,
        "sentiment_counts": {label: int(counts[label]) for label in SENTIMENT_ORDER},
        "sentiment_percent": {label: round(100 * counts[label] / total, 2) for label in SENTIMENT_ORDER},
        "imbalance_ratio_largest_to_smallest": round(float(counts.max() / counts.min()), 3),
        "equal_share_sentences": round(total / 3, 2),
        "counts_by_source": {
            source: {label: int(by_source.loc[source, label]) for label in SENTIMENT_ORDER}
            for source in by_source.index
        },
        "word_count": {
            "definition": "Letter tokens of length at least 2, after dropping URL debris and rt.",
            "overall_mean": round(float(frame["word_count"].mean()), 2),
            "overall_median": round(float(frame["word_count"].median()), 2),
            "by_sentiment_mean": {
                label: round(float(length.loc[label, ("word_count", "mean")]), 2) for label in SENTIMENT_ORDER
            },
            "by_sentiment_median": {
                label: round(float(length.loc[label, ("word_count", "median")]), 2) for label in SENTIMENT_ORDER
            },
            "character_mean_by_sentiment": {
                label: round(float(length.loc[label, ("character_count", "mean")]), 2) for label in SENTIMENT_ORDER
            },
            "sentences_longer_than_40_words": int(frame["word_count"].gt(HISTOGRAM_WORD_LIMIT).sum()),
            "mean_by_source": {
                source: round(float(value), 2)
                for source, value in frame.groupby("source_label")["word_count"].mean().items()
            },
        },
        "code_mixing": {
            "method": (
                "A sentence is code-mixed when it has at least one word from the Roman-Hindi list "
                "and one word from the English list. Ambiguous spellings decide neither language."
            ),
            "counts_by_sentiment": {
                sentiment: {category: int(count) for category, count in row.items()}
                for sentiment, row in mix.fillna(0).astype(int).to_dict(orient="index").items()
            },
            "overall_counts": {category: int(count) for category, count in frame["mix_category"].value_counts().items()},
        },
        "emoji": {
            "sentences_with_unicode_emoji": int(frame["has_emoji"].sum()),
            "percent_by_sentiment": {
                label: round(float(frame.loc[frame["sentiment"].eq(label), "has_emoji"].mean() * 100), 2)
                for label in SENTIMENT_ORDER
            },
            "sentences_with_sentimix_mojibake": int(frame["has_mojibake"].sum()),
        },
        "slang": {
            "method": "Fixed slang list plus laughter spellings made only from h/a or h/e.",
            "sentences_with_slang": int(frame["has_slang"].sum()),
            "percent_by_sentiment": {
                label: round(float(frame.loc[frame["sentiment"].eq(label), "has_slang"].mean() * 100), 2)
                for label in SENTIMENT_ORDER
            },
        },
        "frequent_words": [list(item) for item in _token_counts(tokens, drop_function=False).most_common(15)],
        "frequent_content_words": [list(item) for item in _token_counts(tokens, drop_function=True).most_common(15)],
    }


def explore_dataset(path: Path = DATASET_PATH) -> dict:
    before = file_sha256(path)
    frame = add_text_features(load_dataset(path))
    tokens = frame.attrs["tokens"]
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    saved = [
        str(plot_class_counts(frame)),
        str(plot_counts_by_source(frame)),
        str(plot_length(frame)),
        str(plot_length_by_source(frame)),
        str(plot_top_words(tokens, "05_frequent_words.png", "Most frequent word tokens", drop_function=False)),
        str(plot_words_by_sentiment(frame, tokens)),
        str(plot_hindi_content_words(tokens)),
        str(plot_code_mixing(frame)),
        str(plot_emoji(frame)),
        str(plot_slang(frame, tokens)),
    ]
    after = file_sha256(path)
    if before != after:
        raise RuntimeError("The original CSV changed during exploration. That should not happen.")
    summary = build_summary(frame, tokens, before)
    summary["figures"] = saved
    summary["original_csv_unchanged"] = True
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary["summary_path"] = str(SUMMARY_PATH)
    return summary
