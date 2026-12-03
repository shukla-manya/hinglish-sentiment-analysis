"""Test whether spelling, slang, and informal rewrites keep the same sentiment.

Two arms are scored separately.

The curated arm is a hand-checked set. Each single-phenomenon sentence changes
one listed word, and the five motivating examples stack several changes.
The corpus arm applies the same closed word lists to test.csv. A test sentence
is included only when a listed word actually changes. Train and validation are
not scored. They are checked only so an exact copy of a curated sentence can
be reported.

No agreement rate or accuracy is filled in before a saved model predicts.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[2] / "outputs" / ".matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from hinglish_sentiment.config import LABEL2ID, LABELS
from hinglish_sentiment.evaluate_test import (
    TEST_PATH,
    inference_device,
    load_test,
    require_saved_model,
)
from hinglish_sentiment.train_classifier import MAX_LENGTH, MODEL_SPECS, SPLIT_DIR, file_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROBE_PATH = PROJECT_ROOT / "data" / "robustness" / "curated_pairs.csv"
REPORT_DIR = PROJECT_ROOT / "outputs" / "robustness"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "robustness"
LABEL_IDS = [LABEL2ID[label] for label in LABELS]
PHENOMENA = ("romanization", "abbreviation", "function_clipping", "informal_english", "stacked")
MODEL_COLORS = {"xlmr": "#1f4e79", "muril": "#c4554e", "mbert": "#2a9d8f"}

# Alternate Roman spellings of about the same length.
ROMANIZATION = {
    "achha": "accha",
    "acchi": "achi",
    "theek": "thik",
    "bohot": "bahut",
    "bohut": "bahut",
    "bahot": "bahut",
    "nahin": "nahi",
}

# Shorter chat forms. Vowels are dropped, or a known slang clipping is used.
ABBREVIATION = {
    "bahut": "bhut",
    "pasand": "psnd",
    "bakwas": "bkwas",
    "bakwaas": "bkwas",
    "mast": "mst",
    "mujhe": "mjhe",
    "aaya": "aya",
    "aayi": "ayi",
    "gaya": "gya",
    "gayi": "gyi",
    "nahi": "nhi",
    "zabardast": "zbrdst",
}

# The Hindi copula written as a single letter, as in "hai" -> "h".
FUNCTION_CLIPPING = {
    "hai": "h",
    "hain": "h",
}

# Informal English respellings. "very" is left unchanged in the motivating example
# "Dis is very gud", so that example is stored as a stacked pair, not generated here.
INFORMAL_ENGLISH = {
    "this": "dis",
    "good": "gud",
    "very": "vry",
    "what": "wat",
    "you": "u",
}

FAMILY_MAPS = {
    "romanization": ROMANIZATION,
    "abbreviation": ABBREVIATION,
    "function_clipping": FUNCTION_CLIPPING,
    "informal_english": INFORMAL_ENGLISH,
}

USER_EXAMPLES = (
    ("Bahut achha hai", "Bahut accha h"),
    ("Mujhe pasand nahi aaya", "Mujhe psnd nhi aya"),
    ("Kya bakwas hai", "Kya bkwas h"),
    ("Bahut mast movie thi", "Bhut mst movie thi"),
    ("This is very good", "Dis is very gud"),
)


def compile_family(mapping: dict[str, str]) -> re.Pattern[str]:
    """Match listed words only as whole tokens, longest word first."""
    pieces = sorted((re.escape(word) for word in mapping), key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z])(" + "|".join(pieces) + r")(?![A-Za-z])", re.IGNORECASE)


COMPILED_FAMILIES = {name: compile_family(mapping) for name, mapping in FAMILY_MAPS.items()}


def apply_mapping(text: str, family: str) -> tuple[str, int]:
    """Replace every listed whole word in one family. Replacements are not scanned again."""
    mapping = FAMILY_MAPS[family]
    pattern = COMPILED_FAMILIES[family]
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        source = match.group(0)
        target = mapping[source.lower()]
        if source.isupper():
            return target.upper()
        if source[:1].isupper():
            return target[:1].upper() + target[1:]
        return target

    return pattern.sub(replace, text), count


def load_curated() -> pd.DataFrame:
    """Load the hand-checked pairs and reject a pair the word list does not reproduce."""
    if not PROBE_PATH.is_file():
        raise FileNotFoundError(f"Missing {PROBE_PATH}.")
    frame = pd.read_csv(PROBE_PATH)
    required = {"pair_id", "sentiment", "phenomenon", "source", "original", "modified", "change_note"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"curated_pairs.csv is missing columns: {sorted(missing)}")
    if frame[list(required)].isna().any().any():
        raise RuntimeError("curated_pairs.csv has a missing value.")
    frame["sentiment"] = frame["sentiment"].str.strip().str.lower()
    unknown = sorted(set(frame["sentiment"]) - set(LABELS))
    if unknown:
        raise RuntimeError(f"Curated sentiments are not the three classes: {unknown}")
    unknown_phenomena = sorted(set(frame["phenomenon"]) - set(PHENOMENA))
    if unknown_phenomena:
        raise RuntimeError(f"Unknown phenomena: {unknown_phenomena}")
    if frame["pair_id"].duplicated().any():
        raise RuntimeError("Curated pair ids are not unique.")

    for row in frame.itertuples(index=False):
        if row.original == row.modified:
            raise RuntimeError(f"{row.pair_id} does not change the sentence.")
        if row.phenomenon == "stacked":
            continue
        generated, replacements = apply_mapping(row.original, row.phenomenon)
        if replacements != 1 or generated != row.modified:
            raise RuntimeError(
                f"{row.pair_id} should change one {row.phenomenon} word to {row.modified!r}, "
                f"but the word list produced {generated!r} with {replacements} replacements."
            )
        if row.source == "user_example":
            raise RuntimeError(f"{row.pair_id} is a motivating example but is not marked stacked.")
    user = frame.loc[frame["source"] == "user_example"]
    user_pairs = set(zip(user["original"], user["modified"]))
    if user_pairs != set(USER_EXAMPLES):
        raise RuntimeError(f"Motivating examples are {sorted(user_pairs)}, expected the five listed sentences.")
    if set(user["phenomenon"]) != {"stacked"}:
        raise RuntimeError("Motivating examples must use the stacked phenomenon.")
    return frame


def build_corpus_pairs(test_frame: pd.DataFrame) -> pd.DataFrame:
    """Apply one word-list family at a time to test sentences that contain those words."""
    rows = []
    for family in FAMILY_MAPS:
        for row_index, record in test_frame.iterrows():
            modified, replacements = apply_mapping(str(record["text"]), family)
            if replacements < 1 or modified == record["text"]:
                continue
            rows.append(
                {
                    "row_index": int(row_index),
                    "sentiment": record["sentiment"],
                    "phenomenon": family,
                    "original": record["text"],
                    "modified": modified,
                    "n_replacements": int(replacements),
                }
            )
    if not rows:
        raise RuntimeError("No test sentence contained a listed spelling variant.")
    return pd.DataFrame(rows)


def exact_overlap(curated: pd.DataFrame) -> dict:
    """Count curated originals that already appear, unchanged, in a data split."""
    originals = set(curated["original"])
    overlap = {}
    for split in ("train", "validation", "test"):
        path = SPLIT_DIR / f"{split}.csv"
        texts = set(pd.read_csv(path, usecols=["text"])["text"].astype(str))
        hits = sorted(originals & texts)
        overlap[split] = {"count": len(hits), "originals": hits}
    return overlap


def coverage_report(curated: pd.DataFrame, corpus: pd.DataFrame, overlap: dict) -> dict:
    """Describe the probes. This report has no model scores."""
    examples = []
    for family in FAMILY_MAPS:
        sample = corpus.loc[corpus["phenomenon"] == family].head(2)
        for record in sample.itertuples(index=False):
            examples.append(
                {
                    "phenomenon": family,
                    "original": record.original,
                    "modified": record.modified,
                    "n_replacements": int(record.n_replacements),
                }
            )
    return {
        "curated_rows": int(len(curated)),
        "curated_by_phenomenon": curated.groupby("phenomenon").size().astype(int).to_dict(),
        "curated_by_sentiment": curated.groupby("sentiment").size().astype(int).to_dict(),
        "corpus_rows_by_phenomenon": corpus.groupby("phenomenon").size().astype(int).to_dict(),
        "corpus_unique_originals": int(corpus["original"].nunique()),
        "corpus_examples": examples,
        "curated_exact_overlap_with_splits": overlap,
        "model_scores_included": False,
    }


def available_model_keys(test_hash: str) -> tuple[list[str], list[str]]:
    """Return saved held-out models, and the names of models that cannot be scored yet."""
    ready = []
    missing = []
    for model_key in ("xlmr", "muril", "mbert"):
        try:
            require_saved_model(model_key, test_hash)
        except (FileNotFoundError, RuntimeError) as error:
            missing.append(f"{MODEL_SPECS[model_key].display_name}: {error}")
            continue
        ready.append(model_key)
    return ready, missing


def predict_distributions(
    model_key: str,
    texts: list[str],
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> tuple[dict[str, np.ndarray], float, str]:
    """Return a softmax row for each unique text, using that model's saved tokenizer."""
    spec = MODEL_SPECS[model_key]
    unique_texts = list(dict.fromkeys(texts))
    tokenizer = AutoTokenizer.from_pretrained(spec.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(spec.model_dir, local_files_only=True)
    model.to(device)
    model.eval()
    batch_size = 16
    stored: dict[str, np.ndarray] = {}
    clock = time.time()
    for start in range(0, len(unique_texts), batch_size):
        batch = unique_texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            if autocast_dtype is None:
                logits = model(**encoded).logits
            else:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    logits = model(**encoded).logits
            probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for text, row in zip(batch, probabilities):
            stored[text] = row.astype(float)
    seconds = round(time.time() - clock, 1)
    tokenizer_class = type(tokenizer).__name__
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    if len(stored) != len(unique_texts):
        raise RuntimeError(f"{spec.display_name} did not score every robustness sentence.")
    print(f"{spec.display_name}: scored {len(unique_texts)} unique robustness sentences in {seconds} seconds.", flush=True)
    return stored, seconds, tokenizer_class


def attach_predictions(frame: pd.DataFrame, distributions: dict[str, np.ndarray]) -> pd.DataFrame:
    scored = frame.copy()
    original_probability = np.vstack([distributions[text] for text in scored["original"]])
    modified_probability = np.vstack([distributions[text] for text in scored["modified"]])
    if original_probability.shape[1] != 3 or modified_probability.shape[1] != 3:
        raise RuntimeError("Sentiment probabilities do not have three classes.")
    scored["pred_original"] = [LABELS[int(index)] for index in original_probability.argmax(axis=1)]
    scored["pred_modified"] = [LABELS[int(index)] for index in modified_probability.argmax(axis=1)]
    scored["label_agreement"] = (scored["pred_original"] == scored["pred_modified"]).astype(int)
    scored["original_correct"] = (scored["pred_original"] == scored["sentiment"]).astype(int)
    scored["modified_correct"] = (scored["pred_modified"] == scored["sentiment"]).astype(int)
    scored["total_variation"] = 0.5 * np.abs(original_probability - modified_probability).sum(axis=1)
    for class_index, label in enumerate(LABELS):
        scored[f"p_original_{label}"] = original_probability[:, class_index]
        scored[f"p_modified_{label}"] = modified_probability[:, class_index]
    return scored


def summarize_arm(scored: pd.DataFrame, model_key: str, arm: str) -> list[dict]:
    rows = []
    groups = [("__all__", scored)]
    for phenomenon, group in scored.groupby("phenomenon", sort=False):
        groups.append((phenomenon, group))
    for phenomenon, group in groups:
        if len(group) == 0:
            raise RuntimeError(f"{arm} has no rows for {phenomenon}.")
        accuracy_original = float(group["original_correct"].mean())
        accuracy_modified = float(group["modified_correct"].mean())
        rows.append(
            {
                "model_key": model_key,
                "display_name": MODEL_SPECS[model_key].display_name,
                "arm": arm,
                "phenomenon": phenomenon,
                "n": int(len(group)),
                "label_agreement": float(group["label_agreement"].mean()),
                "accuracy_original": accuracy_original,
                "accuracy_modified": accuracy_modified,
                "accuracy_drop": accuracy_original - accuracy_modified,
                "mean_total_variation": float(group["total_variation"].mean()),
                "n_flips": int((group["label_agreement"] == 0).sum()),
            }
        )
    return rows


def summarize_by_sentiment(scored: pd.DataFrame, model_key: str, arm: str) -> list[dict]:
    rows = []
    for phenomenon, phenomenon_group in scored.groupby("phenomenon", sort=False):
        for sentiment in LABELS:
            group = phenomenon_group.loc[phenomenon_group["sentiment"] == sentiment]
            if len(group) == 0:
                continue
            rows.append(
                {
                    "model_key": model_key,
                    "display_name": MODEL_SPECS[model_key].display_name,
                    "arm": arm,
                    "phenomenon": phenomenon,
                    "sentiment": sentiment,
                    "n": int(len(group)),
                    "label_agreement": float(group["label_agreement"].mean()),
                    "accuracy_original": float(group["original_correct"].mean()),
                    "accuracy_modified": float(group["modified_correct"].mean()),
                    "mean_total_variation": float(group["total_variation"].mean()),
                }
            )
    return rows


def lowest_agreement(summary: pd.DataFrame, arm: str) -> dict:
    """The least stable phenomenon is the lowest label agreement in one arm."""
    subset = summary.loc[(summary["arm"] == arm) & (summary["phenomenon"] != "__all__")]
    if subset.empty:
        raise RuntimeError(f"No phenomenon summary for {arm}.")
    # Compare within each model, then also by the mean across scored models.
    per_model = []
    for model_key, group in subset.groupby("model_key", sort=False):
        lowest = float(group["label_agreement"].min())
        names = group.loc[np.isclose(group["label_agreement"], lowest), "phenomenon"].tolist()
        per_model.append(
            {
                "model_key": model_key,
                "display_name": MODEL_SPECS[model_key].display_name,
                "lowest_label_agreement": lowest,
                "phenomena": names,
            }
        )
    means = (
        subset.groupby("phenomenon", sort=False)["label_agreement"].mean().reset_index()
    )
    lowest_mean = float(means["label_agreement"].min())
    mean_names = means.loc[np.isclose(means["label_agreement"], lowest_mean), "phenomenon"].tolist()
    return {
        "arm": arm,
        "criterion": (
            "Lowest label agreement. Agreement is the share of pairs whose original and "
            "rewritten sentences receive the same predicted class. The mean is taken across "
            "the models that were actually scored. A tie within floating-point tolerance lists every tied phenomenon."
        ),
        "lowest_mean_label_agreement": {"value": lowest_mean, "phenomena": mean_names},
        "by_model": per_model,
    }


def plot_grouped_bars(
    summary: pd.DataFrame,
    value: str,
    ylabel: str,
    title: str,
    path: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    subset = summary.loc[(summary["arm"] == "corpus") & (summary["phenomenon"] != "__all__")].copy()
    phenomena = [name for name in PHENOMENA if name in set(subset["phenomenon"])]
    models = list(dict.fromkeys(subset["model_key"]))
    if not phenomena or not models:
        raise RuntimeError(f"Cannot plot {title}: no corpus rows.")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9.4, 4.8))
    positions = np.arange(len(phenomena))
    width = 0.8 / len(models)
    for offset, model_key in enumerate(models):
        model_rows = subset.loc[subset["model_key"] == model_key].set_index("phenomenon")
        values = [float(model_rows.loc[name, value]) for name in phenomena]
        axis.bar(
            positions + (offset - (len(models) - 1) / 2) * width,
            values,
            width,
            label=MODEL_SPECS[model_key].display_name,
            color=MODEL_COLORS[model_key],
        )
    axis.set_xticks(positions)
    axis.set_xticklabels([name.replace("_", "\n") for name in phenomena])
    if ylim is not None:
        axis.set_ylim(*ylim)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_flip_heatmap(scored: pd.DataFrame, model_key: str, path: Path) -> None:
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for original, modified in zip(scored["pred_original"], scored["pred_modified"]):
        matrix[LABELS.index(original), LABELS.index(modified)] += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(LABELS),
        yticklabels=list(LABELS),
        ax=axis,
        square=True,
    )
    axis.set_xlabel("Prediction on rewritten test sentence")
    axis.set_ylabel("Prediction on original test sentence")
    axis.set_title(f"{MODEL_SPECS[model_key].display_name} robustness flips")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_outputs(
    summary: pd.DataFrame,
    by_sentiment: pd.DataFrame,
    curated_predictions: pd.DataFrame,
    corpus_predictions: pd.DataFrame,
    report: dict,
) -> dict[str, str]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_csv": REPORT_DIR / "robustness_summary.csv",
        "by_sentiment_csv": REPORT_DIR / "robustness_by_sentiment.csv",
        "curated_predictions_csv": REPORT_DIR / "curated_predictions.csv",
        "corpus_predictions_csv": REPORT_DIR / "corpus_predictions.csv",
        "user_examples_csv": REPORT_DIR / "user_examples.csv",
        "agreement_figure": FIGURE_DIR / "label_agreement_by_phenomenon.png",
        "accuracy_drop_figure": FIGURE_DIR / "accuracy_drop_by_phenomenon.png",
        "probability_shift_figure": FIGURE_DIR / "probability_shift_by_phenomenon.png",
    }
    summary.to_csv(paths["summary_csv"], index=False)
    by_sentiment.to_csv(paths["by_sentiment_csv"], index=False)
    curated_predictions.to_csv(paths["curated_predictions_csv"], index=False)
    corpus_predictions.to_csv(paths["corpus_predictions_csv"], index=False)
    user_rows = curated_predictions.loc[curated_predictions["source"] == "user_example"]
    if len(user_rows) != len(USER_EXAMPLES) * summary["model_key"].nunique():
        raise RuntimeError("The motivating examples were not scored once per model.")
    user_rows.to_csv(paths["user_examples_csv"], index=False)
    plot_grouped_bars(
        summary,
        "label_agreement",
        "Label agreement",
        "Test-set label agreement after a meaning-preserving rewrite",
        paths["agreement_figure"],
        ylim=(0, 1),
    )
    plot_grouped_bars(
        summary,
        "accuracy_drop",
        "Accuracy drop (original minus rewritten)",
        "Change in test accuracy after a meaning-preserving rewrite",
        paths["accuracy_drop_figure"],
    )
    plot_grouped_bars(
        summary,
        "mean_total_variation",
        "Mean total variation",
        "Mean change in the three-class probability",
        paths["probability_shift_figure"],
        ylim=(0, 1),
    )
    for model_key, group in corpus_predictions.groupby("model_key", sort=False):
        figure_path = FIGURE_DIR / f"flip_heatmap_{model_key}.png"
        plot_flip_heatmap(group, model_key, figure_path)
        paths[f"flip_heatmap_{model_key}"] = figure_path
    string_paths = {key: str(path) for key, path in paths.items()}
    report["tables_and_figures"] = string_paths
    report_path = REPORT_DIR / "robustness_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    string_paths["report_json"] = str(report_path)
    return string_paths


def verify_probes() -> dict:
    """Check the word lists and count corpus hits. Does not load a model."""
    curated = load_curated()
    test_frame = load_test()
    corpus = build_corpus_pairs(test_frame)
    for family in FAMILY_MAPS:
        if int((corpus["phenomenon"] == family).sum()) == 0:
            raise RuntimeError(f"No test sentence was changed by {family}.")
    overlap = exact_overlap(curated)
    report = coverage_report(curated, corpus, overlap)
    report["test_sha256"] = file_sha256(TEST_PATH)
    report["test_rows"] = int(len(test_frame))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "probe_coverage.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["coverage_path"] = str(path)
    return report


def evaluate_robustness() -> dict:
    """Score every saved model. A model without saved weights is omitted, not invented."""
    started_at = datetime.now(timezone.utc).isoformat()
    curated = load_curated()
    test_frame = load_test()
    test_hash = file_sha256(TEST_PATH)
    corpus = build_corpus_pairs(test_frame)
    overlap = exact_overlap(curated)
    ready, missing = available_model_keys(test_hash)
    if not ready:
        raise RuntimeError("No saved model is ready for robustness scoring.\n" + "\n".join(missing))

    device, autocast_dtype = inference_device()
    texts = pd.concat([curated["original"], curated["modified"], corpus["original"], corpus["modified"]], ignore_index=True)
    summary_rows = []
    sentiment_rows = []
    curated_frames = []
    corpus_frames = []
    model_meta = []
    for model_key in ready:
        distributions, seconds, tokenizer_class = predict_distributions(
            model_key,
            texts.tolist(),
            device,
            autocast_dtype,
        )
        curated_scored = attach_predictions(curated, distributions)
        corpus_scored = attach_predictions(corpus, distributions)
        curated_scored.insert(0, "model_key", model_key)
        corpus_scored.insert(0, "model_key", model_key)
        curated_scored.insert(1, "display_name", MODEL_SPECS[model_key].display_name)
        corpus_scored.insert(1, "display_name", MODEL_SPECS[model_key].display_name)
        summary_rows.extend(summarize_arm(curated_scored, model_key, "curated"))
        summary_rows.extend(summarize_arm(corpus_scored, model_key, "corpus"))
        sentiment_rows.extend(summarize_by_sentiment(curated_scored, model_key, "curated"))
        sentiment_rows.extend(summarize_by_sentiment(corpus_scored, model_key, "corpus"))
        curated_frames.append(curated_scored)
        corpus_frames.append(corpus_scored)
        model_meta.append(
            {
                "model_key": model_key,
                "display_name": MODEL_SPECS[model_key].display_name,
                "model_name": MODEL_SPECS[model_key].model_name,
                "tokenizer_class": tokenizer_class,
                "inference_seconds": seconds,
                "unique_texts": len(distributions),
            }
        )
        if not math.isclose(
            float(curated_scored["label_agreement"].mean()),
            float((curated_scored["pred_original"] == curated_scored["pred_modified"]).mean()),
        ):
            raise RuntimeError(f"{model_key} agreement does not match its predictions.")

    summary = pd.DataFrame(summary_rows)
    by_sentiment = pd.DataFrame(sentiment_rows)
    curated_predictions = pd.concat(curated_frames, ignore_index=True)
    corpus_predictions = pd.concat(corpus_frames, ignore_index=True)
    report = {
        "task": "robustness of three-class Hinglish sentiment to spelling, slang, and informal rewrites",
        "meaning_claim": (
            "Each rewrite is produced from a closed word list, or from a hand-checked stacked example. "
            "The intended sentiment is unchanged. Corpus gold labels are the original test labels under that assumption."
        ),
        "decision_rule": "argmax of the three class probabilities",
        "probability_shift": "total variation, half the L1 distance between the original and rewritten softmax",
        "max_length": MAX_LENGTH,
        "device": device.type,
        "autocast_dtype": None if autocast_dtype is None else str(autocast_dtype).replace("torch.", ""),
        "test_sha256": test_hash,
        "test_rows": int(len(test_frame)),
        "models_scored": model_meta,
        "models_not_scored": missing,
        "coverage": coverage_report(curated, corpus, overlap),
        "least_stable_phenomenon_corpus": lowest_agreement(summary, "corpus"),
        "least_stable_phenomenon_curated": lowest_agreement(summary, "curated"),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    report["coverage"]["model_scores_included"] = True
    write_outputs(summary, by_sentiment, curated_predictions, corpus_predictions, report)
    return report


def print_coverage(report: dict) -> None:
    print("Curated pairs:", report["curated_rows"], report["curated_by_phenomenon"])
    print("Corpus rows by phenomenon:", report["corpus_rows_by_phenomenon"])
    print("Exact overlap with splits:", {name: item["count"] for name, item in report["curated_exact_overlap_with_splits"].items()})
    print("Coverage file:", report["coverage_path"])


def print_report(report: dict) -> None:
    print("Models scored:", ", ".join(item["display_name"] for item in report["models_scored"]))
    if report["models_not_scored"]:
        print("Models not scored:")
        for line in report["models_not_scored"]:
            print(" ", line)
    print("Least stable corpus phenomenon:", report["least_stable_phenomenon_corpus"]["lowest_mean_label_agreement"])
    print("Least stable curated phenomenon:", report["least_stable_phenomenon_curated"]["lowest_mean_label_agreement"])
    print("Report:", report["tables_and_figures"]["report_json"])
