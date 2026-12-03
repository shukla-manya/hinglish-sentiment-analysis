"""Paired robustness set drawn only from the untouched test split.

Each rewrite is one phenomenon: spelling, abbreviation, slang, repeated
characters, or casual typing. The gold label is copied from the test row and
is never edited. Transformed sentences are not written back into train.csv.

A pair is scored only after verification_status is pass. Pending and failed
pairs stay in the file so the review can be checked.
"""

from __future__ import annotations

import json
import os
import re
import shutil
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
from sklearn.metrics import accuracy_score, f1_score

from hinglish_sentiment.config import LABEL2ID, LABELS
from hinglish_sentiment.evaluate_test import TEST_PATH, inference_device, require_saved_model
from hinglish_sentiment.robustness import predict_distributions
from hinglish_sentiment.train_classifier import MODEL_SPECS, SPLIT_DIR, file_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAIR_PATH = PROJECT_ROOT / "data" / "robustness" / "robustness_test_pairs.csv"
REPORT_DIR = PROJECT_ROOT / "outputs" / "robustness"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "robustness"
RANDOM_SEED = 42
PER_CELL = 8
TYPES = (
    "spelling_variation",
    "informal_abbreviation",
    "hinglish_slang",
    "repeated_characters",
    "casual_typing",
)
MODEL_COLORS = {"xlmr": "#1f4e79", "muril": "#c4554e", "mbert": "#2a9d8f"}
CHECKLIST = (
    "same test row",
    "gold label copied unchanged",
    "edit stays inside the named type",
    "proposition and sentiment unchanged",
)

SPELLING = {
    "achha": "accha",
    "acchi": "achi",
    "theek": "thik",
    "bohot": "bahut",
    "bohut": "bahut",
    "bahot": "bahut",
    "nahin": "nahi",
    "zyada": "jyada",
    "jyada": "zyada",
    "shayad": "shayed",
    "shayed": "shayad",
    "zaroor": "zarur",
    "zarur": "zaroor",
}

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

SLANG = {
    "yaar": "yr",
    "yrr": "yr",
    "bhaiya": "bhai",
    "arre": "arey",
    "arey": "arre",
    "jhakas": "jhakaas",
    "jhakaas": "jhakas",
    "ekdam": "ekdum",
    "ekdum": "ekdam",
    "bindass": "bindaas",
    "bindaas": "bindass",
    "bekar": "bekaar",
    "bekaar": "bekar",
    "bakwas": "bakwaas",
    "bakwaas": "bakwas",
}

NEGATION_LEMMA = {
    "nahi": "nahi",
    "nahin": "nahi",
    "nhi": "nahi",
    "not": "not",
    "never": "never",
    "mat": "mat",
    "dont": "dont",
    "don't": "dont",
}
WORD_RE = re.compile(r"[A-Za-z']+")
CASUAL_WORD = {"you": "u", "please": "plz", "okay": "ok"}


def word_pattern(mapping: dict[str, str]) -> re.Pattern[str]:
    pieces = sorted((re.escape(word) for word in mapping), key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z])(" + "|".join(pieces) + r")(?![A-Za-z])", re.IGNORECASE)


def replace_words(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    pattern = word_pattern(mapping)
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


def repeat_last_letter(text: str) -> tuple[str, int]:
    """Lengthen the last letter of the final alphabetic word of four or more letters."""
    matches = list(re.finditer(r"[A-Za-z]{4,}", text))
    if not matches:
        return text, 0
    match = matches[-1]
    word = match.group(0)
    if len(set(word.lower())) == 1:
        return text, 0
    stretched = word + word[-1] * 2
    return text[: match.start()] + stretched + text[match.end() :], 1


def casual_typing(text: str) -> tuple[str, int]:
    """Lowercase, drop terminal punctuation, and use a few chat abbreviations."""
    lowered = text.lower()
    stripped = re.sub(r"[,.!?;:\"“”]+", "", lowered)
    rewritten, replacements = replace_words(stripped, CASUAL_WORD)
    collapsed = re.sub(r"\s+", " ", rewritten).strip()
    changed = int(collapsed != text)
    return collapsed, replacements + changed


TRANSFORMS = {
    "spelling_variation": lambda text: replace_words(text, SPELLING),
    "informal_abbreviation": lambda text: replace_words(text, ABBREVIATION),
    "hinglish_slang": lambda text: replace_words(text, SLANG),
    "repeated_characters": repeat_last_letter,
    "casual_typing": casual_typing,
}


def negation_lemmas(text: str) -> list[str]:
    lemmas = []
    for token in WORD_RE.findall(text.lower()):
        if token in NEGATION_LEMMA:
            lemmas.append(NEGATION_LEMMA[token])
    return lemmas


def eligible(text: str) -> bool:
    words = WORD_RE.findall(text)
    letters = len(re.findall(r"[A-Za-z]", text))
    return 4 <= len(words) <= 28 and letters >= 20 and letters / max(len(text), 1) >= 0.55


def automatic_safety(original: str, modified: str) -> str | None:
    """Return a rejection reason for edits that cannot preserve the proposition."""
    if not modified or modified == original:
        return "no visible change"
    if not (0.6 <= len(modified) / max(len(original), 1) <= 1.6):
        return "length changed too much"
    if negation_lemmas(original) != negation_lemmas(modified):
        return "negation changed"
    return None


def load_test_frame() -> pd.DataFrame:
    frame = pd.read_csv(TEST_PATH)
    if list(frame.columns[:2]) != ["text", "sentiment"] and not {"text", "sentiment"} <= set(frame.columns):
        raise RuntimeError("test.csv is missing text or sentiment.")
    frame = frame.copy()
    frame["sentiment"] = frame["sentiment"].str.strip().str.lower()
    frame["row_index"] = np.arange(len(frame))
    return frame


def propose_pairs(per_cell: int = PER_CELL) -> pd.DataFrame:
    """Select paired rewrites. Every row starts unverified."""
    test = load_test_frame()
    used: set[int] = set()
    rows = []
    rng = np.random.default_rng(RANDOM_SEED)
    pools: dict[str, list[pd.Series]] = {}
    for sentiment in LABELS:
        group = test.loc[test["sentiment"] == sentiment]
        keep = []
        seen_text = set()
        for record in group.itertuples(index=False):
            text = str(record.text)
            if text in seen_text or not eligible(text):
                continue
            seen_text.add(text)
            keep.append(record)
        order = rng.permutation(len(keep))
        pools[sentiment] = [keep[int(index)] for index in order]

    for phenomenon in ("hinglish_slang", "spelling_variation", "informal_abbreviation", "repeated_characters", "casual_typing"):
        transform = TRANSFORMS[phenomenon]
        for sentiment in LABELS:
            taken = 0
            for record in pools[sentiment]:
                if int(record.row_index) in used:
                    continue
                modified, replacements = transform(str(record.text))
                reason = automatic_safety(str(record.text), modified)
                if reason is not None or replacements < 1:
                    continue
                used.add(int(record.row_index))
                rows.append(
                    {
                        "pair_id": f"{phenomenon[:3]}-{sentiment[:3]}-{taken + 1:02d}",
                        "test_row_index": int(record.row_index),
                        "sentiment": sentiment,
                        "phenomenon": phenomenon,
                        "original": str(record.text),
                        "modified": modified,
                        "n_replacements": int(replacements),
                        "verification_status": "pending",
                        "verification_checklist": "",
                        "verification_note": "",
                    }
                )
                taken += 1
                if taken >= per_cell:
                    break
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No robustness candidates could be built from the test split.")
    if frame["test_row_index"].duplicated().any():
        raise RuntimeError("A test sentence was reused across robustness pairs.")
    if frame["pair_id"].duplicated().any():
        raise RuntimeError("Robustness pair ids are not unique.")
    return frame


def write_candidates(frame: pd.DataFrame) -> Path:
    PAIR_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PAIR_PATH, index=False)
    return PAIR_PATH


def load_pairs() -> pd.DataFrame:
    if not PAIR_PATH.is_file():
        raise FileNotFoundError(f"Missing {PAIR_PATH}.")
    frame = pd.read_csv(PAIR_PATH)
    required = {
        "pair_id",
        "test_row_index",
        "sentiment",
        "phenomenon",
        "original",
        "modified",
        "verification_status",
        "verification_note",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Robustness pairs are missing columns: {sorted(missing)}")
    return frame


def verified_pairs(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return pairs a reviewer accepted. Pending rows are not scored."""
    frame = load_pairs() if frame is None else frame
    if (frame["verification_status"] == "pending").any():
        raise RuntimeError("Robustness pairs are still pending review. Do not score them.")
    accepted = frame.loc[frame["verification_status"] == "pass"].copy()
    if accepted.empty:
        raise RuntimeError("No robustness pair passed review.")
    if accepted["verification_note"].fillna("").str.strip().eq("").any():
        raise RuntimeError("A passed pair has no verification note.")
    if set(accepted["sentiment"]) - set(LABELS):
        raise RuntimeError("A passed pair has a sentiment outside the three classes.")
    if set(accepted["phenomenon"]) - set(TYPES):
        raise RuntimeError("A passed pair has an unknown phenomenon.")
    test = load_test_frame().set_index("row_index")
    for record in accepted.itertuples(index=False):
        source = test.loc[int(record.test_row_index)]
        if str(source["text"]) != record.original or str(source["sentiment"]) != record.sentiment:
            raise RuntimeError(f"{record.pair_id} does not match its untouched test row.")
        if record.original == record.modified:
            raise RuntimeError(f"{record.pair_id} does not change the sentence.")
        if negation_lemmas(record.original) != negation_lemmas(record.modified):
            raise RuntimeError(f"{record.pair_id} changes negation.")
    train_text = set(pd.read_csv(SPLIT_DIR / "train.csv", usecols=["text"])["text"].astype(str))
    leaked = sorted(set(accepted["original"]) & train_text)
    if leaked:
        raise RuntimeError(f"{len(leaked)} robustness originals also appear in train.csv.")
    leaked_modified = sorted(set(accepted["modified"]) & train_text)
    if leaked_modified:
        raise RuntimeError("A transformed sentence already appears in train.csv.")
    return accepted


def score_split(gold: list[str], predicted: list[str]) -> dict[str, float]:
    labels = list(LABELS)
    return {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, labels=labels, average="macro", zero_division=0)),
        "n": int(len(gold)),
    }


def evaluate_verified() -> dict:
    """Score clean and rewritten pairs. This function does not train."""
    if PAIR_PATH.resolve() == (SPLIT_DIR / "train.csv").resolve():
        raise RuntimeError("The robustness file must not be the training split.")
    accepted = verified_pairs()
    test_hash = file_sha256(TEST_PATH)
    ready = []
    missing = []
    for model_key in ("xlmr", "muril", "mbert"):
        try:
            require_saved_model(model_key, test_hash)
        except (FileNotFoundError, RuntimeError) as error:
            missing.append(f"{MODEL_SPECS[model_key].display_name}: {error}")
        else:
            ready.append(model_key)
    if missing or len(ready) != 3:
        raise RuntimeError(
            "All three saved models are required before naming the most robust model.\n" + "\n".join(missing)
        )

    device, autocast_dtype = inference_device()
    texts = pd.concat([accepted["original"], accepted["modified"]], ignore_index=True).tolist()
    summary_rows = []
    type_rows = []
    prediction_frames = []
    for model_key in ready:
        distributions, seconds, tokenizer_class = predict_distributions(
            model_key,
            texts,
            device,
            autocast_dtype,
        )
        clean_pred = [LABELS[int(np.argmax(distributions[text]))] for text in accepted["original"]]
        noisy_pred = [LABELS[int(np.argmax(distributions[text]))] for text in accepted["modified"]]
        gold = accepted["sentiment"].tolist()
        clean = score_split(gold, clean_pred)
        noisy = score_split(gold, noisy_pred)
        summary_rows.append(
            {
                "model_key": model_key,
                "display_name": MODEL_SPECS[model_key].display_name,
                "model_name": MODEL_SPECS[model_key].model_name,
                "tokenizer_class": tokenizer_class,
                "n": clean["n"],
                "clean_accuracy": clean["accuracy"],
                "noisy_accuracy": noisy["accuracy"],
                "accuracy_drop": clean["accuracy"] - noisy["accuracy"],
                "clean_macro_f1": clean["macro_f1"],
                "noisy_macro_f1": noisy["macro_f1"],
                "macro_f1_drop": clean["macro_f1"] - noisy["macro_f1"],
                "inference_seconds": seconds,
            }
        )
        scored = accepted.copy()
        scored.insert(0, "model_key", model_key)
        scored["pred_clean"] = clean_pred
        scored["pred_noisy"] = noisy_pred
        prediction_frames.append(scored)
        for phenomenon in TYPES:
            mask = accepted["phenomenon"] == phenomenon
            if int(mask.sum()) == 0:
                continue
            part_gold = accepted.loc[mask, "sentiment"].tolist()
            part_clean = score_split(part_gold, [label for label, keep in zip(clean_pred, mask) if keep])
            part_noisy = score_split(part_gold, [label for label, keep in zip(noisy_pred, mask) if keep])
            type_rows.append(
                {
                    "model_key": model_key,
                    "display_name": MODEL_SPECS[model_key].display_name,
                    "phenomenon": phenomenon,
                    "n": part_clean["n"],
                    "clean_accuracy": part_clean["accuracy"],
                    "noisy_accuracy": part_noisy["accuracy"],
                    "accuracy_drop": part_clean["accuracy"] - part_noisy["accuracy"],
                    "clean_macro_f1": part_clean["macro_f1"],
                    "noisy_macro_f1": part_noisy["macro_f1"],
                    "macro_f1_drop": part_clean["macro_f1"] - part_noisy["macro_f1"],
                }
            )

    summary = pd.DataFrame(summary_rows)
    by_type = pd.DataFrame(type_rows)
    lowest_drop = float(summary["macro_f1_drop"].min())
    winners = summary.loc[np.isclose(summary["macro_f1_drop"], lowest_drop), "display_name"].tolist()
    report = {
        "task": "robustness of three-class Hinglish sentiment to verified orthographic rewrites",
        "source_split": "test",
        "test_sha256": test_hash,
        "trained_on_transformed_sentences": False,
        "gold_label_policy": "copied from the original test row and not relabeled",
        "verification": {
            "requirement": "only pairs with verification_status pass are scored",
            "checklist": list(CHECKLIST),
            "passed": int(len(accepted)),
            "failed": int((load_pairs()["verification_status"] == "fail").sum()),
            "independent_second_annotator": False,
        },
        "robustness_criterion": (
            "The most robust model is the one with the smallest drop in macro F1 "
            "from the clean sentence to its paired rewrite. A tie within floating-point "
            "tolerance lists every tied model."
        ),
        "most_robust_by_macro_f1_drop": {"value": lowest_drop, "models": winners},
        "models": summary.to_dict(orient="records"),
        "by_phenomenon": by_type.to_dict(orient="records"),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    paths = write_evaluation(summary, by_type, pd.concat(prediction_frames, ignore_index=True), report)
    report["paths"] = paths
    return report


def write_evaluation(summary: pd.DataFrame, by_type: pd.DataFrame, predictions: pd.DataFrame, report: dict) -> dict[str, str]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_csv": REPORT_DIR / "verified_clean_noisy_metrics.csv",
        "by_phenomenon_csv": REPORT_DIR / "verified_metrics_by_phenomenon.csv",
        "predictions_csv": REPORT_DIR / "verified_predictions.csv",
        "comparison_figure": FIGURE_DIR / "verified_clean_noisy_comparison.png",
        "degradation_figure": FIGURE_DIR / "verified_degradation.png",
        "phenomenon_figure": FIGURE_DIR / "verified_macro_f1_drop_by_phenomenon.png",
    }
    summary.to_csv(paths["summary_csv"], index=False)
    by_type.to_csv(paths["by_phenomenon_csv"], index=False)
    predictions.to_csv(paths["predictions_csv"], index=False)
    plot_clean_noisy(summary, paths["comparison_figure"])
    plot_degradation(summary, paths["degradation_figure"])
    plot_type_drop(by_type, paths["phenomenon_figure"])
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(paths["comparison_figure"], results_dir / "robustness_comparison.png")
    string_paths = {key: str(path) for key, path in paths.items()}
    report["paths"] = string_paths
    report_path = REPORT_DIR / "verified_robustness_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    string_paths["report_json"] = str(report_path)
    return string_paths


def plot_clean_noisy(summary: pd.DataFrame, path: Path) -> None:
    metrics = (
        ("clean_accuracy", "Clean accuracy"),
        ("noisy_accuracy", "Noisy accuracy"),
        ("clean_macro_f1", "Clean macro F1"),
        ("noisy_macro_f1", "Noisy macro F1"),
    )
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    positions = np.arange(len(metrics))
    width = 0.24
    for offset, record in enumerate(summary.itertuples(index=False)):
        values = [getattr(record, name) for name, _label in metrics]
        axis.bar(
            positions + (offset - 1) * width,
            values,
            width,
            label=record.display_name,
            color=MODEL_COLORS[record.model_key],
        )
    axis.set_xticks(positions)
    axis.set_xticklabels([label for _name, label in metrics], rotation=10)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Clean and rewritten test pairs")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_degradation(summary: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.4, 4.6))
    positions = np.arange(len(summary))
    width = 0.36
    axis.bar(positions - width / 2, summary["accuracy_drop"], width, label="Accuracy drop", color="#1f4e79")
    axis.bar(positions + width / 2, summary["macro_f1_drop"], width, label="Macro F1 drop", color="#c4554e")
    axis.axhline(0, color="#444444", linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels(summary["display_name"])
    axis.set_ylabel("Clean score minus rewritten score")
    axis.set_title("Performance drop on verified rewrites")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_type_drop(by_type: pd.DataFrame, path: Path) -> None:
    phenomena = [name for name in TYPES if name in set(by_type["phenomenon"])]
    models = list(dict.fromkeys(by_type["model_key"]))
    grid = np.zeros((len(models), len(phenomena)))
    for row_index, model_key in enumerate(models):
        model_rows = by_type.loc[by_type["model_key"] == model_key].set_index("phenomenon")
        for column_index, phenomenon in enumerate(phenomena):
            grid[row_index, column_index] = float(model_rows.loc[phenomenon, "macro_f1_drop"])
    figure, axis = plt.subplots(figsize=(9.6, 3.8))
    sns.heatmap(
        grid,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        center=0,
        xticklabels=[name.replace("_", "\n") for name in phenomena],
        yticklabels=[MODEL_SPECS[model_key].display_name for model_key in models],
        ax=axis,
    )
    axis.set_xlabel("Rewrite type")
    axis.set_ylabel("Model")
    axis.set_title("Macro F1 drop on verified rewrites")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def print_proposal(frame: pd.DataFrame) -> None:
    print("Candidates:", len(frame))
    print(frame.groupby(["phenomenon", "sentiment"]).size().to_string())
    print("Wrote", PAIR_PATH)
