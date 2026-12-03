"""Score the three saved encoders on the untouched test split.

Each model is loaded from its own saved directory, with the tokenizer that
was saved beside it. Train and validation are not read. A model that has no
saved weights, or whose training report does not confirm that the test file
was held out, is skipped by failing the run. No score is filled in.
"""

from __future__ import annotations

import json
import math
import os
import shutil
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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from hinglish_sentiment.config import LABEL2ID, LABELS
from hinglish_sentiment.train_classifier import (
    MAX_LENGTH,
    MODEL_SPECS,
    SPLIT_DIR,
    file_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_PATH = SPLIT_DIR / "test.csv"
EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "evaluation"
LABEL_IDS = [LABEL2ID[label] for label in LABELS]
MODEL_COLORS = {"xlmr": "#1f4e79", "muril": "#c4554e", "mbert": "#2a9d8f"}
METRIC_FIELDS = (
    ("accuracy", "Accuracy"),
    ("precision_macro", "Macro precision"),
    ("recall_macro", "Macro recall"),
    ("f1_macro", "Macro F1"),
    ("f1_weighted", "Weighted F1"),
)


def load_test() -> pd.DataFrame:
    """Read the test CSV and map class names to the training label ids."""
    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"Missing {TEST_PATH}.")
    frame = pd.read_csv(TEST_PATH)
    required = {"text", "sentiment"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"test.csv is missing columns: {sorted(missing)}")
    if frame["text"].isna().any() or frame["sentiment"].isna().any():
        raise RuntimeError("test.csv has missing text or sentiment.")
    frame = frame.copy()
    frame["sentiment"] = frame["sentiment"].str.strip().str.lower()
    unknown = sorted(set(frame["sentiment"]) - set(LABEL2ID))
    if unknown:
        raise RuntimeError(f"test.csv has unexpected labels: {unknown}")
    if list(LABELS) != ["negative", "neutral", "positive"]:
        raise RuntimeError(f"Label order changed unexpectedly: {LABELS}")
    frame["label"] = frame["sentiment"].map(LABEL2ID).astype(int)
    return frame


def require_saved_model(model_key: str, test_hash: str) -> dict:
    """Refuse to score a model that was not saved from a held-out training run."""
    spec = MODEL_SPECS[model_key]
    if not spec.report_path.is_file():
        raise FileNotFoundError(
            f"Missing {spec.report_path}. Finish training {spec.display_name} before scoring the test split."
        )
    report = json.loads(spec.report_path.read_text(encoding="utf-8"))
    if report.get("test_used_for_training_or_tuning") is not False:
        raise RuntimeError(f"{spec.display_name} report does not confirm that the test split was held out.")
    trained_hash = (report.get("source_sha256") or {}).get("test")
    if trained_hash != test_hash:
        raise RuntimeError(
            f"{spec.display_name} was trained against a different test.csv hash: {trained_hash}."
        )
    weights = spec.model_dir / "model.safetensors"
    config_path = spec.model_dir / "config.json"
    if not weights.is_file() or weights.stat().st_size < 1_000_000:
        raise RuntimeError(f"{spec.display_name} weights are missing: {weights}")
    if not config_path.is_file():
        raise RuntimeError(f"{spec.display_name} config is missing: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    label_count = config.get("num_labels")
    if label_count is None:
        label_count = len(config.get("id2label") or {})
    if int(label_count) != 3:
        raise RuntimeError(f"{spec.display_name} was not saved as a three-class model.")
    saved_map = {str(key).lower(): int(value) for key, value in (config.get("label2id") or {}).items()}
    if saved_map != {"negative": 0, "neutral": 1, "positive": 2}:
        raise RuntimeError(f"{spec.display_name} label map is {saved_map}.")
    return report


def inference_device() -> tuple[torch.device, torch.dtype | None]:
    """Use the same reduced precision the training loop used on this machine."""
    if torch.cuda.is_available():
        ampere_or_newer = torch.cuda.get_device_capability(0)[0] >= 8
        dtype = torch.bfloat16 if ampere_or_newer else torch.float16
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), None


def predict(
    model_key: str,
    texts: list[str],
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> tuple[np.ndarray, float, str]:
    """Predict class ids with the tokenizer saved next to this model."""
    spec = MODEL_SPECS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(spec.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(spec.model_dir, local_files_only=True)
    model.to(device)
    model.eval()
    if getattr(tokenizer, "name_or_path", None) in (None, ""):
        raise RuntimeError(f"{spec.display_name} tokenizer has no name.")

    batch_size = 16
    predicted: list[int] = []
    started = time.time()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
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
        predicted.extend(logits.argmax(dim=-1).cpu().tolist())
    seconds = round(time.time() - started, 1)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    if len(predicted) != len(texts):
        raise RuntimeError(f"{spec.display_name} returned {len(predicted)} predictions for {len(texts)} rows.")
    print(f"{spec.display_name}: predicted {len(predicted)} test rows in {seconds} seconds.", flush=True)
    return np.asarray(predicted, dtype=int), seconds, type(tokenizer).__name__


def score_predictions(model_key: str, gold: np.ndarray, predicted: np.ndarray, seconds: float, tokenizer_class: str, training_report: dict) -> dict:
    """Compute the test metrics from one prediction vector."""
    spec = MODEL_SPECS[model_key]
    if not set(np.unique(predicted)).issubset(set(LABEL_IDS)):
        raise RuntimeError(f"{spec.display_name} predicted labels outside 0, 1, 2.")
    labels = list(LABELS)
    matrix = confusion_matrix(gold, predicted, labels=LABEL_IDS)
    accuracy = float(accuracy_score(gold, predicted))
    if not math.isclose(accuracy, float(matrix.trace() / matrix.sum()), rel_tol=0, abs_tol=1e-12):
        raise RuntimeError(f"{spec.display_name} accuracy does not match its confusion matrix.")

    per_precision = precision_score(gold, predicted, labels=LABEL_IDS, average=None, zero_division=0)
    per_recall = recall_score(gold, predicted, labels=LABEL_IDS, average=None, zero_division=0)
    per_f1 = f1_score(gold, predicted, labels=LABEL_IDS, average=None, zero_division=0)
    report = classification_report(
        gold,
        predicted,
        labels=LABEL_IDS,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    scored = {
        "model_key": model_key,
        "display_name": spec.display_name,
        "model_name": spec.model_name,
        "saved_model_dir": str(spec.model_dir),
        "tokenizer_class": tokenizer_class,
        "n_test": int(len(gold)),
        "accuracy": accuracy,
        "precision_macro": float(precision_score(gold, predicted, labels=LABEL_IDS, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(gold, predicted, labels=LABEL_IDS, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(gold, predicted, labels=LABEL_IDS, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(gold, predicted, labels=LABEL_IDS, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(gold, predicted, labels=LABEL_IDS, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(gold, predicted, labels=LABEL_IDS, average="weighted", zero_division=0)),
        "per_class": [],
        "confusion_matrix": matrix.astype(int).tolist(),
        "inference_seconds": seconds,
        "selected_epoch_by_validation_loss": training_report.get("best_epoch"),
    }
    supports = matrix.sum(axis=1)
    for index, label in enumerate(labels):
        report_row = report[label]
        if not math.isclose(float(report_row["precision"]), float(per_precision[index]), abs_tol=1e-9):
            raise RuntimeError(f"{spec.display_name} {label} precision disagreed across sklearn calls.")
        if not math.isclose(float(report_row["f1-score"]), float(per_f1[index]), abs_tol=1e-9):
            raise RuntimeError(f"{spec.display_name} {label} F1 disagreed across sklearn calls.")
        scored["per_class"].append(
            {
                "label": label,
                "precision": float(per_precision[index]),
                "recall": float(per_recall[index]),
                "f1": float(per_f1[index]),
                "support": int(supports[index]),
            }
        )
    if not math.isclose(scored["f1_macro"], float(report["macro avg"]["f1-score"]), abs_tol=1e-9):
        raise RuntimeError(f"{spec.display_name} macro F1 disagreed across sklearn calls.")
    if not math.isclose(scored["f1_weighted"], float(report["weighted avg"]["f1-score"]), abs_tol=1e-9):
        raise RuntimeError(f"{spec.display_name} weighted F1 disagreed across sklearn calls.")
    return scored


def plot_confusion(matrix: np.ndarray, title: str, path: Path, normalize: bool) -> None:
    counts = np.asarray(matrix, dtype=int)
    if normalize:
        row_sums = counts.sum(axis=1, keepdims=True).astype(float)
        if np.any(row_sums == 0):
            raise RuntimeError(f"Cannot row-normalize {title}: a gold class has no test rows.")
        display = counts.astype(float) / row_sums
        annotation_format = ".2f"
    else:
        display = counts
        annotation_format = "d"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    sns.heatmap(
        display,
        annot=True,
        fmt=annotation_format,
        cmap="Blues",
        xticklabels=list(LABELS),
        yticklabels=list(LABELS),
        ax=axis,
        square=True,
        cbar=True,
    )
    axis.set_xlabel("Predicted sentiment")
    axis.set_ylabel("Gold sentiment")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion_panel(results: list[dict], path: Path, normalize: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    for axis, result in zip(axes, results):
        counts = np.asarray(result["confusion_matrix"], dtype=int)
        if normalize:
            display = counts.astype(float) / counts.sum(axis=1, keepdims=True)
            annotation_format = ".2f"
        else:
            display = counts
            annotation_format = "d"
        sns.heatmap(
            display,
            annot=True,
            fmt=annotation_format,
            cmap="Blues",
            xticklabels=list(LABELS),
            yticklabels=list(LABELS),
            ax=axis,
            square=True,
            cbar=True,
        )
        axis.set_xlabel("Predicted sentiment")
        axis.set_ylabel("Gold sentiment")
        kind = "row-normalized" if normalize else "counts"
        axis.set_title(f"{result['display_name']} ({kind})")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_overall_bars(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    positions = np.arange(len(METRIC_FIELDS))
    width = 0.24
    for offset, result in enumerate(results):
        values = [result[field] for field, _name in METRIC_FIELDS]
        axis.bar(
            positions + (offset - 1) * width,
            values,
            width,
            label=result["display_name"],
            color=MODEL_COLORS[result["model_key"]],
        )
    axis.set_xticks(positions)
    axis.set_xticklabels([name for _field, name in METRIC_FIELDS], rotation=12)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Test-set scores by model")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_per_class_f1(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.6, 4.6))
    positions = np.arange(len(LABELS))
    width = 0.24
    for offset, result in enumerate(results):
        values = [row["f1"] for row in result["per_class"]]
        axis.bar(
            positions + (offset - 1) * width,
            values,
            width,
            label=result["display_name"],
            color=MODEL_COLORS[result["model_key"]],
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(list(LABELS))
    axis.set_ylim(0, 1)
    axis.set_xlabel("Gold sentiment")
    axis.set_ylabel("F1")
    axis.set_title("Test per-class F1")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_f1_heatmap(results: list[dict], path: Path) -> None:
    grid = np.asarray([[row["f1"] for row in result["per_class"]] for result in results], dtype=float)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.2, 3.8))
    sns.heatmap(
        grid,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=list(LABELS),
        yticklabels=[result["display_name"] for result in results],
        ax=axis,
    )
    axis.set_xlabel("Sentiment class")
    axis.set_ylabel("Model")
    axis.set_title("Test per-class F1")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def class_with_lowest(rows: list[dict], field: str) -> dict:
    lowest = min(row[field] for row in rows)
    names = [row["label"] for row in rows if math.isclose(row[field], lowest, rel_tol=0, abs_tol=1e-12)]
    return {"value": lowest, "labels": names, "field": field}


def identify_hardest_class(results: list[dict]) -> dict:
    """The hardest class is the gold label with the lowest mean test F1."""
    means = []
    for label_index, label in enumerate(LABELS):
        f1_values = [result["per_class"][label_index]["f1"] for result in results]
        recall_values = [result["per_class"][label_index]["recall"] for result in results]
        means.append(
            {
                "label": label,
                "mean_f1": float(np.mean(f1_values)),
                "mean_recall": float(np.mean(recall_values)),
                "f1_by_model": {
                    result["display_name"]: result["per_class"][label_index]["f1"] for result in results
                },
                "support": int(results[0]["per_class"][label_index]["support"]),
            }
        )
    hardest = class_with_lowest(means, "mean_f1")
    per_model = []
    for result in results:
        choice = class_with_lowest(result["per_class"], "f1")
        per_model.append(
            {
                "display_name": result["display_name"],
                "lowest_f1": choice["value"],
                "labels": choice["labels"],
            }
        )

    summed = np.sum([np.asarray(result["confusion_matrix"], dtype=int) for result in results], axis=0)
    hardest_index = LABELS.index(hardest["labels"][0]) if len(hardest["labels"]) == 1 else None
    confused_with = None
    if hardest_index is not None:
        row = summed[hardest_index].copy()
        row[hardest_index] = 0
        other_index = int(np.argmax(row))
        confused_with = {
            "gold": LABELS[hardest_index],
            "most_common_wrong_prediction": LABELS[other_index],
            "count_summed_across_models": int(row[other_index]),
            "note": "Counts are added across the three models, so one test sentence can contribute up to three errors.",
        }
    return {
        "criterion": (
            "Lowest mean per-class F1 on the test set, averaged across XLM-RoBERTa, MuRIL, and mBERT. "
            "A tie within 1e-12 lists every tied class."
        ),
        "by_mean_f1": means,
        "hardest": hardest,
        "hardest_by_model": per_model,
        "pooled_confusion_for_hardest_class": confused_with,
    }


def write_tables(results: list[dict], predictions: pd.DataFrame) -> dict[str, str]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    overall = pd.DataFrame(
        [
            {
                "model_key": result["model_key"],
                "display_name": result["display_name"],
                "model_name": result["model_name"],
                "n_test": result["n_test"],
                "accuracy": result["accuracy"],
                "precision_macro": result["precision_macro"],
                "recall_macro": result["recall_macro"],
                "f1_macro": result["f1_macro"],
                "precision_weighted": result["precision_weighted"],
                "recall_weighted": result["recall_weighted"],
                "f1_weighted": result["f1_weighted"],
                "inference_seconds": result["inference_seconds"],
            }
            for result in results
        ]
    )
    per_class_rows = []
    confusion_rows = []
    for result in results:
        for row in result["per_class"]:
            per_class_rows.append(
                {
                    "model_key": result["model_key"],
                    "display_name": result["display_name"],
                    "label": row["label"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1": row["f1"],
                    "support": row["support"],
                }
            )
        matrix = np.asarray(result["confusion_matrix"], dtype=float)
        proportions = matrix / matrix.sum(axis=1, keepdims=True)
        for gold_index, gold in enumerate(LABELS):
            for predicted_index, predicted_label in enumerate(LABELS):
                confusion_rows.append(
                    {
                        "model_key": result["model_key"],
                        "display_name": result["display_name"],
                        "gold": gold,
                        "predicted": predicted_label,
                        "count": int(matrix[gold_index, predicted_index]),
                        "row_proportion": float(proportions[gold_index, predicted_index]),
                    }
                )
    paths = {
        "overall_metrics_csv": EVAL_DIR / "overall_metrics.csv",
        "per_class_metrics_csv": EVAL_DIR / "per_class_metrics.csv",
        "confusion_matrices_csv": EVAL_DIR / "confusion_matrices.csv",
        "predictions_csv": EVAL_DIR / "test_predictions.csv",
    }
    overall.to_csv(paths["overall_metrics_csv"], index=False)
    pd.DataFrame(per_class_rows).to_csv(paths["per_class_metrics_csv"], index=False)
    pd.DataFrame(confusion_rows).to_csv(paths["confusion_matrices_csv"], index=False)
    predictions.to_csv(paths["predictions_csv"], index=False)
    return {key: str(path) for key, path in paths.items()}


def write_figures(results: list[dict]) -> dict[str, str]:
    paths = {}
    for result in results:
        matrix = np.asarray(result["confusion_matrix"])
        count_path = FIGURE_DIR / f"confusion_{result['model_key']}.png"
        normal_path = FIGURE_DIR / f"confusion_{result['model_key']}_normalized.png"
        plot_confusion(matrix, f"{result['display_name']} test confusion matrix", count_path, normalize=False)
        plot_confusion(
            matrix,
            f"{result['display_name']} test confusion matrix, row-normalized",
            normal_path,
            normalize=True,
        )
        paths[f"confusion_{result['model_key']}"] = str(count_path)
        paths[f"confusion_{result['model_key']}_normalized"] = str(normal_path)
    panel = FIGURE_DIR / "confusion_matrices.png"
    panel_normal = FIGURE_DIR / "confusion_matrices_normalized.png"
    overall = FIGURE_DIR / "overall_metric_comparison.png"
    per_class = FIGURE_DIR / "per_class_f1_comparison.png"
    heatmap = FIGURE_DIR / "per_class_f1_heatmap.png"
    plot_confusion_panel(results, panel, normalize=False)
    plot_confusion_panel(results, panel_normal, normalize=True)
    plot_overall_bars(results, overall)
    plot_per_class_f1(results, per_class)
    plot_f1_heatmap(results, heatmap)
    paths.update(
        {
            "confusion_panel": str(panel),
            "confusion_panel_normalized": str(panel_normal),
            "overall_metric_comparison": str(overall),
            "per_class_f1_comparison": str(per_class),
            "per_class_f1_heatmap": str(heatmap),
        }
    )
    return paths


def evaluate_test() -> dict:
    """Score XLM-RoBERTa, MuRIL, and mBERT. Missing results stop the run."""
    started_at = datetime.now(timezone.utc).isoformat()
    frame = load_test()
    test_hash = file_sha256(TEST_PATH)
    gold = frame["label"].to_numpy()
    device, autocast_dtype = inference_device()
    print(
        f"Test rows: {len(frame)}. Device: {device.type}. "
        f"Autocast: {None if autocast_dtype is None else str(autocast_dtype).replace('torch.', '')}.",
        flush=True,
    )

    results = []
    prediction_columns = {"row_index": np.arange(len(frame)), "gold": frame["sentiment"].tolist()}
    for model_key in ("xlmr", "muril", "mbert"):
        training_report = require_saved_model(model_key, test_hash)
        predicted, seconds, tokenizer_class = predict(
            model_key,
            frame["text"].tolist(),
            device,
            autocast_dtype,
        )
        result = score_predictions(model_key, gold, predicted, seconds, tokenizer_class, training_report)
        results.append(result)
        prediction_columns[model_key] = [LABELS[index] for index in predicted]

    predictions = pd.DataFrame(prediction_columns)
    hardest = identify_hardest_class(results)
    tables = write_tables(results, predictions)
    figures = write_figures(results)
    summary = {
        "task": "three-class Hinglish sentiment",
        "split": "test",
        "test_csv": str(TEST_PATH),
        "test_sha256": test_hash,
        "test_rows": int(len(frame)),
        "label2id": dict(LABEL2ID),
        "max_length": MAX_LENGTH,
        "decision_rule": "argmax of the three class logits",
        "device": device.type,
        "autocast_dtype": None if autocast_dtype is None else str(autocast_dtype).replace("torch.", ""),
        "train_and_validation_loaded": False,
        "metrics_computed_by": "sklearn",
        "models": results,
        "hardest_class": hardest,
        "tables": tables,
        "figures": figures,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = EVAL_DIR / "test_evaluation.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIGURE_DIR / "confusion_matrices.png", results_dir / "confusion_matrix.png")
    shutil.copy2(FIGURE_DIR / "overall_metric_comparison.png", results_dir / "model_comparison.png")
    shutil.copy2(EVAL_DIR / "overall_metrics.csv", results_dir / "evaluation_report.csv")
    return summary


def print_summary(summary: dict) -> None:
    print("Test rows:", summary["test_rows"])
    print("Test SHA-256:", summary["test_sha256"])
    print("Train and validation loaded:", summary["train_and_validation_loaded"])
    print()
    for result in summary["models"]:
        print(result["display_name"], result["model_name"])
        print(f"  Accuracy: {result['accuracy']:.4f}")
        print(f"  Macro precision: {result['precision_macro']:.4f}")
        print(f"  Macro recall: {result['recall_macro']:.4f}")
        print(f"  Macro F1: {result['f1_macro']:.4f}")
        print(f"  Weighted F1: {result['f1_weighted']:.4f}")
        for row in result["per_class"]:
            print(
                f"  {row['label']}: precision {row['precision']:.4f}, "
                f"recall {row['recall']:.4f}, F1 {row['f1']:.4f}, support {row['support']}"
            )
    print()
    hardest = summary["hardest_class"]
    print("Hardest class criterion:", hardest["criterion"])
    print("Hardest class:", hardest["hardest"])
    print("Wrote", summary["summary_path"])
