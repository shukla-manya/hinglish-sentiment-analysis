"""Compare XLM-RoBERTa, MuRIL, and mBERT from their saved training reports.

This module does not train, does not load the test split, and does not fill in
a score that is missing from a report.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hinglish_sentiment.train_classifier import EPOCHS, MODEL_SPECS, REPORT_DIR

COMPARISON_PATH = REPORT_DIR / "architecture_comparison.json"
FIGURE_PATH = REPORT_DIR.parent / "figures" / "training" / "architecture_comparison.png"

SHARED_SETTINGS = (
    "max_length",
    "epochs",
    "learning_rate",
    "requested_batch_size",
    "seed",
    "optimizer",
    "lr_scheduler_type",
    "warmup_steps",
    "weight_decay",
    "metric_for_best_model",
)

COLORS = {"xlmr": "#1f4e79", "muril": "#c4554e", "mbert": "#2a9d8f"}


def load_report(model_key: str) -> dict:
    spec = MODEL_SPECS[model_key]
    if not spec.report_path.is_file():
        raise FileNotFoundError(
            f"Missing {spec.report_path}. Train {spec.display_name} before comparing."
        )
    report = json.loads(spec.report_path.read_text(encoding="utf-8"))
    history = report.get("validation_history") or []
    if len(history) < EPOCHS:
        raise RuntimeError(f"{spec.display_name} does not have {EPOCHS} validation results.")
    if report.get("test_used_for_training_or_tuning") is not False:
        raise RuntimeError(f"{spec.display_name} report does not confirm that the test split was held out.")
    for field in ("best_validation_loss", "best_validation_accuracy", "best_validation_macro_f1"):
        if report.get(field) is None:
            raise RuntimeError(f"{spec.display_name} report is missing {field}.")
    weights = Path(report["saved_model_dir"]) / "model.safetensors"
    if not weights.is_file():
        raise RuntimeError(f"{spec.display_name} weights were not saved at {weights}.")
    config = json.loads((Path(report["saved_model_dir"]) / "config.json").read_text(encoding="utf-8"))
    label_count = config.get("num_labels")
    if label_count is None:
        label_count = len(config.get("id2label") or {})
    if int(label_count) != 3:
        raise RuntimeError(f"{spec.display_name} was not saved as a three-class model.")
    return report


def require_same(reports: list[dict], field: str):
    values = {json.dumps(report[field], sort_keys=True) for report in reports}
    if len(values) != 1:
        raise RuntimeError(f"{field} differs across models: {values}")
    return reports[0][field]


def names_matching(reports: list[dict], field: str, target) -> list[str]:
    return [report["display_name"] for report in reports if report[field] == target]


def plot_comparison(reports: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for report in reports:
        history = report["validation_history"]
        epochs = [event["epoch"] for event in history]
        color = COLORS[report["model_key"]]
        label = report["display_name"]
        axes[0].plot(
            epochs,
            [event["eval_loss"] for event in history],
            marker="o",
            color=color,
            linewidth=2,
            label=label,
        )
        axes[1].plot(
            epochs,
            [event["eval_macro_f1"] for event in history],
            marker="o",
            color=color,
            linewidth=2,
            label=label,
        )
    axes[0].set_title("Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_title("Validation macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    for axis in axes:
        axis.set_xticks([1, 2, 3])
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def build_comparison() -> dict:
    reports = [load_report(key) for key in ("xlmr", "muril", "mbert")]
    shared = {field: require_same(reports, field) for field in SHARED_SETTINGS}
    require_same(reports, "source_sha256")
    require_same(reports, "rows")
    require_same(reports, "label2id")

    batch_plans = []
    for report in reports:
        plan = report["memory_plan"]
        batch_plans.append(
            {
                "physical_batch_size": plan["physical_batch_size"],
                "gradient_accumulation_steps": plan["gradient_accumulation_steps"],
                "bf16": plan["bf16"],
                "fp16": plan["fp16"],
                "gradient_checkpointing": plan["gradient_checkpointing"],
                "device": plan["device"],
            }
        )
    plan_keys = {json.dumps(plan, sort_keys=True) for plan in batch_plans}
    if len(plan_keys) != 1:
        raise RuntimeError(f"Memory plan differs across models: {batch_plans}")

    lowest_loss = min(report["best_validation_loss"] for report in reports)
    highest_f1 = max(report["best_validation_macro_f1"] for report in reports)
    highest_accuracy = max(report["best_validation_accuracy"] for report in reports)
    full_time = all(report.get("wall_clock_scope") == "full_training" for report in reports)

    models = []
    for report in reports:
        models.append(
            {
                "model_key": report["model_key"],
                "display_name": report["display_name"],
                "model_name": report["model_name"],
                "saved_model_dir": report["saved_model_dir"],
                "architecture": report["architecture"],
                "sentences_truncated_at_128": report["sentences_truncated_at_128"],
                "best_epoch": report["best_epoch"],
                "best_validation_loss": report["best_validation_loss"],
                "best_validation_accuracy": report["best_validation_accuracy"],
                "best_validation_macro_f1": report["best_validation_macro_f1"],
                "validation_history": report["validation_history"],
                "wall_clock_scope": report.get("wall_clock_scope"),
                "minutes_this_process": report.get("minutes"),
                "trainer_loop_seconds": report.get("trainer_loop_seconds"),
                "wall_clock_note": report.get("wall_clock_note"),
                "resumed_from_checkpoint": report.get("resumed_from_checkpoint"),
                "resumed_from_epoch": report.get("resumed_from_epoch"),
            }
        )

    comparison = {
        "task": "three-class Hinglish sentiment",
        "labels": reports[0]["label2id"],
        "test_used_for_training_or_tuning": False,
        "shared_settings": shared,
        "split_sha256": reports[0]["source_sha256"],
        "rows": reports[0]["rows"],
        "models": models,
        "lowest_best_validation_loss": {
            "value": lowest_loss,
            "models": names_matching(reports, "best_validation_loss", lowest_loss),
        },
        "highest_best_validation_macro_f1": {
            "value": highest_f1,
            "models": names_matching(reports, "best_validation_macro_f1", highest_f1),
        },
        "highest_best_validation_accuracy": {
            "value": highest_accuracy,
            "models": names_matching(reports, "best_validation_accuracy", highest_accuracy),
        },
        "training_time_fully_comparable": full_time,
        "figure": str(FIGURE_PATH),
    }
    if not full_time:
        comparison["training_time_note"] = (
            "At least one report timed only part of training. "
            "minutes_this_process is the measured time for that process and is not a full-run total "
            "when wall_clock_scope is continuation_only."
        )
    plot_comparison(reports, FIGURE_PATH)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_PATH.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    comparison["comparison_path"] = str(COMPARISON_PATH)
    return comparison


def print_comparison(comparison: dict) -> None:
    print("Shared settings:", comparison["shared_settings"])
    print("Rows:", comparison["rows"])
    print("Test used for training or tuning:", comparison["test_used_for_training_or_tuning"])
    print()
    for model in comparison["models"]:
        print(model["display_name"], model["model_name"])
        print("  Best epoch:", model["best_epoch"])
        print("  Best validation loss:", model["best_validation_loss"])
        print("  Best validation accuracy:", model["best_validation_accuracy"])
        print("  Best validation macro F1:", model["best_validation_macro_f1"])
        print("  Minutes this process:", model["minutes_this_process"])
        print("  Wall-clock scope:", model["wall_clock_scope"])
        print("  Truncated at 128:", model["sentences_truncated_at_128"])
        print("  Saved:", model["saved_model_dir"])
    print()
    print("Lowest best validation loss:", comparison["lowest_best_validation_loss"])
    print("Highest best validation macro F1:", comparison["highest_best_validation_macro_f1"])
    print("Highest best validation accuracy:", comparison["highest_best_validation_accuracy"])
    if comparison.get("training_time_note"):
        print(comparison["training_time_note"])
    print("Wrote", comparison["comparison_path"])
    print("Figure:", comparison["figure"])


def main() -> int:
    comparison = build_comparison()
    print_comparison(comparison)
    return 0
