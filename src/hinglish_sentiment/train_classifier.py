"""Fine-tune one encoder for three-class Hinglish sentiment.

XLM-RoBERTa, MuRIL, and mBERT share this loop. Each run uses that model's own
tokenizer and its usual sequence-classification head. The training settings
stay the same: 3 epochs, learning rate 2e-5, effective batch size 8, at most
128 tokens, and the epoch with the lowest validation loss.

The test CSV is read and then not passed to Trainer, so it cannot affect the
weights or the choice of the best epoch.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Keep the run on local libraries. No experiment tracker and no hub telemetry.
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
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from transformers.utils import is_torch_bf16_gpu_available

from hinglish_sentiment.config import (
    LABEL2ID,
    MBERT_MODEL_NAME,
    MURIL_MODEL_NAME,
    XLM_ROBERTA_MODEL_NAME,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures" / "training"
REPORT_DIR = OUTPUT_DIR / "training"

MAX_LENGTH = 128
EPOCHS = 3
LEARNING_RATE = 2e-5
REQUESTED_BATCH_SIZE = 8
RANDOM_STATE = 42
MIN_FREE_BYTES = 10 * 1024**3


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_name: str
    display_name: str
    model_dir: Path
    figure_path: Path
    report_path: Path


MODEL_SPECS = {
    "xlmr": ModelSpec(
        key="xlmr",
        model_name=XLM_ROBERTA_MODEL_NAME,
        display_name="XLM-RoBERTa",
        model_dir=PROJECT_ROOT / "models" / "xlm-roberta-hinglish",
        figure_path=FIGURE_DIR / "xlmr_loss.png",
        report_path=REPORT_DIR / "xlmr_training_report.json",
    ),
    "muril": ModelSpec(
        key="muril",
        model_name=MURIL_MODEL_NAME,
        display_name="MuRIL",
        model_dir=PROJECT_ROOT / "models" / "muril-hinglish",
        figure_path=FIGURE_DIR / "muril_loss.png",
        report_path=REPORT_DIR / "muril_training_report.json",
    ),
    "mbert": ModelSpec(
        key="mbert",
        model_name=MBERT_MODEL_NAME,
        display_name="mBERT",
        model_dir=PROJECT_ROOT / "models" / "mbert-hinglish",
        figure_path=FIGURE_DIR / "mbert_loss.png",
        report_path=REPORT_DIR / "mbert_training_report.json",
    ),
}

if len({spec.model_dir for spec in MODEL_SPECS.values()}) != len(MODEL_SPECS):
    raise RuntimeError("Each model must save into its own directory.")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(name: str) -> pd.DataFrame:
    """Load one split and map Negative, Neutral, Positive to 0, 1, 2."""
    path = SPLIT_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/split_dataset.py first.")
    frame = pd.read_csv(path)
    required = {"text", "sentiment"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"{path.name} is missing columns: {sorted(missing)}")
    if frame["text"].isna().any() or frame["sentiment"].isna().any():
        raise RuntimeError(f"{path.name} has missing text or sentiment.")
    frame = frame.copy()
    frame["sentiment"] = frame["sentiment"].str.strip().str.lower()
    unknown = sorted(set(frame["sentiment"]) - set(LABEL2ID))
    if unknown:
        raise RuntimeError(f"{path.name} has unexpected labels: {unknown}")
    if LABEL2ID != {"negative": 0, "neutral": 1, "positive": 2}:
        raise RuntimeError(f"Label map changed unexpectedly: {LABEL2ID}")
    frame["label"] = frame["sentiment"].map(LABEL2ID).astype(int)
    return frame


def memory_plan() -> dict:
    """Keep an effective batch of 8 while fitting the machine that is present.

    A dedicated 16 GB NVIDIA GPU can hold 8 sentences of 128 tokens in float16.
    This Mac has 16 GB shared with macOS, so each step uses 4 sentences in
    bfloat16 and two steps are added before the weights change. The learning
    rate still applies to 8 sentences.
    """
    if torch.cuda.is_available():
        memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        ampere_or_newer = torch.cuda.get_device_capability(0)[0] >= 8
        physical = 8 if memory_gb >= 14 else 4
        return {
            "device": "cuda",
            "device_name": torch.cuda.get_device_name(0),
            "memory_gb": round(memory_gb, 1),
            "physical_batch_size": physical,
            "gradient_accumulation_steps": REQUESTED_BATCH_SIZE // physical,
            "fp16": not ampere_or_newer,
            "bf16": ampere_or_newer,
            "gradient_checkpointing": memory_gb < 14,
            "dataloader_pin_memory": True,
        }

    if torch.backends.mps.is_available():
        use_bf16 = is_torch_bf16_gpu_available()
        physical = 4 if use_bf16 else 2
        return {
            "device": "mps",
            "device_name": "Apple GPU via MPS",
            "memory_gb": None,
            "physical_batch_size": physical,
            "gradient_accumulation_steps": REQUESTED_BATCH_SIZE // physical,
            "fp16": False,
            "bf16": use_bf16,
            "gradient_checkpointing": True,
            "dataloader_pin_memory": False,
        }

    return {
        "device": "cpu",
        "device_name": "CPU",
        "memory_gb": None,
        "physical_batch_size": 2,
        "gradient_accumulation_steps": REQUESTED_BATCH_SIZE // 2,
        "fp16": False,
        "bf16": False,
        "gradient_checkpointing": True,
        "dataloader_pin_memory": False,
    }


def truncation_count(texts: list[str], tokenizer) -> int:
    encoded = tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)
    return sum(len(token_ids) > MAX_LENGTH for token_ids in encoded["input_ids"])


def tokenize_frame(frame: pd.DataFrame, tokenizer) -> Dataset:
    dataset = Dataset.from_pandas(frame[["text", "label"]], preserve_index=False)

    def encode(batch: dict) -> dict:
        tokens = tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)
        tokens["labels"] = batch["label"]
        return tokens

    return dataset.map(encode, batched=True, remove_columns=["text", "label"])


def compute_metrics(prediction) -> dict:
    """Validation scores. The best epoch is still chosen by validation loss."""
    predicted = np.argmax(prediction.predictions, axis=-1)
    labels = prediction.label_ids
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
    }


def plot_losses(log_history: list[dict], path: Path, title: str) -> None:
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []
    for event in log_history:
        step = event.get("step")
        if step is None:
            continue
        if "loss" in event and "eval_loss" not in event:
            train_steps.append(step)
            train_losses.append(event["loss"])
        if "eval_loss" in event:
            eval_steps.append(step)
            eval_losses.append(event["eval_loss"])
    if not train_steps or not eval_steps:
        raise RuntimeError("Training history does not contain both train and validation loss.")

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(train_steps, train_losses, color="#1f4e79", label="Training loss")
    axis.plot(eval_steps, eval_losses, color="#c4554e", marker="o", linewidth=2, label="Validation loss")
    best_index = int(np.argmin(eval_losses))
    axis.scatter(
        [eval_steps[best_index]],
        [eval_losses[best_index]],
        color="#2a9d8f",
        s=60,
        zorder=3,
        label="Best validation loss",
    )
    axis.set_xlabel("Weight update")
    axis.set_ylabel("Cross-entropy loss")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def report_is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    report = json.loads(path.read_text(encoding="utf-8"))
    history = report.get("validation_history") or []
    saved = Path(report.get("saved_model_dir", ""))
    weights = saved / "model.safetensors"
    return (
        len(history) >= EPOCHS
        and report.get("test_used_for_training_or_tuning") is False
        and report.get("epochs") == EPOCHS
        and weights.is_file()
        and weights.stat().st_size > 1_000_000
    )


def checkpoint_dirs(model_dir: Path) -> list[Path]:
    root = model_dir / "checkpoints"
    if not root.exists():
        return []
    found = []
    for path in root.glob("checkpoint-*"):
        if path.is_dir() and (path / "trainer_state.json").is_file():
            found.append(path)
    return sorted(found, key=lambda path: int(path.name.split("-")[-1]))


def incomplete_checkpoint(model_dir: Path) -> Path | None:
    """Return the latest checkpoint that has not finished the planned epochs."""
    latest = None
    latest_step = -1
    for path in checkpoint_dirs(model_dir):
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        epoch = float(state.get("epoch") or 0)
        step = int(state.get("global_step") or 0)
        if epoch + 1e-6 < EPOCHS and step > latest_step:
            latest = path
            latest_step = step
    return latest


def validation_history_from_log(log_history: list[dict]) -> list[dict]:
    history = []
    for event in log_history:
        if "eval_loss" not in event:
            continue
        history.append(
            {
                "epoch": event.get("epoch"),
                "step": event.get("step"),
                "eval_loss": event.get("eval_loss"),
                "eval_accuracy": event.get("eval_accuracy"),
                "eval_macro_f1": event.get("eval_macro_f1"),
                "eval_runtime_seconds": event.get("eval_runtime"),
            }
        )
    return history


def require_free_disk() -> None:
    free = shutil.disk_usage(PROJECT_ROOT).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(
            f"Need at least 10 GB free to save a checkpoint. Free bytes: {free}."
        )


def architecture_snapshot(model, tokenizer) -> dict:
    config = model.config
    total = int(sum(parameter.numel() for parameter in model.parameters()))
    trainable = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    return {
        "model_type": config.model_type,
        "architectures": list(getattr(config, "architectures", []) or []),
        "hidden_size": int(config.hidden_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "intermediate_size": int(config.intermediate_size),
        "vocab_size": int(getattr(config, "vocab_size")),
        "max_position_embeddings": int(config.max_position_embeddings),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "num_parameters": total,
        "num_trainable_parameters": trainable,
    }


def normalize_checkpoint_layernorm_names(checkpoint: Path) -> None:
    """Rename legacy BERT LayerNorm keys so Trainer can resume them.

    mBERT checkpoints are stored with LayerNorm.gamma and LayerNorm.beta.
    The current Bert model uses LayerNorm.weight and LayerNorm.bias, and
    Trainer loads the checkpoint with those names directly. Leaving the old
    names drops every LayerNorm parameter on resume.
    """
    weight_file = checkpoint / "model.safetensors"
    if not weight_file.is_file():
        return
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(weight_file, framework="pt") as handle:
        keys = list(handle.keys())
        if not any(key.endswith("LayerNorm.gamma") for key in keys):
            return
        tensors = {
            key.replace("LayerNorm.gamma", "LayerNorm.weight").replace(
                "LayerNorm.beta", "LayerNorm.bias"
            ): handle.get_tensor(key)
            for key in keys
        }
    temporary = weight_file.with_suffix(".safetensors.tmp")
    save_file(tensors, temporary)
    temporary.replace(weight_file)
    print(f"Renamed LayerNorm keys in {weight_file}", flush=True)


def train_named_model(model_key: str) -> dict:
    """Train one model, or return its report when that run already finished."""
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Unknown model key {model_key!r}. Choose from {sorted(MODEL_SPECS)}.")
    spec = MODEL_SPECS[model_key]
    if report_is_complete(spec.report_path):
        checkpoint_root = spec.model_dir / "checkpoints"
        if checkpoint_root.exists():
            shutil.rmtree(checkpoint_root)
        report = json.loads(spec.report_path.read_text(encoding="utf-8"))
        report["skipped_because_report_exists"] = True
        return report

    resume_from = incomplete_checkpoint(spec.model_dir)
    return train_spec(spec, resume_from)


def train_spec(spec: ModelSpec, resume_from: Path | None) -> dict:
    """Train for 3 epochs and save the best validation checkpoint."""
    started = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    require_free_disk()
    print(f"Starting {spec.display_name} from {spec.model_name}", flush=True)
    if resume_from is not None:
        print(f"Resuming from {resume_from}", flush=True)
        normalize_checkpoint_layernorm_names(resume_from)

    prior_state = None
    if resume_from is not None:
        prior_state = json.loads((resume_from / "trainer_state.json").read_text(encoding="utf-8"))

    train_frame = read_split("train")
    validation_frame = read_split("validation")
    test_frame = read_split("test")
    plan = memory_plan()
    if plan["physical_batch_size"] * plan["gradient_accumulation_steps"] != REQUESTED_BATCH_SIZE:
        raise RuntimeError("The effective batch size must stay at 8.")

    source = str(resume_from) if resume_from is not None else spec.model_name
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=3,
        id2label={0: "negative", 1: "neutral", 2: "positive"},
        label2id=dict(LABEL2ID),
        problem_type="single_label_classification",
    )
    if getattr(model.config, "use_cache", None):
        model.config.use_cache = False
    snapshot = architecture_snapshot(model, tokenizer)

    train_truncated = truncation_count(train_frame["text"].tolist(), tokenizer)
    validation_truncated = truncation_count(validation_frame["text"].tolist(), tokenizer)
    train_dataset = tokenize_frame(train_frame, tokenizer)
    validation_dataset = tokenize_frame(validation_frame, tokenizer)

    checkpoint_kwargs = {"use_reentrant": False} if plan["gradient_checkpointing"] else None
    arguments = TrainingArguments(
        output_dir=str(spec.model_dir / "checkpoints"),
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=plan["physical_batch_size"],
        per_device_eval_batch_size=plan["physical_batch_size"],
        gradient_accumulation_steps=plan["gradient_accumulation_steps"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        fp16=plan["fp16"],
        bf16=plan["bf16"],
        gradient_checkpointing=plan["gradient_checkpointing"],
        gradient_checkpointing_kwargs=checkpoint_kwargs,
        dataloader_pin_memory=plan["dataloader_pin_memory"],
        report_to="none",
        seed=RANDOM_STATE,
        data_seed=RANDOM_STATE,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_steps=0,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    if len(trainer.train_dataset) != len(train_frame):
        raise RuntimeError("The training dataset does not match train.csv.")
    if trainer.eval_dataset is None or len(trainer.eval_dataset) != len(validation_frame):
        raise RuntimeError("The validation dataset does not match validation.csv.")

    loop_started = time.time()
    train_result = trainer.train(
        resume_from_checkpoint=str(resume_from) if resume_from is not None else None
    )
    trainer_loop_seconds = round(time.time() - loop_started, 1)

    spec.model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(spec.model_dir))
    tokenizer.save_pretrained(spec.model_dir)
    weights = spec.model_dir / "model.safetensors"
    if not weights.is_file() or weights.stat().st_size < 1_000_000:
        raise RuntimeError(f"Saved weights are missing or too small: {weights}")

    evaluations = [event for event in trainer.state.log_history if "eval_loss" in event]
    history = validation_history_from_log(trainer.state.log_history)
    epochs_seen = {round(float(event["epoch"]), 5) for event in history}
    if not {1.0, 2.0, 3.0}.issubset(epochs_seen):
        raise RuntimeError(
            f"{spec.display_name} validation epochs were {sorted(epochs_seen)}, expected 1, 2, and 3."
        )
    if prior_state is not None:
        prior_losses = [
            event.get("eval_loss")
            for event in prior_state.get("log_history", [])
            if "eval_loss" in event
        ]
        recorded_losses = [event["eval_loss"] for event in history]
        missing = [
            loss
            for loss in prior_losses
            if not any(math.isclose(loss, recorded, rel_tol=0, abs_tol=1e-12) for recorded in recorded_losses)
        ]
        if missing:
            raise RuntimeError(
                "Resumed training dropped earlier validation losses: " + ", ".join(map(str, missing))
            )

    best = min(evaluations, key=lambda event: event["eval_loss"])
    plot_losses(
        trainer.state.log_history,
        spec.figure_path,
        f"{spec.display_name} train and validation loss",
    )

    if resume_from is None:
        wall_clock_scope = "full_training"
        resumed_note = None
    else:
        wall_clock_scope = "continuation_only"
        resumed_note = (
            "This process continued an unfinished run. Epochs already saved in the "
            "checkpoint are included in validation_history. wall_clock_minutes and "
            "trainer_loop_seconds cover only this process, not the earlier epochs, "
            "because that earlier process did not write a training report."
        )

    report = {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "model_name": spec.model_name,
        "architecture": snapshot,
        "label2id": dict(LABEL2ID),
        "max_length": MAX_LENGTH,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "requested_batch_size": REQUESTED_BATCH_SIZE,
        "seed": RANDOM_STATE,
        "optimizer": "adamw_torch",
        "lr_scheduler_type": "linear",
        "warmup_steps": 0,
        "weight_decay": 0.0,
        "metric_for_best_model": "eval_loss",
        "memory_plan": plan,
        "rows": {
            "train": int(len(train_frame)),
            "validation": int(len(validation_frame)),
            "test_loaded_not_used": int(len(test_frame)),
        },
        "sentences_truncated_at_128": {
            "train": int(train_truncated),
            "validation": int(validation_truncated),
        },
        "test_used_for_training_or_tuning": False,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_epoch": best.get("epoch"),
        "best_validation_loss": best.get("eval_loss"),
        "best_validation_accuracy": best.get("eval_accuracy"),
        "best_validation_macro_f1": best.get("eval_macro_f1"),
        "validation_history": history,
        "saved_model_dir": str(spec.model_dir),
        "saved_weight_bytes": int(weights.stat().st_size),
        "loss_plot": str(spec.figure_path),
        "source_sha256": {
            "train": file_sha256(SPLIT_DIR / "train.csv"),
            "validation": file_sha256(SPLIT_DIR / "validation.csv"),
            "test": file_sha256(SPLIT_DIR / "test.csv"),
        },
        "resumed_from_checkpoint": None if resume_from is None else str(resume_from),
        "resumed_from_epoch": None if prior_state is None else prior_state.get("epoch"),
        "resumed_from_global_step": None if prior_state is None else prior_state.get("global_step"),
        "wall_clock_scope": wall_clock_scope,
        "wall_clock_note": resumed_note,
        "this_process_started_at": started_at,
        "this_process_finished_at": datetime.now(timezone.utc).isoformat(),
        "minutes": round((time.time() - started) / 60, 1),
        "trainer_loop_seconds": trainer_loop_seconds,
        "trainer_reported_train_runtime_seconds": train_result.metrics.get("train_runtime"),
        "trainer_reported_train_loss": train_result.metrics.get("train_loss"),
        "skipped_because_report_exists": False,
    }
    spec.report_path.parent.mkdir(parents=True, exist_ok=True)
    spec.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    checkpoint_root = spec.model_dir / "checkpoints"
    if checkpoint_root.exists():
        shutil.rmtree(checkpoint_root)
    report["checkpoints_removed_after_save"] = True
    spec.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def print_report(report: dict) -> None:
    plan = report["memory_plan"]
    print("Model:", report["model_name"])
    print("Labels:", report["label2id"])
    if report.get("skipped_because_report_exists"):
        print("Skipped training because a complete report and saved model already exist.")
    print("Device:", plan["device_name"])
    print(
        "Batch: physical",
        plan["physical_batch_size"],
        "x accumulation",
        plan["gradient_accumulation_steps"],
        "= effective",
        report["requested_batch_size"],
    )
    print("Precision: bf16" if plan["bf16"] else "Precision: fp16" if plan["fp16"] else "Precision: fp32")
    print("Gradient checkpointing:", plan["gradient_checkpointing"])
    print("Rows:", report["rows"])
    print("Sentences longer than 128 tokens:", report["sentences_truncated_at_128"])
    print("Test used for training or tuning:", report["test_used_for_training_or_tuning"])
    if report.get("resumed_from_checkpoint") and not report.get("skipped_because_report_exists"):
        print("Resumed from:", report["resumed_from_checkpoint"])
        print("Wall-clock scope:", report.get("wall_clock_scope"))
    print()
    for epoch in report["validation_history"]:
        print(
            f"Epoch {epoch['epoch']}: "
            f"validation loss {epoch['eval_loss']:.4f}, "
            f"accuracy {epoch['eval_accuracy']:.4f}, "
            f"macro F1 {epoch['eval_macro_f1']:.4f}"
        )
    print()
    print(f"Best epoch: {report['best_epoch']}")
    print(f"Best validation loss: {report['best_validation_loss']:.4f}")
    print("Saved model and tokenizer:", report["saved_model_dir"])
    print("Loss plot:", report["loss_plot"])
    print(f"Minutes this process: {report['minutes']}")
    if report.get("wall_clock_note"):
        print(report["wall_clock_note"])


def main_for(model_key: str) -> int:
    report = train_named_model(model_key)
    print_report(report)
    return 0
