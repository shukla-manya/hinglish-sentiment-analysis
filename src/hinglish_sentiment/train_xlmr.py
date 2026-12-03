"""Fine-tune XLM-RoBERTa for three-class Hinglish sentiment.

The shared training loop lives in train_classifier.py. This module keeps the
original import path used by scripts/train_xlmr.py.
"""

from hinglish_sentiment.train_classifier import train_named_model


def train_model() -> dict:
    """Train XLM-RoBERTa, or return the report when that run already finished."""
    return train_named_model("xlmr")
