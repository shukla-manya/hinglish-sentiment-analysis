"""Hinglish sentiment analysis package.

Labels, folder names, data preparation, and the encoder training scripts
live here. Importing this package does not download a model or start training.
"""

from hinglish_sentiment.config import ID2LABEL, LABEL2ID, LABELS, PROJECT_NAME

__all__ = ["ID2LABEL", "LABEL2ID", "LABELS", "PROJECT_NAME"]
