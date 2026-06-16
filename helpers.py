"""
utils/helpers.py — Shared utility functions
============================================
Imported by both train.py and predict.py to keep things DRY.
"""

import re
import os
import json


def clean_text(text: str) -> str:
    """
    Normalise raw news text:
      1. Lowercase everything
      2. Collapse multiple whitespace / newlines into a single space
      3. Strip leading/trailing whitespace
    """
    text = str(text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def save_config(config: dict, save_dir: str, filename: str = "train_config.json"):
    """Persist the training CONFIG dict to JSON for reproducibility."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"   Config saved → {path}")


def load_config(save_dir: str, filename: str = "train_config.json") -> dict:
    """Load a previously saved CONFIG dict from JSON."""
    path = os.path.join(save_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found at '{path}'")
    with open(path) as f:
        return json.load(f)


def format_metrics(accuracy, precision, recall, f1) -> str:
    """Return a nicely formatted metric summary string."""
    return (
        f"Accuracy={accuracy:.4f}  "
        f"Precision={precision:.4f}  "
        f"Recall={recall:.4f}  "
        f"F1={f1:.4f}"
    )
