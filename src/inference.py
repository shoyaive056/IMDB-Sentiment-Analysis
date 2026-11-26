"""Prediction helpers for the Streamlit app (no Streamlit code in here, so it is easy to test).

Everything text-related comes from text_pipeline.py, which is the SAME code the notebook used
for training: clean_raw_text -> preprocess_text -> encode_text (training vocabulary) -> pad_truncate.
"""
import json
import re
from pathlib import Path

import numpy as np

from .text_pipeline import clean_raw_text, preprocess_text, encode_text, pad_truncate, OOV_TOKEN

MODEL_NAMES = ["Simple RNN", "LSTM", "GRU", "Bidirectional LSTM"]
MAX_REVIEW_CHARS = 20000     # protects the app from enormous pastes
MIN_WORDS = 3                # fewer real words than this is not a review


def model_file(name, models_dir):
    return Path(models_dir) / f"{name.replace(' ', '_')}.keras"


def load_config_and_vocab(artifacts_dir):
    artifacts_dir = Path(artifacts_dir)
    with open(artifacts_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    with open(artifacts_dir / "vocab.json", encoding="utf-8") as f:
        word2idx = json.load(f)
    return config, word2idx


def load_model(model_path):
    """Load a saved Keras model, importing TensorFlow only when the file exists."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model file not found: {model_path}")
    from tensorflow import keras

    return keras.models.load_model(model_path)


def validate_review(text):
    """Return (is_valid, message). Rejects empty, too long, or text without real words."""
    if text is None:
        return False, "Please enter or paste a movie review first."
    text = str(text)
    if not text.strip():
        return False, "Please enter or paste a movie review first."
    if len(text) > MAX_REVIEW_CHARS:
        return False, f"The review is too long ({len(text):,} characters). Please keep it under {MAX_REVIEW_CHARS:,}."
    cleaned = preprocess_text(clean_raw_text(text))
    words = [t for t in cleaned.split() if re.search(r"[a-z]", t)]
    if len(words) < MIN_WORDS:
        return False, (f"Please write at least {MIN_WORDS} words in English. "
                       "The text you entered has too few readable words (numbers, symbols and emojis are ignored).")
    return True, ""


def encode_review(text, word2idx, max_len):
    """Turn one raw review into the model input. Returns (X, info)."""
    cleaned = preprocess_text(clean_raw_text(text))
    ids = encode_text(cleaned, word2idx)
    oov_id = word2idx[OOV_TOKEN]
    n_words = len(ids)
    unknown = sum(i == oov_id for i in ids)
    X = pad_truncate([ids], max_len)
    info = {
        "cleaned_text": cleaned,
        "n_words": n_words,
        "unknown_share": (unknown / n_words) if n_words else 1.0,
        "truncated": n_words > max_len,
    }
    return X, info


def predict_probability(model, X):
    """Return the sigmoid model score for one review."""
    predictions = np.asarray(model.predict(X, verbose=0))
    if predictions.ndim != 2 or predictions.shape != (1, 1):
        raise ValueError(
            "Expected one review and one sigmoid output; "
            f"received prediction shape {predictions.shape}."
        )
    return float(predictions[0, 0])


def describe_prediction(p_positive):
    """Return the predicted label and its sigmoid model score."""
    if p_positive >= 0.5:
        return "Positive", p_positive
    return "Negative", 1.0 - p_positive
