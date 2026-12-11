"""Cached data, artifact, and model loading helpers (preserving ML pipeline integrity)."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from src.inference import (  # noqa: E402
    MODEL_NAMES,
    load_config_and_vocab,
    load_model,
    model_file,
)
from src.text_pipeline import (  # noqa: E402
    OOV_TOKEN,
    clean_raw_text,
    preprocess_text,
    tokenize,
)

OUT = BASE / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODELS = OUT / "models"
ART = OUT / "artifacts"

METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]
SELECTION_METRIC = "Validation F1-score"
OPTIONAL_COMPARISON_COLUMNS = [
    SELECTION_METRIC,
    "Training time (s)",
    "Epochs run",
    "Best epoch",
    "Parameters",
    "Seconds per epoch",
]


def artifact_cache_key(path):
    return Path(path).stat().st_mtime_ns


@st.cache_data(show_spinner=False)
def _cached_read_json(path_str, mtime_ns):
    del mtime_ns
    try:
        with open(path_str, encoding="utf-8") as file:
            return json.load(file), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def _cached_read_csv(path_str, mtime_ns, index_col):
    del mtime_ns
    try:
        return pd.read_csv(path_str, index_col=index_col), None
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        return None, str(exc)


def read_json(path):
    """Read an optional JSON file with mtime-keyed caching."""
    path = Path(path)
    if not path.is_file():
        return None
    data, error = _cached_read_json(str(path), path.stat().st_mtime_ns)
    if error:
        st.warning(f"Could not read `{path.relative_to(BASE)}`: {error}")
    return data


def read_csv(path, index_col=None):
    """Read an optional CSV file with mtime-keyed caching."""
    path = Path(path)
    if not path.is_file():
        return None
    data, error = _cached_read_csv(str(path), path.stat().st_mtime_ns, index_col)
    if error:
        st.warning(f"Could not read `{path.relative_to(BASE)}`: {error}")
        return None
    return data.copy() if data is not None else None


def available_models():
    return [name for name in MODEL_NAMES if model_file(name, MODELS).is_file()]


def model_file_status():
    return {name: model_file(name, MODELS).is_file() for name in MODEL_NAMES}


def artifacts_ready():
    return (ART / "config.json").is_file() and (ART / "vocab.json").is_file()


@st.cache_resource(show_spinner="Loading saved vocabulary and configuration...")
def get_artifacts(config_mtime, vocab_mtime):
    del config_mtime, vocab_mtime
    config, word2idx = load_config_and_vocab(ART)
    if not isinstance(config, dict) or not isinstance(word2idx, dict):
        raise ValueError("The configuration or vocabulary file has an invalid format.")
    if "MAX_LEN" not in config or "VOCAB_SIZE" not in config:
        raise ValueError("The saved configuration is missing MAX_LEN or VOCAB_SIZE.")
    if OOV_TOKEN not in word2idx:
        raise ValueError("The saved vocabulary does not contain its required <OOV> token.")
    return config, word2idx


@st.cache_resource(show_spinner="Loading trained Keras model weights...")
def get_model(name, model_mtime):
    del model_mtime
    return load_model(model_file(name, MODELS))


def comparison_results():
    data = read_csv(TAB / "s9_model_comparison.csv", index_col=0)
    if data is None or data.empty:
        return None
    data.index = data.index.astype(str)
    for column in METRICS + OPTIONAL_COMPARISON_COLUMNS:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    missing = [metric for metric in METRICS if metric not in data.columns]
    if missing:
        st.warning(
            "The saved comparison file is missing required metric columns: "
            + ", ".join(missing)
        )
    return data


def best_model_for(data, metric):
    if data is None or metric not in data.columns:
        return None
    scores = data[metric].dropna()
    return scores.idxmax() if not scores.empty else None


def default_analyzer_model(data, found):
    """Select the default single model by highest recorded test F1 (without mislabeling)."""
    if not found:
        return None, None
    test_winner = best_model_for(data, "F1-score")
    if test_winner in found:
        return test_winner, f"highest recorded test F1-score ({data.loc[test_winner, 'F1-score']:.4f})"
    return found[0], "first available model"


def analyze_tokens_for_display(raw_text, word2idx, max_len):
    """Inspect exact pipeline tokens, OOV count/words, and truncation tail for diagnostics."""
    cleaned = preprocess_text(clean_raw_text(raw_text))
    tokens = tokenize(cleaned)
    oov_id = word2idx[OOV_TOKEN]
    oov_count = 0
    oov_unique = []
    seen_oov = set()
    for token in tokens:
        if word2idx.get(token, oov_id) == oov_id:
            oov_count += 1
            if token not in seen_oov:
                seen_oov.add(token)
                oov_unique.append(token)
    kept_tokens = tokens[:max_len]
    truncated_tokens = tokens[max_len:]
    return {
        "original_chars": len(raw_text or ""),
        "tokens": tokens,
        "kept_count": len(kept_tokens),
        "truncated_count": len(truncated_tokens),
        "oov_count": oov_count,
        "oov_unique": oov_unique,
        "truncated_preview": truncated_tokens[:24],
    }
