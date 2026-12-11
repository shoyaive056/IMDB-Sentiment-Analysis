"""About & Methodology technical dossier page."""

import pandas as pd
import streamlit as st

from src.inference import MODEL_NAMES
from ui.components import render_kpi_grid, render_page_header, render_workflow_stepper
from ui.data_loader import ART, read_json
from ui.styles import MODEL_DESCRIPTIONS


def render_about(data):
    """Render the academic methodology, architecture, and limitations page."""
    config = read_json(ART / "config.json") or {}
    vocab_size = config.get("VOCAB_SIZE", "n/a")
    max_len = config.get("MAX_LEN", "n/a")
    seed = config.get("SEED", "n/a")
    pad_token = config.get("PAD_TOKEN", "<PAD>")
    oov_token = config.get("OOV_TOKEN", "<OOV>")

    render_page_header(
        "About & Methodology",
        "Technical overview of the controlled recurrent-network benchmark, preprocessing pipeline, and model interpretation bounds.",
        eyebrow="Technical Documentation",
        badge=f"Seed {seed} · MaxLen {max_len}",
    )

    render_kpi_grid(
        [
            {
                "label": "Vocabulary Size",
                "value": f"{vocab_size:,}" if isinstance(vocab_size, int) else str(vocab_size),
                "sub": f"0={pad_token}, 1={oov_token}",
                "accent": True,
            },
            {
                "label": "Sequence Length",
                "value": f"{max_len}" if isinstance(max_len, int) else str(max_len),
                "sub": "Post-padded / post-truncated int32",
            },
            {
                "label": "Embedding / Recurrent",
                "value": "64 / 64",
                "sub": "64-dim embedding, 64 recurrent units",
            },
            {
                "label": "Random Seed",
                "value": f"{seed}",
                "sub": "Identical 80/10/10 split & init",
            },
        ],
        columns=4,
    )

    obj_col, prob_col = st.columns(2, gap="large")
    with obj_col:
        st.markdown("#### Research Objective")
        st.markdown(
            "Compare **Simple RNN**, **LSTM**, **GRU**, and **Bidirectional LSTM** under identical experimental "
            "controls — shared cleaned reviews, training-only vocabulary, fixed sequence length (`256`), and "
            "unified optimizer/regularization settings — so accuracy and runtime differences reflect architecture alone."
        )
    with prob_col:
        st.markdown("#### Problem Statement & Data")
        st.markdown(
            "Binary sentiment classification (**negative = 0**, **positive = 1**) on the Kaggle IMDB 50K Movie Reviews "
            "corpus (`49,576` unique reviews after cleaning). The training vocabulary is fitted **solely on the training split** "
            "(`39,660` reviews) to prevent validation/test leakage."
        )

    st.markdown("#### Ten-Stage Experimental Workflow")
    render_workflow_stepper(
        [
            {"title": "1–2 · Clean & Normalize", "desc": "Deduplicate, strip HTML/URLs, keep !/? and negations."},
            {"title": "3 · Feature Audit", "desc": "Inspect lengths, vocab coverage (94.38% at 10K), negations."},
            {"title": "4–6 · Split & Encode", "desc": "Stratified 80/10/10 split; fit word2idx on train only."},
            {"title": "7–8 · Train & Early Stop", "desc": "Post-pad to 256; Adam (1e-3), batch 128, val_loss patience=2."},
            {"title": "9–10 · Evaluate & Serve", "desc": "Test metrics, error subsets, saved .keras inference."},
        ]
    )

    st.markdown("#### Model Architectures")
    rows = []
    for name in MODEL_NAMES:
        params = (
            f"{int(data.loc[name, 'Parameters']):,}"
            if data is not None and name in data.index and "Parameters" in data.columns and pd.notna(data.loc[name, "Parameters"])
            else "n/a"
        )
        rows.append(
            {
                "Model": name,
                "Layer Stack": MODEL_DESCRIPTIONS[name]["layer_spec"],
                "Parameters": params,
                "Role": MODEL_DESCRIPTIONS[name]["tag"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Preprocessing & Encoding Details (Stages 1, 2, 4, 5, 7)", expanded=True):
        st.markdown(
            f"- **Stage 1 (`clean_raw_text`):** Unescapes HTML entities, strips HTML tags (`<br />`) and URLs, "
            "normalizes Unicode to ASCII, removes control characters, and collapses whitespace.\n"
            "- **Stage 2 (`preprocess_text`):** Lowercases text, strips apostrophes (`don't -> dont`) so negation "
            "contractions remain intact, separates `!` and `?` as emotion tokens, and retains alphanumeric tokens.\n"
            f"- **Stages 4–7 (`encode_text`, `pad_truncate`):** Maps known training words to integer IDs (`{pad_token}=0`, "
            f"`{oov_token}=1`) and post-pads/truncates to `{max_len}` tokens. Token IDs are categorical indices fed to "
            "the learned `Embedding(..., mask_zero=True)` layer rather than numerically scaled."
        )

    with st.expander("Training & Evaluation Protocol (Stages 8–9)", expanded=False):
        st.markdown(
            "- **Optimizer & Loss:** `Adam(lr=1e-3)`, `binary_crossentropy`, `Dropout(0.5)`, `batch_size=128`, up to `10` epochs.\n"
            "- **Early Stopping:** `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)`.\n"
            "- **Protocol Integrity:** Validation F1 is intended for model selection before held-out test evaluation. "
            "Because the saved `s9_model_comparison.csv` in this copy omits the validation F1 column, this UI labels all "
            "table rankings strictly as recorded held-out test metrics."
        )

    with st.expander("Technology Stack & Project Limitations", expanded=False):
        st.markdown(
            "**Stack:** Python, TensorFlow / Keras (`.keras` saved models), NumPy, pandas, Streamlit, Altair.\n\n"
            "**Known Limitations:**\n"
            "- **Uncalibrated Sigmoid Output:** `P(positive)` indicates distance from the 0.50 threshold, not calibrated probability.\n"
            "- **Binary Label Space:** No neutral/mixed class exists.\n"
            f"- **Truncation Cutoff:** Words past position `{max_len}` are ignored during inference.\n"
            "- **Out-of-Domain & Sarcasm:** Non-English text, heavy slang/OOV tokens, and sarcasm (e.g., *'Great, another two hours of my life I will never get back'*) can invert predictions.\n"
            "- **No Token Attribution:** Recurrent layers do not output human-readable word explanations in this pipeline."
        )
