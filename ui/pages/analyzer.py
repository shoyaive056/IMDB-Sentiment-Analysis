"""CINE·SCOPE AI — Signature Conversational Review Analyzer."""

import html
import json

import pandas as pd
import streamlit as st

from src.inference import (
    MAX_REVIEW_CHARS,
    MODEL_NAMES,
    describe_prediction,
    encode_review,
    model_file,
    predict_probability,
    validate_review,
)
from ui.charts import analyzer_probability_chart
from ui.data_loader import (
    ART,
    MODELS,
    analyze_tokens_for_display,
    artifact_cache_key,
    artifacts_ready,
    available_models,
    default_analyzer_model,
    get_artifacts,
    get_model,
)
from ui.movie_catalog import DEMO_SPOTLIGHTS


SAMPLE_CHIPS = [
    ("Positive Review", DEMO_SPOTLIGHTS[0]["review"]),
    ("Negative Review", DEMO_SPOTLIGHTS[1]["review"]),
    ("Mixed Opinion", DEMO_SPOTLIGHTS[2]["review"]),
    ("Long Review", DEMO_SPOTLIGHTS[5]["review"]),
]


def _populate_composer(text):
    st.session_state["composer_text"] = text


def _clear_composer():
    st.session_state["composer_text"] = ""


def _clear_conversation():
    st.session_state["chat_history"] = []


def _format_copy_summary(turn):
    lines = [
        f"CINE·SCOPE AI Sentiment Analysis ({turn['mode']})",
        f"Review ({turn['token_diag']['original_chars']} chars, {turn['info']['n_words']} normalized tokens):",
        f"\"{turn['review'][:280]}{'...' if len(turn['review']) > 280 else ''}\"",
        "",
    ]
    if turn["mode"] == "Compare All Models":
        pos_n = sum(1 for p in turn["predictions"] if p["Prediction"] == "Positive")
        neg_n = len(turn["predictions"]) - pos_n
        lines.append(f"Consensus: {pos_n} Positive / {neg_n} Negative")
    for p in turn["predictions"]:
        lines.append(
            f"- {p['Model']}: {p['Prediction']} "
            f"(Score: {p['Model score']:.1%}, P(pos)={p['P(positive)']:.3f}, P(neg)={p['P(negative)']:.3f})"
        )
    lines.append("")
    lines.append("Note: Sigmoid-derived scores are uncalibrated model outputs (0.50 threshold).")
    return "\n".join(lines)


def _render_single_response(pred, info, max_len):
    sentiment = pred["Prediction"]
    cls = "positive" if sentiment == "Positive" else "negative"
    head_cls = "pos" if sentiment == "Positive" else "neg"
    p_pos = float(pred["P(positive)"])
    p_neg = float(pred["P(negative)"])
    pos_pct = max(0.0, min(100.0, p_pos * 100.0))
    neg_pct = max(0.0, min(100.0, p_neg * 100.0))

    if p_pos >= 0.80:
        interp = "Strong positive signal in the reviewed text relative to the training vocabulary."
    elif p_pos >= 0.50:
        interp = "Moderately positive lean; contains positive cues alongside mixed or cautious phrasing."
    elif p_pos <= 0.20:
        interp = "Strong negative signal in the reviewed text relative to the training vocabulary."
    else:
        interp = "Moderately negative lean; positioned below but relatively near the 0.50 decision boundary."

    st.markdown(
        f"""
<div class="verdict-banner {cls}">
  <div class="poster-tag-row">
    <span class="kpi-label">Single Model · {html.escape(pred['Model'])}</span>
    <span class="sentiment-pill {head_cls}">Score {pred['Model score']:.1%}</span>
  </div>
  <div class="verdict-headline {head_cls}">{html.escape(sentiment)} Sentiment</div>
  <div class="kpi-sub">{html.escape(interp)}</div>
  <div class="pole-meter" role="img" aria-label="Negative vs positive sigmoid score bar">
    <div class="pole-neg" style="width: {neg_pct:.1f}%;"></div>
    <div class="pole-pos" style="width: {pos_pct:.1f}%;"></div>
  </div>
  <div class="pole-labels">
    <span>Negative: {p_neg:.3f}</span>
    <span>Threshold: 0.500</span>
    <span>Positive: {p_pos:.3f}</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Evaluated {min(info['n_words'], max_len):,} of {info['n_words']:,} normalized tokens. "
        "Sigmoid outputs are uncalibrated model scores, not calibrated probabilities or guaranteed certainty."
    )


def _render_compare_response(predictions, total_models):
    pos_models = [p["Model"] for p in predictions if p["Prediction"] == "Positive"]
    neg_models = [p["Model"] for p in predictions if p["Prediction"] == "Negative"]
    avg_pos = sum(p["P(positive)"] for p in predictions) / len(predictions)
    min_pos = min(p["P(positive)"] for p in predictions)
    max_pos = max(p["P(positive)"] for p in predictions)
    n = len(predictions)

    if len(pos_models) == n:
        banner_cls, head_cls, pill_cls = "positive", "pos", "pos"
        headline = f"Unanimous Positive Consensus ({n}/{n} Models)"
        summary = (
            f"All {n} trained models predict Positive above the 0.50 threshold. "
            f"Mean P(positive): {avg_pos:.3f} (range {min_pos:.3f}–{max_pos:.3f})."
        )
    elif len(neg_models) == n:
        banner_cls, head_cls, pill_cls = "negative", "neg", "neg"
        headline = f"Unanimous Negative Consensus ({n}/{n} Models)"
        summary = (
            f"All {n} trained models predict Negative below the 0.50 threshold. "
            f"Mean P(positive): {avg_pos:.3f} (range {min_pos:.3f}–{max_pos:.3f})."
        )
    else:
        banner_cls, head_cls, pill_cls = "split", "neu", "neu"
        headline = f"Model Disagreement ({len(pos_models)} Positive · {len(neg_models)} Negative)"
        summary = (
            f"Positive: {', '.join(pos_models)} | Negative: {', '.join(neg_models)}. "
            f"Mean P(positive): {avg_pos:.3f} (spread {(max_pos - min_pos):.3f})."
        )

    st.markdown(
        f"""
<div class="verdict-banner {banner_cls}">
  <div class="poster-tag-row">
    <span class="kpi-label">Multi-Model Consensus ({n}/{total_models} Engines)</span>
    <span class="sentiment-pill {pill_cls}">Spread {(max_pos - min_pos):.3f}</span>
  </div>
  <div class="verdict-headline {head_cls}">{html.escape(headline)}</div>
  <div class="kpi-sub">{html.escape(summary)}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    cards_html = []
    for p in predictions:
        cls = p["Prediction"].lower()
        pill = "pos" if cls == "positive" else "neg"
        p_pos = float(p["P(positive)"])
        bar_w = max(2.0, min(100.0, p_pos * 100.0))
        cards_html.append(
            f'<div class="model-pred-card {cls}">'
            f'<div class="poster-tag-row">'
            f'<span class="model-pred-name">{html.escape(p["Model"])}</span>'
            f'<span class="sentiment-pill {pill}">{html.escape(p["Prediction"])}</span>'
            f"</div>"
            f'<div class="model-pred-score {cls}">{p["Model score"]:.1%}</div>'
            f'<div class="kpi-sub">P(+) {p_pos:.3f} · P(-) {p["P(negative)"]:.3f}</div>'
            f'<div class="mini-bar-track"><div class="mini-bar-fill {cls}" style="width: {bar_w:.1f}%;"></div></div>'
            f"</div>"
        )
    st.markdown(f'<div class="compare-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)

    st.altair_chart(analyzer_probability_chart(predictions), width="stretch")
    st.caption(
        "Scores are uncalibrated sigmoid outputs relative to the 0.50 decision threshold, not calibrated probabilities."
    )


def render_analyzer(data):
    """Render the signature CINE·SCOPE AI conversational review analyzer."""
    found = available_models()
    ready = artifacts_ready() and len(found) > 0

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "composer_text" not in st.session_state:
        st.session_state["composer_text"] = ""
    if "is_analyzing" not in st.session_state:
        st.session_state["is_analyzing"] = False

    # Centered chat stage for dominant visual focus
    _, stage, _ = st.columns([0.35, 5.3, 0.35])
    with stage:
        status_cls = " ready" if ready else ""
        status_text = "AI Analysis Ready" if ready else "Models Unavailable"
        st.markdown(
            f"""
<div class="chat-shell-header">
  <div class="chat-assistant-id">
    <div class="chat-avatar" aria-hidden="true">✦</div>
    <div>
      <div class="chat-title">CINE·SCOPE AI · Movie Review Intelligence</div>
      <div class="chat-subtitle">Understand the sentiment behind every movie review.</div>
    </div>
  </div>
  <div class="chat-status-pill{status_cls}">● {html.escape(status_text)}</div>
</div>
""",
            unsafe_allow_html=True,
        )

        if not ready:
            st.error(
                "Inference cannot run because trained `.keras` models or saved vocabulary/configuration artifacts "
                "are missing from `outputs/`."
            )
            return

        missing = [name for name in MODEL_NAMES if name not in found]
        if missing:
            st.warning("Some trained models are missing: " + ", ".join(missing))

        try:
            config, word2idx = get_artifacts(
                artifact_cache_key(ART / "config.json"),
                artifact_cache_key(ART / "vocab.json"),
            )
            max_len = int(config["MAX_LEN"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            st.error(f"Could not load saved vocabulary and configuration: {exc}")
            return

        # Conversation thread or welcome state
        history = st.session_state["chat_history"]
        if not history:
            st.markdown(
                """
<div class="chat-welcome-box">
  <div class="chat-welcome-motif" aria-hidden="true">◈</div>
  <h2>What did you think of the movie?</h2>
  <p>
    Share your movie review and let our four deep learning models analyze its sentiment.
    Pick a sample review chip below or paste your own critique into the composer.
  </p>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            for turn_idx, turn in enumerate(history):
                word_cnt = len(turn["review"].split())
                char_cnt = len(turn["review"])
                st.markdown(
                    f"""
<div class="chat-msg-user">
  <div class="chat-msg-meta">
    <span>You · Movie Review</span>
    <span>{char_cnt:,} chars · {word_cnt:,} words</span>
  </div>
  <div class="chat-msg-body">{html.escape(turn['review'])}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

                with st.container():
                    st.markdown(
                        f"""
<div class="chat-msg-assistant">
  <div class="chat-msg-meta">
    <span>✦ CINE·SCOPE AI</span>
    <span>{html.escape(turn['mode'])}</span>
  </div>
""",
                        unsafe_allow_html=True,
                    )
                    info = turn["info"]
                    diag = turn["token_diag"]

                    if info["truncated"]:
                        st.warning(
                            f"Review exceeded {max_len} tokens ({info['n_words']:,} normalized words). "
                            f"Only the first {max_len} tokens were evaluated."
                        )
                    if info["unknown_share"] > 0.5:
                        st.warning(
                            f"High OOV share ({info['unknown_share']:.1%}): over half of the tokens "
                            "were outside the saved 10,000-word vocabulary."
                        )

                    if turn["mode"] == "Compare All Models":
                        _render_compare_response(turn["predictions"], len(MODEL_NAMES))
                    else:
                        _render_single_response(turn["predictions"][0], info, max_len)

                    with st.expander(
                        f"Preprocessing & Tokenization Diagnostics (Turn {turn_idx + 1})",
                        expanded=False,
                    ):
                        d1, d2, d3, d4, d5 = st.columns(5)
                        d1.metric("Original Chars", f"{diag['original_chars']:,}")
                        d2.metric("Token Count", f"{info['n_words']:,}")
                        d3.metric("Sequence Length", f"{max_len}")
                        d4.metric("OOV Tokens", f"{diag['oov_count']:,} ({info['unknown_share']:.1%})")
                        d5.metric("Truncated", f"{diag['truncated_count']:,} cut" if info["truncated"] else "No")

                        if diag["oov_unique"]:
                            chips = "".join(
                                f'<span class="token-chip">{html.escape(tok)}</span>'
                                for tok in diag["oov_unique"][:25]
                            )
                            st.markdown(
                                f"**OOV words mapped to `<OOV>`:**<div class='token-strip'>{chips}</div>",
                                unsafe_allow_html=True,
                            )
                        if diag["truncated_preview"]:
                            st.caption(
                                "Truncated tail preview: "
                                + " ".join(diag["truncated_preview"])
                                + (" ..." if diag["truncated_count"] > 24 else "")
                            )
                        st.caption("Normalized text passed to encoder:")
                        st.code(info["cleaned_text"][:2000] or "(Empty after cleaning)")

                    with st.expander("Copy Result Summary", expanded=False):
                        st.code(_format_copy_summary(turn), language="text")

                    st.markdown("</div>", unsafe_allow_html=True)

        # Sample review suggestion chips (populate without auto-submitting)
        st.markdown('<div class="sidebar-section">Sample Review Suggestions (Click to Load)</div>', unsafe_allow_html=True)
        chip_cols = st.columns(len(SAMPLE_CHIPS), gap="small")
        for col, (label, sample_text) in zip(chip_cols, SAMPLE_CHIPS):
            with col:
                st.button(
                    label,
                    key=f"chip_{label}",
                    width="stretch",
                    on_click=_populate_composer,
                    args=(sample_text,),
                )

        # Docked Chat Composer + Model Selection Controls
        st.markdown(
            """
<div class="composer-shell">
  <div class="composer-label-row">
    <span class="composer-title">✦ Message CINE·SCOPE AI</span>
    <span class="composer-hint">Your review will be analyzed using our deep learning models.</span>
  </div>
""",
            unsafe_allow_html=True,
        )

        default_model, default_basis = default_analyzer_model(data, found)
        ctrl_left, ctrl_right = st.columns([1.25, 1.45], gap="medium")
        with ctrl_left:
            mode = st.segmented_control(
                "Analysis Mode",
                ["Compare All Models", "Single Model"],
                default="Compare All Models" if len(found) >= 2 else "Single Model",
                key="analyzer_mode_control",
            )
            if mode is None:
                mode = "Compare All Models" if len(found) >= 2 else "Single Model"
        with ctrl_right:
            default_idx = found.index(default_model) if default_model in found else 0
            selected_single = st.selectbox(
                "Single-Model Engine",
                found,
                index=default_idx,
                disabled=(mode == "Compare All Models"),
                key="analyzer_single_select",
                help=(
                    f"Defaults to {default_model} ({default_basis}). "
                    "Disabled when Compare All Models is active."
                ),
            )

        review_input = st.text_area(
            "Review Message",
            key="composer_text",
            height=155,
            label_visibility="collapsed",
            placeholder="Write or paste your movie review here...",
        )

        meta_left, meta_right = st.columns([2.2, 1.5], gap="small")
        with meta_left:
            st.caption(
                f"{len(review_input):,} / {MAX_REVIEW_CHARS:,} characters · "
                f"{len(review_input.split()):,} words · Sequence cap: {max_len} tokens"
                + (f" · Default single model: {default_model} ({default_basis})" if default_basis else "")
            )
        with meta_right:
            btn_send, btn_new, btn_clear = st.columns([1.4, 1.0, 1.1], gap="small")
            send_clicked = btn_send.button(
                "✦ Analyze",
                type="primary",
                width="stretch",
                disabled=st.session_state["is_analyzing"],
                key="chat_send_btn",
            )
            btn_new.button(
                "New Input",
                width="stretch",
                on_click=_clear_composer,
                key="chat_new_btn",
            )
            btn_clear.button(
                "Reset Chat",
                width="stretch",
                disabled=len(history) == 0,
                on_click=_clear_conversation,
                key="chat_reset_btn",
            )

        st.markdown("</div>", unsafe_allow_html=True)

        if send_clicked:
            valid, message = validate_review(review_input)
            if not valid:
                st.error(message)
                return

            models_to_run = found if mode == "Compare All Models" else [selected_single]
            st.session_state["is_analyzing"] = True
            try:
                model_input, info = encode_review(review_input, word2idx, max_len)
                token_diag = analyze_tokens_for_display(review_input, word2idx, max_len)
                predictions = []
                with st.spinner("Analyzing your review..."):
                    for name in models_to_run:
                        path = model_file(name, MODELS)
                        model = get_model(name, path.stat().st_mtime_ns)
                        probability = predict_probability(model, model_input)
                        if not 0.0 <= probability <= 1.0:
                            raise ValueError(f"{name} returned a score outside [0, 1].")
                        label, score = describe_prediction(probability)
                        predictions.append(
                            {
                                "Model": name,
                                "Prediction": label,
                                "Model score": score,
                                "P(positive)": probability,
                                "P(negative)": 1.0 - probability,
                            }
                        )
            except (
                OSError,
                ValueError,
                ImportError,
                RuntimeError,
                TypeError,
                IndexError,
                KeyError,
            ) as exc:
                st.error(
                    f"Analysis failed: {exc}. Your review text has been preserved—you can adjust or retry."
                )
                return
            finally:
                st.session_state["is_analyzing"] = False

            st.session_state["chat_history"].append(
                {
                    "review": review_input,
                    "mode": mode,
                    "models": list(models_to_run),
                    "predictions": predictions,
                    "info": info,
                    "token_diag": token_diag,
                }
            )
            st.rerun()
