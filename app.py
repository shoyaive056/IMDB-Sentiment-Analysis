"""Streamlit interface for the IMDB recurrent-model comparison project."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from src.inference import (  # noqa: E402
    MAX_REVIEW_CHARS,
    MODEL_NAMES,
    describe_prediction,
    encode_review,
    load_model,
    load_config_and_vocab,
    model_file,
    predict_probability,
    validate_review,
)

OUT = BASE / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODELS = OUT / "models"
ART = OUT / "artifacts"

PAGE_NAMES = [
    "Overview",
    "Review Analyzer",
    "Model Comparison",
    "Performance Dashboard",
    "Error Analysis",
    "Dataset Explorer",
    "About & Methodology",
]

PAGE_ICONS = {
    "Overview": "◈",
    "Review Analyzer": "✦",
    "Model Comparison": "⇄",
    "Performance Dashboard": "▥",
    "Error Analysis": "⌁",
    "Dataset Explorer": "▤",
    "About & Methodology": "ⓘ",
}

EXAMPLES = {
    "Positive": (
        "An absolutely wonderful film. The acting was superb and the story kept me "
        "hooked until the very end."
    ),
    "Negative": (
        "This was a complete waste of time. The plot made no sense and the acting "
        "was terrible."
    ),
    "Mixed": (
        "The performances were excellent and the music was beautiful, but the story "
        "felt slow and the ending was disappointing."
    ),
    "Negation": (
        "I expected this movie to be good, but it was not enjoyable and I would not "
        "recommend it."
    ),
}

METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]
MODEL_COLORS = ["#7C65FF", "#2BB5B0", "#4F86F7", "#FB7185"]
SELECTION_METRIC = "Validation F1-score"
OPTIONAL_COMPARISON_COLUMNS = [
    SELECTION_METRIC,
    "Training time (s)",
    "Epochs run",
    "Parameters",
]

st.set_page_config(
    page_title="IMDB Sentiment Lab",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.stApp {
    background:
        radial-gradient(ellipse at 82% 0%, rgba(86, 74, 190, .12), transparent 34rem),
        #0a1020;
    color: #e8edf8;
}
.block-container {max-width: 1440px; padding: 2rem clamp(1.2rem, 3vw, 3rem) 3.5rem;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101a31 0%, #0c1427 100%);
    border-right: 1px solid rgba(148, 163, 184, .14);
}
[data-testid="stSidebar"] > div:first-child {background: transparent;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color: #9eacc4;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {border-radius: 10px;}
[data-testid="stSidebar"] [role="radio"][aria-checked="true"] {
    background: rgba(124, 101, 255, .16);
    border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(148, 163, 184, .08);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-weight: 560;
    color: #d7def0;
}
.sidebar-brand {
    display: flex; align-items: center; gap: .75rem;
    padding: .3rem 0 1rem;
}
.sidebar-mark {
    width: 2.6rem; height: 2.6rem; display: grid; place-items: center;
    border-radius: 12px; color: #fff; font-size: 1.25rem; font-weight: 800;
    background: linear-gradient(135deg, #7c65ff, #2bb5b0);
    box-shadow: 0 8px 22px rgba(83, 91, 220, .24);
}
.sidebar-title {color: #f3f5ff; font-weight: 750; line-height: 1.15;}
.sidebar-subtitle {color: #9eacc4; font-size: .75rem; margin-top: .2rem;}
.sidebar-section {
    color: #71819e; font-size: .68rem; font-weight: 700;
    letter-spacing: .12em; text-transform: uppercase; margin: .6rem 0 .35rem;
}
.model-status-list {display: grid; gap: .45rem; margin-top: .5rem;}
.model-status-row {
    display: flex; align-items: center; gap: .5rem;
    color: #d5deef; font-size: .78rem;
}
.status-dot {
    width: .48rem; height: .48rem; flex: 0 0 .48rem; border-radius: 50%;
    background: #65728a;
}
.status-dot.ready {background: #34d399; box-shadow: 0 0 0 3px rgba(52, 211, 153, .12);}
.status-label {margin-left: auto; color: #8190a8; font-size: .63rem; letter-spacing: .04em;}
.page-header {
    display: flex; align-items: center; gap: 1rem;
    padding: 1.25rem 1.4rem; margin: 0 0 1.35rem;
    border: 1px solid rgba(148, 163, 184, .16); border-radius: 18px;
    background: linear-gradient(115deg, rgba(89, 72, 196, .17), rgba(31, 145, 155, .08));
}
.page-header-mark {
    width: 3rem; height: 3rem; flex: 0 0 3rem;
    display: grid; place-items: center; border-radius: 13px;
    color: #dcd7ff; font-size: 1.25rem;
    background: rgba(124, 101, 255, .17);
    border: 1px solid rgba(167, 151, 255, .22);
}
.page-eyebrow {color: #a7b2c8; font-size: .68rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase;}
.page-title {color: #f3f5ff; font-size: clamp(1.45rem, 2.5vw, 2rem); font-weight: 760; line-height: 1.2; margin: .15rem 0 .25rem;}
.page-description {color: #b1bdd2; font-size: .93rem; line-height: 1.5; margin: 0;}
.hero {
    padding: clamp(1.4rem, 3vw, 2.2rem);
    border: 1px solid rgba(148, 163, 184, .18);
    border-radius: 20px;
    background: linear-gradient(120deg, rgba(89, 72, 196, .2), rgba(31, 145, 155, .09));
    margin-bottom: 1.25rem;
}
.hero h1 {font-size: clamp(1.85rem, 3.5vw, 2.7rem); line-height: 1.15; margin: .35rem 0 .65rem;}
.hero p {font-size: 1rem; max-width: 850px; color: #c3cde0; margin-bottom: .2rem;}
.eyebrow {color: #b4aaff; font-size: .7rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase;}
.feature-card {
    border: 1px solid rgba(148, 163, 184, .16);
    border-radius: 15px;
    padding: 1rem 1.05rem;
    height: 100%;
    background: linear-gradient(145deg, rgba(22, 34, 58, .92), rgba(16, 25, 44, .9));
}
.feature-card h3 {color: #f1f4ff; font-size: 1rem; margin: .1rem 0 .5rem;}
.feature-card p {color: #aebbd0; font-size: .88rem; line-height: 1.5; margin: 0;}
.status-pill {
    display: inline-block; border-radius: 999px; padding: .3rem .7rem;
    border: 1px solid rgba(148, 163, 184, .24); font-size: .8rem;
}
.result-card {
    border: 1px solid rgba(148, 163, 184, .2);
    border-radius: 16px; padding: 1.15rem 1.3rem;
    background: #111b30; margin: .4rem 0;
}
.result-card.positive {border-left: 4px solid #34d399;}
.result-card.negative {border-left: 4px solid #fb7185;}
.result-label {color: #a7b2c8; font-size: .72rem; text-transform: uppercase; letter-spacing: .1em;}
.result-value {color: #f4f6ff; font-size: 1.7rem; font-weight: 760; margin: .25rem 0;}
.result-card.positive .result-value {color: #6ee7b7;}
.result-card.negative .result-value {color: #fda4af;}
.workflow {font-weight: 650; line-height: 2; color: #d7def0;}
div[data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, .16); border-radius: 14px;
    padding: .85rem 1rem; background: linear-gradient(145deg, rgba(22, 34, 58, .85), rgba(16, 25, 44, .85));
}
.block-container h1, .block-container h2, .block-container h3 {color: #f0f3ff;}
div[data-testid="stMetricLabel"] p {color: #aab7cd; font-size: .78rem;}
div[data-testid="stMetricValue"] p {
    color: #f3f5ff; font-size: clamp(1.25rem, 1.8vw, 1.65rem) !important;
}
.stButton > button {
    min-height: 2.65rem; border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, .22);
    background: rgba(24, 37, 62, .72); color: #eef2ff;
    font-weight: 650; transition: border-color .16s ease, transform .16s ease, background .16s ease;
}
.stButton > button:hover {border-color: rgba(167, 151, 255, .65); background: rgba(124, 101, 255, .13); transform: translateY(-1px);}
.stButton > button[kind="primary"] {
    color: #fff; border: 0;
    background: linear-gradient(105deg, #7157e8, #4d70de);
    box-shadow: 0 6px 18px rgba(89, 72, 196, .2);
}
[data-testid="stTextArea"] textarea {
    background: #0e182b; color: #eef2ff;
    border: 1px solid rgba(148, 163, 184, .28); border-radius: 12px;
}
[data-testid="stTextArea"] textarea:focus {border-color: #9b8cff; box-shadow: 0 0 0 1px #9b8cff;}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid rgba(148, 163, 184, .16); border-radius: 12px; overflow: hidden;
}
[data-testid="stExpander"] {
    border: 1px solid rgba(148, 163, 184, .16); border-radius: 12px;
    background: rgba(17, 27, 48, .55);
}
[data-testid="stTabs"] button[role="tab"] {font-weight: 650;}
hr {border-color: rgba(148, 163, 184, .15);}
@media (max-width: 760px) {
    .block-container {padding: 1.1rem 1rem 2rem;}
    .page-header {align-items: flex-start; padding: 1rem; gap: .75rem;}
    .page-header-mark {width: 2.5rem; height: 2.5rem; flex-basis: 2.5rem;}
    .hero {border-radius: 16px;}
    [data-testid="stHorizontalBlock"] {flex-wrap: wrap; gap: .65rem;}
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {flex: 1 1 235px !important; min-width: 0;}
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {scroll-behavior: auto !important; transition-duration: .01ms !important;}
}
</style>
""",
    unsafe_allow_html=True,
)


def read_json(path):
    """Read an optional JSON result file, reporting malformed files explicitly."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        st.warning(f"Could not read `{path.relative_to(BASE)}`: {exc}")
        return None


def read_csv(path, **kwargs):
    """Read an optional CSV result file, reporting malformed files explicitly."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.warning(f"Could not read `{path.relative_to(BASE)}`: {exc}")
        return None


def show_image(path, caption):
    path = Path(path)
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch", alt=caption)
    else:
        st.info(f"{path.name} is not available yet. Generate it by running the notebook.")


def available_models():
    return [name for name in MODEL_NAMES if model_file(name, MODELS).is_file()]


def model_file_status():
    return {name: model_file(name, MODELS).is_file() for name in MODEL_NAMES}


def model_status_text(found):
    count = len(found)
    if count == len(MODEL_NAMES):
        return "All four trained models are available."
    if count:
        return f"{count} of {len(MODEL_NAMES)} trained models are available."
    return "No trained model files are available yet."


def artifacts_ready():
    return (ART / "config.json").is_file() and (ART / "vocab.json").is_file()


@st.cache_resource(show_spinner="Loading the saved vocabulary and settings...")
def get_artifacts(config_mtime, vocab_mtime):
    del config_mtime, vocab_mtime
    config, word2idx = load_config_and_vocab(ART)
    if not isinstance(config, dict) or not isinstance(word2idx, dict):
        raise ValueError("The configuration or vocabulary file has an invalid format.")
    if "MAX_LEN" not in config or "VOCAB_SIZE" not in config:
        raise ValueError("The saved configuration is missing MAX_LEN or VOCAB_SIZE.")
    if "<OOV>" not in word2idx:
        raise ValueError("The saved vocabulary does not contain its required <OOV> token.")
    return config, word2idx


@st.cache_resource(show_spinner="Loading the trained model...")
def get_model(name, model_mtime):
    del model_mtime
    return load_model(model_file(name, MODELS))


def artifact_cache_key(path):
    return path.stat().st_mtime_ns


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


def navigate_to(page_name):
    st.session_state["current_page"] = page_name


def set_review_example(text):
    st.session_state["review_text"] = text
    st.session_state.pop("analysis_result", None)


def clear_review():
    st.session_state["review_text"] = ""
    st.session_state.pop("analysis_result", None)


def render_page_header(title, description):
    st.markdown(
        f"""
<div class="page-header">
  <div class="page-header-mark" aria-hidden="true">{PAGE_ICONS[title]}</div>
  <div>
    <div class="page-eyebrow">IMDB Sentiment Lab · Deep Learning</div>
    <h1 class="page-title">{title}</h1>
    <p class="page-description">{description}</p>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_sidebar():
    st.sidebar.markdown(
        """
<div class="sidebar-brand">
  <div class="sidebar-mark" aria-hidden="true">IM</div>
  <div><div class="sidebar-title">IMDB Sentiment Lab</div>
  <div class="sidebar-subtitle">Recurrent model studio</div></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="sidebar-section">Workspace</div>', unsafe_allow_html=True)
    st.sidebar.radio(
        "Project sections",
        PAGE_NAMES,
        key="current_page",
        format_func=lambda name: f"{PAGE_ICONS[name]}  {name}",
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    status = model_file_status()
    rows = "".join(
        f'<div class="model-status-row"><span class="status-dot{" ready" if status[name] else ""}"></span>'
        f'<span>{name}</span><span class="status-label">{"READY" if status[name] else "MISSING"}</span></div>'
        for name in MODEL_NAMES
    )
    st.sidebar.markdown(
        f'<div class="sidebar-section">Model artifacts · {sum(status.values())}/{len(MODEL_NAMES)}</div>'
        f'<div class="model-status-list">{rows}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Predictions use saved model weights and the training vocabulary.")
    return st.session_state["current_page"]


def render_overview(data):
    st.markdown(
        """
<div class="hero">
  <div class="eyebrow">Deep Learning Lab · Model comparison</div>
  <h1>Understand the sentiment behind a movie review.</h1>
  <p>Explore a real IMDB review-classification pipeline and compare a Simple RNN,
  LSTM, GRU, and Bidirectional LSTM. Predictions and performance are shown only
  when the corresponding trained files and notebook results are available.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    intro, action = st.columns([3, 1])
    with intro:
        st.markdown(
            "**The task:** classify English movie reviews as positive or negative. "
            "The notebook cleans and encodes the text, trains four recurrent models "
            "under shared settings, then evaluates them on a held-out test split."
        )
    with action:
        st.button(
            "Analyze a review",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("Review Analyzer",),
        )
        st.button(
            "View comparison",
            width="stretch",
            on_click=navigate_to,
            args=("Model Comparison",),
        )

    st.subheader("Project at a glance")
    inspection = read_json(TAB / "s1_data_inspection.json")
    split = read_csv(TAB / "s6_split_summary.csv")
    config = read_json(ART / "config.json")
    counts = model_file_status()
    metrics = st.columns(4)
    metrics[0].metric(
        "Cleaned reviews",
        f"{inspection['final_rows']:,}"
        if inspection and isinstance(inspection.get("final_rows"), int)
        else "Unavailable",
    )
    if split is not None and {"split", "share_%"}.issubset(split.columns):
        sizes = dict(zip(split["split"], split["share_%"]))
        split_value = "/".join(
            f"{float(sizes[name]):.0f}" if name in sizes and pd.notna(sizes[name]) else "n/a"
            for name in ("train", "validation", "test")
        )
    else:
        split_value = "Unavailable"
    metrics[1].metric("Data split", split_value)
    metrics[1].caption("Train / validation / test (%)")
    metrics[2].metric(
        "Vocabulary",
        f"{config['VOCAB_SIZE']:,}" if config and "VOCAB_SIZE" in config else "Unavailable",
    )
    metrics[2].caption(
        f"Max sequence: {config['MAX_LEN']} tokens"
        if config and "MAX_LEN" in config
        else "Maximum sequence unavailable"
    )
    metrics[3].metric("Models ready", f"{sum(counts.values())} / {len(MODEL_NAMES)}")

    st.subheader("The four models")
    cards = st.columns(4)
    descriptions = {
        "Simple RNN": "A basic recurrent network that carries information through the sequence.",
        "LSTM": "A gated recurrent network designed to retain useful information over longer sequences.",
        "GRU": "A gated recurrent network with a simpler gate structure than an LSTM.",
        "Bidirectional LSTM": "An LSTM that processes each review in both forward and reverse directions.",
    }
    for column, name in zip(cards, MODEL_NAMES):
        with column:
            st.markdown(
                f'<div class="feature-card"><h3>{name}</h3>'
                f'<p>{descriptions[name]}</p></div>',
                unsafe_allow_html=True,
            )

    st.subheader("Saved test snapshot")
    if data is None or not {"F1-score", "Accuracy"}.issubset(data.columns):
        st.info("Saved final-test metrics are unavailable in this deployment copy.")
    else:
        f1_model = best_model_for(data, "F1-score")
        accuracy_model = best_model_for(data, "Accuracy")
        if f1_model is None or accuracy_model is None:
            st.info("The saved test table does not contain usable F1 or accuracy values.")
        else:
            snapshot = st.columns(2)
            snapshot[0].metric("Highest recorded test F1", f"{data.loc[f1_model, 'F1-score']:.4f}")
            snapshot[0].caption(f1_model)
            snapshot[1].metric("Highest recorded test accuracy", f"{data.loc[accuracy_model, 'Accuracy']:.4f}")
            snapshot[1].caption(accuracy_model)
            st.caption("Descriptive held-out test results only; the comparison file does not record validation F1.")

    st.subheader("How the system works")
    st.markdown(
        '<div class="workflow">Review text → shared preprocessing → word IDs → '
        'trained recurrent model → sentiment score</div>',
        unsafe_allow_html=True,
    )
    st.caption(model_status_text(available_models()))

    if data is None:
        st.info(
            "No model comparison results are present yet. Run the notebook training "
            "and evaluation stages, then copy its generated outputs into this project."
        )
    else:
        selected_model = best_model_for(data, SELECTION_METRIC)
        if selected_model is not None:
            st.success(
                f"Selected using validation F1: **{selected_model}** "
                f"({data.loc[selected_model, SELECTION_METRIC]:.4f}). "
                "The test results remain the final comparison."
            )
        else:
            st.info(
                "Saved evaluation results are available, but this comparison table "
                "does not record validation F1 for model selection."
            )


def render_analyzer(data):
    render_page_header(
        "Review Analyzer",
        "Run a review through the saved preprocessing pipeline and one or more trained models.",
    )
    found = available_models()
    missing = [name for name in MODEL_NAMES if name not in found]
    if not artifacts_ready() or not found:
        st.warning(
            "Real predictions are unavailable because the trained models or saved "
            "vocabulary/configuration are missing. Run the notebook first; no demo "
            "predictions are substituted."
        )
        return
    if missing:
        st.warning(
            "Some model files are missing. You can use the available models, but "
            "a four-model comparison is incomplete: " + ", ".join(missing)
        )

    try:
        config, word2idx = get_artifacts(
            artifact_cache_key(ART / "config.json"),
            artifact_cache_key(ART / "vocab.json"),
        )
        max_len = int(config["MAX_LEN"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        st.error(f"Could not load the saved vocabulary/settings: {exc}")
        return

    controls, input_area = st.columns([1, 2], gap="large")
    with controls:
        st.markdown("#### Analysis setup")
        selected_model = best_model_for(data, SELECTION_METRIC)
        default_index = found.index(selected_model) if selected_model in found else 0
        selected = st.selectbox("Model", found, index=default_index)
        compare_all = st.checkbox(
            f"Compare all available models ({len(found)} of {len(MODEL_NAMES)})",
            value=False,
            disabled=len(found) < 2,
        )
        st.markdown("#### Try an example")
        for label, example in EXAMPLES.items():
            st.button(
                f"Use {label.lower()} example",
                key=f"example_{label}",
                width="stretch",
                on_click=set_review_example,
                args=(example,),
            )

    selected_models = found if compare_all else [selected]
    with input_area:
        review = st.text_area(
            "Movie review",
            key="review_text",
            height=220,
            placeholder="Paste or type a movie review here...",
            help=f"Reviews longer than {MAX_REVIEW_CHARS:,} characters are rejected.",
        )
        st.caption(
            f"{len(review):,} / {MAX_REVIEW_CHARS:,} characters · "
            f"{len(review.split()):,} words"
        )
        action, clear = st.columns([3, 1])
        analyze = action.button(
            "Analyze review",
            type="primary",
            width="stretch",
        )
        clear.button("Clear", width="stretch", on_click=clear_review)

    if analyze:
        valid, message = validate_review(review)
        if not valid:
            st.session_state.pop("analysis_result", None)
            st.error(message)
            return

        try:
            model_input, info = encode_review(review, word2idx, max_len)
        except (KeyError, TypeError, ValueError) as exc:
            st.session_state.pop("analysis_result", None)
            st.error(f"Could not encode this review with the saved vocabulary: {exc}")
            return

        predictions = []
        try:
            with st.spinner("Running the saved model weights..."):
                for name in selected_models:
                    path = model_file(name, MODELS)
                    model = get_model(name, path.stat().st_mtime_ns)
                    probability = predict_probability(model, model_input)
                    if not 0.0 <= probability <= 1.0:
                        raise ValueError(
                            f"{name} returned a score outside the [0, 1] range."
                        )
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
            st.session_state.pop("analysis_result", None)
            st.error(f"Could not run a trained model: {exc}")
            st.caption(
                "Confirm that the .keras model was saved successfully and that the "
                "installed TensorFlow/Keras version can load it."
            )
            return

        st.session_state["analysis_result"] = {
            "review": review,
            "models": selected_models,
            "predictions": predictions,
            "info": info,
        }

    result = st.session_state.get("analysis_result")
    if result is None:
        return
    if result["review"] != review or result["models"] != selected_models:
        st.info("Your review or model selection has changed. Analyze again to refresh the result.")
        return

    info = result["info"]
    predictions = result["predictions"]
    if info["truncated"]:
        st.warning(
            f"This review contains {info['n_words']:,} words. The model reads only "
            f"the first {max_len:,}."
        )
    if info["unknown_share"] > 0.5:
        st.warning(
            "More than half of the review words are outside the saved vocabulary. "
            "Treat the result cautiously."
        )

    st.markdown("### Prediction")
    first = predictions[0]
    sentiment_class = first["Prediction"].lower()
    st.markdown(
        f'<div class="result-card {sentiment_class}"><div class="result-label">{first["Model"]}</div>'
        f'<div class="result-value">{first["Prediction"]}</div>'
        f'<div>Predicted-class model score: <b>{first["Model score"]:.1%}</b></div>'
        f'<div class="result-label">Not calibrated confidence</div></div>',
        unsafe_allow_html=True,
    )
    st.progress(float(first["P(positive)"]), text="P(positive) model score")
    st.caption(
        f"P(positive) = {first['P(positive)']:.3f} · "
        f"P(negative) = {1 - first['P(positive)']:.3f}. "
        "These sigmoid outputs are model scores, not calibrated confidence estimates."
    )
    st.markdown("**Submitted review**")
    st.write(review)
    st.info(
        "The model score indicates which side of the 0.5 decision threshold the "
        "model produced. It is not an explanation of the words or reasoning behind "
        "the classification."
    )

    if compare_all:
        st.markdown("### Available-model comparison")
        result_table = pd.DataFrame(predictions)
        st.dataframe(
            result_table.style.format(
                {
                    "Model score": "{:.1%}",
                    "P(positive)": "{:.3f}",
                    "P(negative)": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.bar_chart(
            result_table.set_index("Model")[["P(positive)", "P(negative)"]],
            color=["#34D399", "#FB7185"],
            x_label="Model",
            y_label="Model score",
        )
        labels = {row["Prediction"] for row in predictions}
        if len(found) == len(MODEL_NAMES) and len(labels) == 1:
            st.success(f"All four trained models agree on **{next(iter(labels))}**.")
        elif len(labels) == 1:
            st.info(f"All {len(found)} available models agree on **{next(iter(labels))}**.")
        else:
            st.warning("The available models disagree on this review.")

    with st.expander("Preprocessing details"):
        st.write(
            f"Words after preprocessing: **{info['n_words']:,}** · "
            f"Unknown-word share: **{info['unknown_share']:.1%}** · "
            f"Sequence length: **{max_len:,}**"
        )
        st.code(info["cleaned_text"][:2000] or "(No words remain after preprocessing)")


def render_model_comparison(data):
    render_page_header(
        "Model Comparison",
        "Compare only the evaluation metrics recorded by the notebook; no values are generated by the app.",
    )
    if data is None:
        st.info(
            "No evaluation table is available. Run notebook training and evaluation "
            "to generate `outputs/tables/s9_model_comparison.csv`."
        )
        return

    available_metrics = [
        metric
        for metric in METRICS + [SELECTION_METRIC]
        if metric in data.columns
    ]
    if not available_metrics:
        st.warning("The comparison file does not contain usable evaluation metrics.")
        st.dataframe(data, width="stretch")
        return

    default_metric = SELECTION_METRIC if SELECTION_METRIC in available_metrics else "F1-score"
    metric = st.selectbox(
        "Highlight models by metric",
        available_metrics,
        index=available_metrics.index(default_metric),
    )
    winner = best_model_for(data, metric)
    if winner is not None:
        if metric == SELECTION_METRIC:
            st.success(
                f"Selected model by validation F1: **{winner}** "
                f"({data.loc[winner, metric]:.4f})."
            )
        else:
            st.info(
                f"Highest final-test **{metric}**: **{winner}** "
                f"({data.loc[winner, metric]:.4f}). This is a metric comparison, "
                "not the model-selection rule."
            )
    st.caption(
        "The selector ranks the metric shown; it does not establish which model was selected during training. "
        "Accuracy, precision, recall, model size, and runtime describe different trade-offs."
    )
    if SELECTION_METRIC not in data.columns:
        st.info(
            "This saved table contains final-test metrics but no validation F1 column. "
            "The app therefore cannot verify the training-time model-selection result."
        )

    left, right = st.columns([1, 1.2])
    with left:
        st.markdown(f"#### {metric} by model")
        st.bar_chart(
            data[metric].dropna().sort_values(ascending=False),
            color="#7C65FF",
            x_label="Model",
            y_label=metric,
        )
    with right:
        st.markdown("#### Recorded results")
        columns = list(dict.fromkeys(
            available_metrics
            + [column for column in OPTIONAL_COMPARISON_COLUMNS if column in data.columns]
        ))
        st.dataframe(data[columns].style.format(precision=4), width="stretch")

    with st.expander("What the metrics mean"):
        st.markdown(
            "- **Accuracy:** fraction of all test reviews classified correctly.\n"
            "- **Precision:** among reviews predicted positive, fraction that are positive.\n"
            "- **Recall:** among positive reviews, fraction the model identifies.\n"
            "- **F1-score:** harmonic mean of precision and recall.\n"
            "- **Training time:** measured wall-clock time for the notebook's model fit; hardware and runtime affect it.\n"
            "- **Epochs / parameters:** training duration and model size, when present in the saved table."
        )
    st.caption("The saved values are final-test results; use validation data for model selection.")


def render_dashboard(data):
    render_page_header(
        "Performance Dashboard",
        "Review saved evaluation evidence, confusion matrices, and training curves.",
    )
    summary, matrices, curves, reports = st.tabs(
        ["Summary", "Confusion matrices", "Training curves", "Classification reports"]
    )

    with summary:
        if data is None:
            st.info("The notebook's evaluation table is not available yet.")
        else:
            available_metrics = [metric for metric in METRICS if metric in data.columns]
            if available_metrics:
                best_by_metric = {
                    metric: best_model_for(data, metric) for metric in available_metrics
                }
                cards = st.columns(len(available_metrics))
                for column, metric in zip(cards, available_metrics):
                    name = best_by_metric[metric]
                    value = data.loc[name, metric] if name is not None else float("nan")
                    with column:
                        st.metric(
                            f"Highest test {metric}",
                            f"{value:.4f}" if pd.notna(value) else "Unavailable",
                        )
                        st.caption(name or "No recorded value")
                selected_model = best_model_for(data, SELECTION_METRIC)
                if selected_model is not None:
                    st.success(
                        f"Model selected by validation F1: **{selected_model}** "
                        f"({data.loc[selected_model, SELECTION_METRIC]:.4f})."
                    )
                else:
                    st.info(
                        "Validation F1 is not present in the saved comparison table, "
                        "so the training-time selection cannot be confirmed here."
                    )
            st.caption(
                "Each value is read from the saved final-test comparison table. "
                "For the full model-by-model chart and results table, use Model Comparison."
            )

    with matrices:
        st.markdown(
            "Rows represent true labels and columns represent predicted labels. "
            "Diagonal cells are correct predictions; off-diagonal cells are errors."
        )
        show_image(FIG / "s9_confusion_matrices.png", "Test-set confusion matrices")

    with curves:
        st.markdown(
            "Training curves show performance on examples used to fit the model. "
            "Validation curves show performance on a separate split used for early stopping."
        )
        left, right = st.columns(2)
        with left:
            show_image(FIG / "s9_accuracy_curves.png", "Training and validation accuracy")
        with right:
            show_image(FIG / "s9_loss_curves.png", "Training and validation loss")

    with reports:
        st.markdown(
            "Per-class precision, recall, and F1-score from the final held-out test evaluation."
        )
        for name in MODEL_NAMES:
            path = TAB / f"s9_classification_report_{name.replace(' ', '_')}.csv"
            with st.expander(name):
                report = read_csv(path, index_col=0)
                if report is None:
                    st.info(f"{path.name} is not available yet.")
                else:
                    st.dataframe(report, width="stretch")


def render_error_analysis():
    render_page_header(
        "Error Analysis",
        "Explore saved test-set error records and compare model outputs on those records.",
    )

    length_data = read_csv(TAB / "s9_accuracy_by_length.csv", index_col=0)
    if length_data is None:
        st.info(
            "Review-length accuracy is not available yet. Run the notebook's "
            "evaluation and error-analysis stages."
        )
    else:
        st.subheader("Accuracy by review length")
        st.dataframe(length_data, width="stretch")
        st.bar_chart(
            length_data.T,
            color=MODEL_COLORS,
            x_label="Review length",
            y_label="Accuracy",
        )

    st.subheader("Inspect saved error records")
    error_sets = {
        "False negatives": "s9_false_negatives.csv",
        "False positives": "s9_false_positives.csv",
        "Wrong for all models": "s9_wrong_for_all_models.csv",
    }
    selected_set = st.radio(
        "Saved error set",
        list(error_sets),
        horizontal=True,
    )
    path = TAB / error_sets[selected_set]
    data = read_csv(path)
    if data is None:
        st.info(f"{path.name} is not available in this deployment copy.")
        return
    if data.empty:
        st.info("This saved analysis contains no rows.")
        return
    if "label" not in data.columns:
        st.warning("The saved error records do not contain true sentiment labels.")
        return

    labels = pd.to_numeric(data["label"], errors="coerce")
    st.caption(
        "These are notebook-saved test examples. The false-negative and false-positive "
        "files are preselected subsets; filtering another model shows its outputs on "
        "those saved examples, not all of that model's test-set errors."
    )
    if selected_set == "Wrong for all models":
        display = pd.DataFrame(
            {
                "True sentiment": labels.map({0: "Negative", 1: "Positive"}),
                "Review words": data["words"] if "words" in data.columns else pd.NA,
            }
        )
        for name in MODEL_NAMES:
            pred_column = f"{name}_pred"
            score_column = f"{name}_prob"
            if pred_column in data.columns:
                predicted = pd.to_numeric(data[pred_column], errors="coerce")
                display[f"{name} · prediction"] = predicted.map(
                    {0: "Negative", 1: "Positive"}
                )
            if score_column in data.columns:
                display[f"{name} · P(positive)"] = pd.to_numeric(
                    data[score_column], errors="coerce"
                )
        if "length_group" in data.columns:
            display["Length group"] = data["length_group"]
        rows = display.head(100)
        st.metric("Saved records", f"{len(display):,}")
        st.dataframe(rows, hide_index=True, width="stretch", height=380)
    else:
        selected_model = st.selectbox("Inspect model outputs", MODEL_NAMES)
        pred_column = f"{selected_model}_pred"
        score_column = f"{selected_model}_prob"
        if pred_column in data.columns:
            predicted = pd.to_numeric(data[pred_column], errors="coerce")
        elif score_column in data.columns:
            scores = pd.to_numeric(data[score_column], errors="coerce")
            predicted = scores.ge(0.5).where(scores.notna()).astype("Int64")
        else:
            st.warning(f"The saved records do not contain outputs for {selected_model}.")
            return

        wanted_label, wanted_prediction = (
            (1, 0) if selected_set == "False negatives" else (0, 1)
        )
        matched = data.loc[(labels == wanted_label) & (predicted == wanted_prediction)].copy()
        display = pd.DataFrame(
            {
                "True sentiment": labels.loc[matched.index].map(
                    {0: "Negative", 1: "Positive"}
                ),
                "Model prediction": predicted.loc[matched.index].map(
                    {0: "Negative", 1: "Positive"}
                ),
            }
        )
        if score_column in matched.columns:
            display["P(positive) model score"] = pd.to_numeric(
                matched[score_column], errors="coerce"
            ).to_numpy()
        if "words" in matched.columns:
            display["Review words"] = matched["words"].to_numpy()
        if "length_group" in matched.columns:
            display["Length group"] = matched["length_group"].to_numpy()
        if "text" in matched.columns:
            display["Review text"] = matched["text"].to_numpy()

        st.metric("Matching saved records", f"{len(display):,}")
        if display.empty:
            st.info("No records in this saved subset match the selected model and error type.")
        else:
            st.dataframe(display.head(100), hide_index=True, width="stretch", height=380)
        if "text" not in matched.columns and "review" not in matched.columns:
            st.caption("Review text is not included in this deployment copy.")

    st.info(
        "Negation, sarcasm, mixed opinions, long-range context, and ambiguous language "
        "are useful hypotheses when the full review is available. The deployment copy "
        "does not include the review text or model-generated explanations."
    )


def render_dataset_explorer():
    render_page_header(
        "Dataset Explorer",
        "Explore dataset and preprocessing summaries saved by the notebook. The raw dataset is not included in this deployment copy.",
    )
    inspection = read_json(TAB / "s1_data_inspection.json")
    split = read_csv(TAB / "s6_split_summary.csv")
    coverage = read_csv(TAB / "s3_vocab_coverage.csv")
    features = read_csv(TAB / "s3_feature_means_by_class.csv")
    sequence = read_csv(TAB / "s7_sequence_summary.csv")

    if inspection:
        raw = inspection.get("rows_raw")
        final = inspection.get("final_rows")
        missing = inspection.get("missing_values", {})
        html_before = inspection.get("reviews_with_html_before")
        exact_duplicates = inspection.get("duplicate_reviews")
        cols = st.columns(4)
        cols[0].metric("Raw reviews", f"{raw:,}" if isinstance(raw, int) else "n/a")
        cols[1].metric("After cleaning", f"{final:,}" if isinstance(final, int) else "n/a")
        cols[2].metric(
            "Exact duplicates removed",
            f"{exact_duplicates:,}" if isinstance(exact_duplicates, int) else "n/a",
        )
        cols[3].metric(
            "Reviews with HTML before cleaning",
            f"{html_before:,}" if isinstance(html_before, int) else "n/a",
        )
        st.caption(f"Missing values recorded in the inspection: {missing or 'not recorded'}.")
        st.markdown("#### Class distribution")
        class_counts = inspection.get("class_counts_after_cleaning")
        if isinstance(class_counts, dict) and class_counts:
            st.bar_chart(
                pd.Series(class_counts, name="Reviews"),
                color="#2BB5B0",
                x_label="Sentiment",
                y_label="Reviews",
            )
        else:
            st.info("Class counts are not present in the saved inspection summary.")
        st.info(
            "The raw review CSV is not included in this deployment copy. This page uses "
            "the notebook's saved aggregate summaries and figures only."
        )
    else:
        st.info("The saved dataset inspection summary is missing.")

    st.markdown("#### Review lengths and word frequencies")
    left, right = st.columns(2)
    with left:
        show_image(FIG / "s3_length_analysis.png", "Notebook-generated review-length analysis")
    with right:
        show_image(FIG / "s3_word_frequency.png", "Notebook-generated word-frequency analysis")

    st.markdown("#### Vocabulary and sequence coverage")
    left, right = st.columns(2)
    with left:
        show_image(FIG / "s3_vocab_coverage.png", "Notebook-generated vocabulary coverage")
    with right:
        if coverage is not None:
            st.dataframe(coverage, hide_index=True, width="stretch")
        else:
            st.info("The vocabulary coverage table is unavailable.")
        if sequence is not None:
            st.markdown("**Encoded sequence summary**")
            st.dataframe(sequence, hide_index=True, width="stretch")

    st.markdown("#### Data split")
    if split is not None:
        st.dataframe(split, hide_index=True, width="stretch")
        if {"split", "reviews"}.issubset(split.columns):
            st.bar_chart(
                split.set_index("split")["reviews"],
                color="#7C65FF",
                x_label="Split",
                y_label="Reviews",
            )
    else:
        st.info("The saved train/validation/test split summary is unavailable.")
    if features is not None:
        with st.expander("Exploratory text features by sentiment"):
            st.dataframe(features, width="stretch")


def render_about():
    render_page_header(
        "About & Methodology",
        "A concise guide to the task, shared text pipeline, recurrent architectures, and evaluation approach.",
    )
    st.markdown(
        """
### Project goal
Compare four recurrent neural networks on binary sentiment classification of
English IMDB movie reviews: **negative** and **positive**.

### Workflow
<div class="workflow">
Data Cleaning → Preprocessing → Feature Engineering → Encoding →
Scaling Considerations → Data Splitting → Sequence Generation →
Model Training → Evaluation → Prediction
</div>
""",
        unsafe_allow_html=True,
    )

    with st.expander("1–3 · Data cleaning, preprocessing, and feature engineering", expanded=True):
        st.markdown(
            "- Cleaning removes missing/blank rows and duplicates, HTML tags, links, "
            "and control characters.\n"
            "- Preprocessing lowercases text, removes apostrophes and most punctuation, "
            "and retains `!` and `?`. Negation words are preserved by the pipeline.\n"
            "- Feature exploration describes review length, word frequencies, punctuation, "
            "negation, and vocabulary coverage. These exploratory values are not extra "
            "model inputs."
        )

    with st.expander("4–7 · Encoding, scaling, splitting, and sequences"):
        st.markdown(
            "- Labels use a fixed mapping: negative = 0 and positive = 1.\n"
            "- Tokenization splits the normalized text on whitespace. The vocabulary "
            "maps frequent training words to integer IDs; unknown words map to `<OOV>`.\n"
            "- Word IDs are category identifiers, not measurements, so scaling them "
            "would invent numerical distances. The embedding layer learns word vectors instead.\n"
            "- The vocabulary is fitted on training text only. Reviews are padded with "
            "zero or truncated at 256 words, with padding masked in the model."
        )

    st.subheader("Model architectures")
    architecture = pd.DataFrame(
        [
            ["Simple RNN", "Embedding → SimpleRNN(64) → Dropout(0.5) → sigmoid"],
            ["LSTM", "Embedding → LSTM(64) → Dropout(0.5) → sigmoid"],
            ["GRU", "Embedding → GRU(64) → Dropout(0.5) → sigmoid"],
            [
                "Bidirectional LSTM",
                "Embedding → Bidirectional(LSTM(64)) → Dropout(0.5) → sigmoid",
            ],
        ],
        columns=["Model", "Notebook architecture"],
    )
    st.dataframe(architecture, hide_index=True, width="stretch")
    st.markdown(
        "Each model receives a 256-token sequence. The embedding has 64 dimensions; "
        "the recurrent layer has 64 units. The bidirectional LSTM combines both "
        "directions, producing a 128-value representation before dropout and the "
        "one-unit sigmoid output. Training uses Adam, binary cross-entropy, batch "
        "size 128, up to 10 epochs, and validation-loss early stopping."
    )

    with st.expander("8–10 · Training, evaluation, and prediction"):
        st.markdown(
            "- Training compares the architectures under shared settings; early stopping "
            "uses validation loss.\n"
            "- Evaluation records accuracy, precision, recall, F1, confusion matrices, "
            "training curves, and selected test-set error examples when those stages run.\n"
            "- Prediction applies the same text pipeline and saved training vocabulary "
            "before the model returns a sigmoid score."
        )

    with st.expander("Metric definitions"):
        st.markdown(
            "- **Accuracy:** correct predictions divided by all predictions.\n"
            "- **Precision:** positive predictions that are truly positive.\n"
            "- **Recall:** actual positives correctly found.\n"
            "- **F1-score:** balances precision and recall.\n"
            "- **Confusion matrix:** counts correct and incorrect predictions for each class."
        )

    st.subheader("Limitations and interpretation")
    st.markdown(
        "- A sigmoid score is not calibrated confidence unless calibration has been measured.\n"
        "- The model has only positive and negative classes; it has no neutral label.\n"
        "- Long reviews are truncated, unknown words become OOV tokens, and non-English "
        "text is outside the training domain.\n"
        "- Sarcasm, mixed sentiment, and context-dependent language can be difficult. "
        "The model does not provide a human-readable rationale for its output.\n"
        "- The notebook selects a model using validation F1, then uses the held-out "
        "test set for final evaluation. Do not select based on the test scores."
    )


if "current_page" not in st.session_state:
    st.session_state["current_page"] = PAGE_NAMES[0]

page = render_sidebar()
results = comparison_results()
if page != "Review Analyzer":
    st.session_state.pop("analysis_result", None)

if page == "Overview":
    render_overview(results)
elif page == "Review Analyzer":
    render_analyzer(results)
elif page == "Model Comparison":
    render_model_comparison(results)
elif page == "Performance Dashboard":
    render_dashboard(results)
elif page == "Error Analysis":
    render_error_analysis()
elif page == "Dataset Explorer":
    render_dataset_explorer()
else:
    render_about()
