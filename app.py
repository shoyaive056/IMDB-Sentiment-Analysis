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
.block-container {max-width: 1320px; padding-top: 1.8rem; padding-bottom: 3rem;}
.hero {
    padding: clamp(1.5rem, 4vw, 3rem);
    border: 1px solid rgba(128, 128, 128, .22);
    border-radius: 22px;
    background: linear-gradient(125deg, rgba(89, 72, 196, .22), rgba(31, 145, 155, .12));
    margin-bottom: 1.4rem;
}
.hero h1 {font-size: clamp(2rem, 4vw, 3.2rem); margin: .2rem 0 .7rem 0;}
.hero p {font-size: 1.06rem; max-width: 850px; opacity: .9; margin-bottom: .2rem;}
.eyebrow {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; opacity: .75;}
.feature-card {
    border: 1px solid rgba(128, 128, 128, .25);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    height: 100%;
    background: rgba(128, 128, 128, .06);
}
.feature-card h3 {font-size: 1.05rem; margin: .1rem 0 .55rem 0;}
.feature-card p {margin: 0; opacity: .82;}
.status-pill {
    display: inline-block; border-radius: 999px; padding: .3rem .7rem;
    border: 1px solid rgba(128, 128, 128, .3); font-size: .84rem;
}
.result-card {
    border: 1px solid rgba(128, 128, 128, .28);
    border-radius: 16px; padding: 1.2rem 1.35rem;
    background: rgba(128, 128, 128, .06); margin: .4rem 0;
}
.result-label {font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; opacity: .75;}
.result-value {font-size: 1.7rem; font-weight: 700; margin: .2rem 0;}
.workflow {font-weight: 650; line-height: 2.2;}
div[data-testid="stMetric"] {
    border: 1px solid rgba(128, 128, 128, .22); border-radius: 14px;
    padding: .85rem 1rem; background: rgba(128, 128, 128, .05);
}
@media (max-width: 700px) {
    .block-container {padding-left: 1rem; padding-right: 1rem;}
    .hero {border-radius: 16px;}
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
        st.image(str(path), caption=caption, use_container_width=True)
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


def render_sidebar():
    st.sidebar.markdown("## 🎬 IMDB Sentiment Lab")
    st.sidebar.caption("Four recurrent networks · binary review classification")
    st.sidebar.radio("Project sections", PAGE_NAMES, key="current_page")
    st.sidebar.divider()
    st.sidebar.markdown("**Trained model files**")
    status = model_file_status()
    for name in MODEL_NAMES:
        st.sidebar.write(("✅ " if status[name] else "○ ") + name)
    st.sidebar.caption(model_status_text(available_models()))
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
            "Open Review Analyzer",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Review Analyzer",),
        )

    st.subheader("Project at a glance")
    inspection = read_json(TAB / "s1_data_inspection.json")
    split = read_csv(TAB / "s6_split_summary.csv")
    config = read_json(ART / "config.json")
    counts = model_file_status()
    metrics = st.columns(4)
    metrics[0].metric(
        "Reviews after cleaning",
        f"{inspection['final_rows']:,}"
        if inspection and isinstance(inspection.get("final_rows"), int)
        else "Unavailable",
    )
    if split is not None and {"split", "reviews"}.issubset(split.columns):
        sizes = dict(zip(split["split"], split["reviews"]))
        split_value = " / ".join(
            f"{int(sizes[name]):,}" if name in sizes and pd.notna(sizes[name]) else "n/a"
            for name in ("train", "validation", "test")
        )
    else:
        split_value = "Unavailable"
    metrics[1].metric("Train / validation / test", split_value)
    metrics[2].metric(
        "Vocabulary / max length",
        f"{config['VOCAB_SIZE']:,} / {config['MAX_LEN']}"
        if config and "VOCAB_SIZE" in config and "MAX_LEN" in config
        else "Unavailable",
    )
    metrics[3].metric("Models available", f"{sum(counts.values())} / {len(MODEL_NAMES)}")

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
    st.title("Review Analyzer")
    st.write(
        "Enter an English movie review to run it through the same cleaning, "
        "vocabulary, and padding pipeline used during training."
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
        st.markdown("#### Choose how to analyze")
        selected_model = best_model_for(data, SELECTION_METRIC)
        default_index = found.index(selected_model) if selected_model in found else 0
        selected = st.selectbox("Model", found, index=default_index)
        compare_all = st.checkbox(
            f"Compare all available models ({len(found)} of {len(MODEL_NAMES)})",
            value=False,
            disabled=len(found) < 2,
        )
        st.caption(
            "The sigmoid output is a model score, not a calibrated measure of "
            "the true probability that a review is positive."
        )
        st.markdown("#### Try an example")
        for label, example in EXAMPLES.items():
            st.button(
                f"Use {label.lower()} example",
                key=f"example_{label}",
                use_container_width=True,
                on_click=set_review_example,
                args=(example,),
            )

    with input_area:
        review = st.text_area(
            "Movie review",
            key="review_text",
            height=235,
            placeholder="Paste or type a movie review here...",
            help=f"Reviews longer than {MAX_REVIEW_CHARS:,} characters are rejected.",
        )
        st.caption(f"{len(review):,} / {MAX_REVIEW_CHARS:,} characters")
        analyze = st.button("Analyze review", type="primary", use_container_width=True)

    if not analyze:
        return
    valid, message = validate_review(review)
    if not valid:
        st.error(message)
        return

    try:
        model_input, info = encode_review(review, word2idx, max_len)
    except (KeyError, TypeError, ValueError) as exc:
        st.error(f"Could not encode this review with the saved vocabulary: {exc}")
        return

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

    selected_models = found if compare_all else [selected]
    predictions = []
    try:
        with st.spinner("Running the trained model..."):
            for name in selected_models:
                path = model_file(name, MODELS)
                model = get_model(name, path.stat().st_mtime_ns)
                probability = predict_probability(model, model_input)
                if not 0.0 <= probability <= 1.0:
                    raise ValueError(f"{name} returned a score outside the [0, 1] range.")
                label, score = describe_prediction(probability)
                predictions.append(
                    {
                        "Model": name,
                        "Prediction": label,
                        "Model score": score,
                        "P(positive)": probability,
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
        st.error(f"Could not run a trained model: {exc}")
        st.caption(
            "Confirm that the .keras model was saved successfully and that the "
            "installed TensorFlow/Keras version can load it."
        )
        return
    st.markdown("### Prediction")
    first = predictions[0]
    st.markdown(
        f'<div class="result-card"><div class="result-label">{first["Model"]}</div>'
        f'<div class="result-value">{first["Prediction"]}</div>'
        f'<div>Predicted-class model score: <b>{first["Model score"]:.1%}</b></div></div>',
        unsafe_allow_html=True,
    )
    st.progress(float(first["Model score"]))
    st.caption(
        f"P(positive) = {first['P(positive)']:.3f} · "
        f"P(negative) = {1 - first['P(positive)']:.3f}. "
        "These sigmoid scores are not calibrated confidence estimates."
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
                {"Model score": "{:.1%}", "P(positive)": "{:.3f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.bar_chart(result_table.set_index("Model")["P(positive)"])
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
    st.title("Model Comparison")
    st.write(
        "Compare the recorded held-out test metrics and training information. "
        "This page reads the notebook's saved results; it never creates placeholder scores."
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
        st.dataframe(data, use_container_width=True)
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
        "Validation F1 selects the model. The final-test metric selector is for "
        "comparison only; it does not change model selection. Accuracy, precision, "
        "recall, model size, and runtime describe different trade-offs."
    )

    left, right = st.columns([1, 1.2])
    with left:
        st.markdown(f"#### {metric} by model")
        st.bar_chart(data[metric].dropna().sort_values(ascending=False))
    with right:
        st.markdown("#### Recorded results")
        columns = list(dict.fromkeys(
            available_metrics
            + [column for column in OPTIONAL_COMPARISON_COLUMNS if column in data.columns]
        ))
        st.dataframe(data[columns].style.format(precision=4), use_container_width=True)

    with st.expander("What the metrics mean"):
        st.markdown(
            "- **Accuracy:** fraction of all test reviews classified correctly.\n"
            "- **Precision:** among reviews predicted positive, fraction that are positive.\n"
            "- **Recall:** among positive reviews, fraction the model identifies.\n"
            "- **F1-score:** harmonic mean of precision and recall.\n"
            "- **Training time:** measured wall-clock time for the notebook's model fit; hardware and runtime affect it.\n"
            "- **Epochs / parameters:** training duration and model size, when present in the saved table."
        )
    st.caption(
        "Model selection is based on validation F1. The notebook evaluates the "
        "four models on the held-out test set after selection for final comparison."
    )


def render_dashboard(data):
    st.title("Performance Dashboard")
    st.write("Inspect the saved model metrics, confusion matrices, and training curves.")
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
                            f"Top {metric}",
                            name or "Unavailable",
                            f"{value:.4f}" if pd.notna(value) else None,
                        )
                st.markdown("#### Test metrics and training information")
                columns = available_metrics + [
                    column for column in OPTIONAL_COMPARISON_COLUMNS if column in data.columns
                ]
                st.dataframe(data[columns].style.format(precision=4), use_container_width=True)
                st.bar_chart(data[available_metrics])
                if "Training time (s)" in data.columns:
                    st.markdown("#### Training time")
                    st.bar_chart(data["Training time (s)"].dropna())
                selected_model = best_model_for(data, SELECTION_METRIC)
                if selected_model is not None:
                    st.success(
                        f"Model selected by validation F1: **{selected_model}** "
                        f"({data.loc[selected_model, SELECTION_METRIC]:.4f})."
                    )
            st.caption(
                "Each metric is read from the notebook's saved comparison table. "
                "A top value for one metric does not make a model best in every respect."
            )
        show_image(FIG / "s9_metric_comparison.png", "Notebook-generated model comparison figure")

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
                    st.dataframe(report, use_container_width=True)


def error_table(path, title, explanation):
    data = read_csv(path)
    with st.expander(title, expanded=True):
        if data is None:
            st.info(f"{path.name} is not available. {explanation}")
            return
        if data.empty:
            st.info("This saved analysis contains no rows.")
            return
        if "label" in data.columns:
            labels = pd.to_numeric(data["label"], errors="coerce")
            data["True sentiment"] = labels.map({0: "Negative", 1: "Positive"})
        display_columns = [
            column
            for column in data.columns
            if column in ("text", "True sentiment", "words")
            or column.endswith("_prob")
        ]
        if not display_columns:
            st.warning("The saved error-analysis file has no recognized display columns.")
            st.dataframe(data.head(20), use_container_width=True)
            return
        st.dataframe(data[display_columns].head(20), hide_index=True, use_container_width=True)


def render_error_analysis():
    st.title("Error Analysis")
    st.write(
        "Review actual saved mistakes from the notebook's held-out test set. "
        "The app does not infer a cause automatically; explanations require careful "
        "human interpretation of each example."
    )

    length_data = read_csv(TAB / "s9_accuracy_by_length.csv", index_col=0)
    if length_data is None:
        st.info(
            "Review-length accuracy is not available yet. Run the notebook's "
            "evaluation and error-analysis stages."
        )
    else:
        st.subheader("Accuracy by review length")
        st.dataframe(length_data, use_container_width=True)
        st.bar_chart(length_data.T)

    st.subheader("Saved test-set examples")
    error_table(
        TAB / "s9_false_negatives.csv",
        "False negatives — positive reviews predicted negative",
        "The notebook saves examples for its best-F1 model.",
    )
    error_table(
        TAB / "s9_false_positives.csv",
        "False positives — negative reviews predicted positive",
        "The notebook saves examples for its best-F1 model.",
    )
    error_table(
        TAB / "s9_wrong_for_all_models.csv",
        "Reviews misclassified by all four models",
        "This file is written only if the notebook finds reviews all four models misclassify.",
    )
    st.info(
        "When discussing an error, consider whether the review contains negation, "
        "sarcasm, mixed opinions, long-range context, or ambiguous language. These "
        "are possibilities to assess from the displayed text, not explanations "
        "produced by the models."
    )


def render_dataset_explorer():
    st.title("Dataset Explorer")
    st.write(
        "This page displays the preprocessing and exploratory artifacts already saved "
        "by the notebook. It does not recompute dataset statistics from evaluation data."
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
        st.write(inspection.get("class_counts_after_cleaning", "Class counts unavailable."))
        show_image(FIG / "s1_class_distribution.png", "Class distribution after the notebook's cleaning stage")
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
            st.dataframe(coverage, hide_index=True, use_container_width=True)
        else:
            st.info("The vocabulary coverage table is unavailable.")
        if sequence is not None:
            st.markdown("**Encoded sequence summary**")
            st.dataframe(sequence, hide_index=True, use_container_width=True)

    st.markdown("#### Data split")
    if split is not None:
        st.dataframe(split, hide_index=True, use_container_width=True)
        if {"split", "reviews"}.issubset(split.columns):
            st.bar_chart(split.set_index("split")["reviews"])
    else:
        st.info("The saved train/validation/test split summary is unavailable.")
    if features is not None:
        with st.expander("Exploratory text features by sentiment"):
            st.dataframe(features, use_container_width=True)


def render_about():
    st.title("About & Methodology")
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
    st.dataframe(architecture, hide_index=True, use_container_width=True)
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
