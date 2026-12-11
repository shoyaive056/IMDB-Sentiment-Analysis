"""Model Comparison view inside Model Insights."""

import pandas as pd
import streamlit as st

from src.inference import MODEL_NAMES
from ui.charts import (
    efficiency_scatter_chart,
    model_comparison_bar_chart,
    training_time_bar_chart,
)
from ui.components import render_kpi_grid, render_page_header
from ui.data_loader import (
    ART,
    METRICS,
    OPTIONAL_COMPARISON_COLUMNS,
    SELECTION_METRIC,
    best_model_for,
    read_json,
)
from ui.styles import MODEL_DESCRIPTIONS


def render_model_comparison(data, show_header=True):
    """Render the interactive model leaderboard, charts, and architecture setup."""
    if show_header:
        render_page_header(
            "Model Comparison",
            "Compare saved held-out test metrics, training efficiency, and parameter budgets across all four architectures.",
            eyebrow="Benchmark Leaderboard",
            badge="s9_model_comparison.csv",
        )

    if data is None or data.empty:
        st.info(
            "No evaluation table is available (`outputs/tables/s9_model_comparison.csv`). "
            "Run the notebook evaluation stage to generate it."
        )
        return

    available_metrics = [
        metric
        for metric in ([SELECTION_METRIC] if SELECTION_METRIC in data.columns else []) + METRICS
        if metric in data.columns
    ]
    if not available_metrics:
        st.warning("The saved comparison file is missing standard metric columns.")
        st.dataframe(data, width="stretch")
        return

    default_metric = (
        SELECTION_METRIC
        if SELECTION_METRIC in available_metrics
        else ("F1-score" if "F1-score" in available_metrics else available_metrics[0])
    )

    sel_col, note_col = st.columns([1.2, 2.0], gap="large")
    with sel_col:
        metric = st.selectbox(
            "Rank leaderboard by test metric",
            available_metrics,
            index=available_metrics.index(default_metric),
            key="comparison_metric_select",
        )
    with note_col:
        if SELECTION_METRIC in data.columns:
            st.success("Validation F1-score is present in the saved comparison file.")
        else:
            st.caption(
                "All metrics below are **recorded held-out test metrics** from `s9_model_comparison.csv` "
                "(validation F1 is not stored in this CSV). Trade-offs vary by metric—no single architecture "
                "wins every dimension unconditionally."
            )

    leader = best_model_for(data, metric)
    fastest = (
        data["Training time (s)"].dropna().idxmin()
        if "Training time (s)" in data.columns and data["Training time (s)"].notna().any()
        else None
    )
    compact = (
        data["Parameters"].dropna().idxmin()
        if "Parameters" in data.columns and data["Parameters"].notna().any()
        else None
    )
    highest_recall = best_model_for(data, "Recall")

    cards = [
        {
            "label": f"Top Test {metric}",
            "value": f"{data.loc[leader, metric]:.4f}" if leader else "n/a",
            "sub": leader or "Unavailable",
            "accent": True,
            "tone": "gold",
        },
        {
            "label": "Fastest Training",
            "value": f"{data.loc[fastest, 'Training time (s)']:.1f}s" if fastest else "n/a",
            "sub": (
                f"{fastest} ({data.loc[fastest, 'Seconds per epoch']:.1f}s/epoch)"
                if fastest and "Seconds per epoch" in data.columns and pd.notna(data.loc[fastest, "Seconds per epoch"])
                else (fastest or "Unavailable")
            ),
            "tone": "pos",
        },
        {
            "label": "Fewest Parameters",
            "value": f"{int(data.loc[compact, 'Parameters']):,}" if compact else "n/a",
            "sub": f"{compact}" if compact else "Unavailable",
        },
        {
            "label": "Highest Test Recall",
            "value": f"{data.loc[highest_recall, 'Recall']:.4f}" if highest_recall else "n/a",
            "sub": highest_recall or "Unavailable",
        },
    ]
    render_kpi_grid(cards, columns=4)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f"#### Test {metric} Leaderboard")
        st.altair_chart(model_comparison_bar_chart(data, metric), width="stretch")
    with c2:
        st.markdown("#### Training Time Comparison")
        time_chart = training_time_bar_chart(data)
        if time_chart is not None:
            st.altair_chart(time_chart, width="stretch")
        else:
            st.info("Training time data is unavailable.")

    st.markdown("#### Test F1-score vs. Training Time (Sized by Parameter Count)")
    scatter = efficiency_scatter_chart(data)
    if scatter is not None:
        st.altair_chart(scatter, width="stretch")

    st.markdown("#### Saved Test Results Table")
    ordered_cols = list(
        dict.fromkeys(
            available_metrics
            + [col for col in OPTIONAL_COMPARISON_COLUMNS if col in data.columns]
            + [col for col in data.columns if col not in available_metrics and col not in OPTIONAL_COMPARISON_COLUMNS]
        )
    )
    sorted_df = data[ordered_cols].sort_values(by=metric, ascending=False)
    format_map = {col: "{:.4f}" for col in METRICS + [SELECTION_METRIC] if col in sorted_df.columns}
    if "Training time (s)" in sorted_df.columns:
        format_map["Training time (s)"] = "{:.1f}s"
    if "Seconds per epoch" in sorted_df.columns:
        format_map["Seconds per epoch"] = "{:.1f}s"
    if "Parameters" in sorted_df.columns:
        format_map["Parameters"] = "{:,.0f}"
    if "Epochs run" in sorted_df.columns:
        format_map["Epochs run"] = "{:.0f}"
    if "Best epoch" in sorted_df.columns:
        format_map["Best epoch"] = "{:.0f}"

    st.dataframe(sorted_df.style.format(format_map, na_rep="—"), width="stretch")

    arch_col, cfg_col = st.columns([1.4, 1.0], gap="large")
    with arch_col:
        st.markdown("#### Architecture Explanations")
        arch_rows = [
            {
                "Model": name,
                "Role": MODEL_DESCRIPTIONS[name]["tag"],
                "Layer Stack": MODEL_DESCRIPTIONS[name]["layer_spec"],
            }
            for name in MODEL_NAMES
        ]
        st.dataframe(pd.DataFrame(arch_rows), hide_index=True, width="stretch")
    with cfg_col:
        st.markdown("#### Experimental Configuration")
        cfg = read_json(ART / "config.json") or {}
        st.markdown(
            f"- **Vocabulary size:** `{cfg.get('VOCAB_SIZE', 'n/a')}`\n"
            f"- **Sequence length:** `{cfg.get('MAX_LEN', 'n/a')}` tokens\n"
            f"- **Random seed:** `{cfg.get('SEED', 'n/a')}`\n"
            "- **Shared settings:** `Embedding(64, mask_zero=True)`, `64` recurrent units, "
            "`Dropout(0.5)`, `Adam(lr=1e-3)`, `batch_size=128`, `EarlyStopping(patience=2)`."
        )
