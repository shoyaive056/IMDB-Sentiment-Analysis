"""Dedicated Model Diagnostics & Performance Dashboard page."""

import streamlit as st

from src.inference import MODEL_NAMES
from ui.charts import accuracy_by_length_chart, efficiency_scatter_chart
from ui.components import render_page_header, render_styled_figure
from ui.data_loader import FIG, TAB, read_csv


def render_dashboard(data, show_header=True):
    """Render training diagnostics, confusion matrices, and available reports."""
    if show_header:
        render_page_header(
            "Performance Dashboard",
            "Inspect saved confusion matrices, epoch-level learning curves, and training stability diagnostics.",
            eyebrow="Training & Evaluation Diagnostics",
            badge="Saved Notebook Plots",
        )

    history_df = read_csv(TAB / "s8_training_history.csv")
    report_files = {
        name: TAB / f"s9_classification_report_{name.replace(' ', '_')}.csv"
        for name in MODEL_NAMES
    }
    available_reports = {name: path for name, path in report_files.items() if path.is_file()}

    if history_df is None:
        st.info(
            "Per-epoch CSV history (`s8_training_history.csv`) is not included in this deployment copy, "
            "so the saved high-resolution notebook training curves and confusion matrix plots are shown below."
        )

    tab_names = ["Confusion Matrices", "Training & Loss Curves", "Trade-Off & Length Diagnostics"]
    if available_reports:
        tab_names.append("Classification Reports")

    tabs = st.tabs(tab_names)

    with tabs[0]:
        st.markdown(
            "Rows show **true sentiment** and columns show **predicted sentiment** across the 4,958-review held-out test split."
        )
        render_styled_figure(
            FIG / "s9_confusion_matrices.png",
            "Held-Out Test Confusion Matrices (All 4 Models)",
            subtitle="GRU achieves the lowest combined error count (277 FP + 265 FN = 542 errors); Bidirectional LSTM achieves the lowest false negatives (204).",
        )

    with tabs[1]:
        st.markdown(
            "Solid blue curves track training performance; orange curves track validation performance used for `EarlyStopping(monitor='val_loss', patience=2)`."
        )
        col_acc, col_loss = st.columns(2, gap="large")
        with col_acc:
            render_styled_figure(
                FIG / "s9_accuracy_curves.png",
                "Training vs. Validation Accuracy",
                subtitle="Simple RNN degrades sharply after epoch 3; GRU and BiLSTM generalize smoothly.",
            )
        with col_loss:
            render_styled_figure(
                FIG / "s9_loss_curves.png",
                "Training vs. Validation Loss",
                subtitle="Early stopping restores the weights from each model's lowest validation-loss epoch.",
            )

    with tabs[2]:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Test F1 vs. Training Duration")
            if data is not None:
                scatter = efficiency_scatter_chart(data)
                if scatter is not None:
                    st.altair_chart(scatter, width="stretch")
                else:
                    render_styled_figure(
                        FIG / "s9_metric_comparison.png",
                        "Saved Metric & Runtime Plot",
                    )
            else:
                render_styled_figure(
                    FIG / "s9_metric_comparison.png",
                    "Saved Metric & Runtime Plot",
                )
        with right:
            st.markdown("#### Accuracy Across Review Lengths")
            length_data = read_csv(TAB / "s9_accuracy_by_length.csv", index_col=0)
            if length_data is not None and not length_data.empty:
                st.altair_chart(accuracy_by_length_chart(length_data), width="stretch")
            else:
                st.info("Length-bucket accuracy data (`s9_accuracy_by_length.csv`) is unavailable.")

        render_styled_figure(
            FIG / "s9_metric_comparison.png",
            "Notebook Summary: Metric & Training-Time Comparison",
            subtitle="Static notebook chart retained for cross-reference.",
        )

    if available_reports:
        with tabs[3]:
            st.markdown("Per-class precision, recall, and F1-score from held-out test evaluation.")
            for name, path in available_reports.items():
                report = read_csv(path, index_col=0)
                if report is not None:
                    with st.expander(name, expanded=False):
                        st.dataframe(report, width="stretch")
    else:
        st.caption(
            "Per-model classification report CSVs (`s9_classification_report_*.csv`) are not present in this repository."
        )
