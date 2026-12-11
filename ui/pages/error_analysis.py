"""Diagnostic Error Analysis page."""

import pandas as pd
import streamlit as st

from src.inference import MODEL_NAMES
from ui.charts import accuracy_by_length_chart
from ui.components import render_kpi_grid, render_page_header
from ui.data_loader import TAB, read_csv


def render_error_analysis(show_header=True):
    """Render length-based robustness analysis and saved error-subset explorer."""
    if show_header:
        render_page_header(
            "Error Analysis",
            "Examine how accuracy degrades on long truncated reviews and inspect saved test-set misclassifications.",
            eyebrow="Failure Mode Investigation",
            badge="Deployment Metadata Copy",
        )

    length_data = read_csv(TAB / "s9_accuracy_by_length.csv", index_col=0)
    if length_data is None or length_data.empty:
        st.info("Review-length accuracy (`s9_accuracy_by_length.csv`) is not available.")
    else:
        for col in length_data.columns:
            length_data[col] = pd.to_numeric(length_data[col], errors="coerce")

        cols = list(length_data.columns)
        if len(cols) >= 2:
            short_col, long_col = cols[0], cols[-1]
            best_long = length_data[long_col].idxmax()
            drops = length_data[short_col] - length_data[long_col]
            largest_drop_model = drops.idxmax()
            cards = [
                {
                    "label": f"Best on {long_col}",
                    "value": f"{length_data.loc[best_long, long_col]:.4f}",
                    "sub": best_long,
                    "accent": True,
                    "tone": "gold",
                },
                {
                    "label": "Largest Length Drop",
                    "value": f"-{drops.loc[largest_drop_model] * 100:.2f} pts",
                    "sub": f"{largest_drop_model} ({short_col} -> {long_col})",
                    "tone": "neg",
                },
                {
                    "label": "GRU Truncation Drop",
                    "value": (
                        f"-{drops.loc['GRU'] * 100:.2f} pts"
                        if "GRU" in drops.index
                        else "n/a"
                    ),
                    "sub": "Most resilient to 256-token cutoff" if "GRU" in drops.index else "",
                    "tone": "pos",
                },
            ]
            render_kpi_grid(cards, columns=3)

        chart_col, table_col = st.columns([1.25, 1.0], gap="large")
        with chart_col:
            st.markdown("#### Grouped Accuracy by Review Length")
            st.altair_chart(accuracy_by_length_chart(length_data), width="stretch")
        with table_col:
            st.markdown("#### Length-Bucket Table")
            st.dataframe(length_data.style.format("{:.4f}"), width="stretch")
            st.caption(
                "Reviews exceeding 256 normalized tokens are truncated, removing late-review sentiment shifts."
            )

    st.divider()
    st.subheader("Saved Test-Set Error Records")
    st.info(
        "Privacy & deployment note: the saved error-analysis CSVs (`s9_false_negatives.csv`, "
        "`s9_false_positives.csv`, `s9_wrong_for_all_models.csv`) retain ground-truth labels, word counts, "
        "length groups, and model probabilities, while omitting raw review text."
    )

    error_sets = {
        "False negatives (True Positive -> Predicted Negative)": "s9_false_negatives.csv",
        "False positives (True Negative -> Predicted Positive)": "s9_false_positives.csv",
        "Wrong for all four models": "s9_wrong_for_all_models.csv",
    }
    selected_label = st.radio(
        "Error subset",
        list(error_sets),
        horizontal=True,
        key="error_subset_radio",
    )
    path = TAB / error_sets[selected_label]
    data = read_csv(path)
    if data is None:
        st.info(f"`{path.name}` is not available in this deployment copy.")
        return
    if data.empty or "label" not in data.columns:
        st.warning("Saved error records are empty or missing true sentiment labels.")
        return

    labels = pd.to_numeric(data["label"], errors="coerce")

    if selected_label.startswith("Wrong for all"):
        display = pd.DataFrame(
            {
                "True sentiment": labels.map({0: "Negative", 1: "Positive"}),
                "Review words": pd.to_numeric(data["words"], errors="coerce")
                if "words" in data.columns
                else pd.NA,
            }
        )
        prob_cols = []
        for name in MODEL_NAMES:
            pred_col = f"{name}_pred"
            prob_col = f"{name}_prob"
            if pred_col in data.columns:
                display[f"{name} pred"] = pd.to_numeric(data[pred_col], errors="coerce").map(
                    {0: "Negative", 1: "Positive"}
                )
            if prob_col in data.columns:
                col_title = f"{name} P(+)"
                display[col_title] = pd.to_numeric(data[prob_col], errors="coerce")
                prob_cols.append(col_title)
        if "avg_prob_positive" in data.columns:
            display["Mean P(+)"] = pd.to_numeric(data["avg_prob_positive"], errors="coerce")
            prob_cols.append("Mean P(+)")
        if "length_group" in data.columns:
            display["Length group"] = data["length_group"]

        render_kpi_grid(
            [
                {"label": "Shared Failure Sample", "value": f"{len(display):,}", "sub": "Top exported rows", "accent": True},
                {
                    "label": "Mean Word Count",
                    "value": f"{display['Review words'].mean():.0f}" if display["Review words"].notna().any() else "n/a",
                    "sub": "Words in shared-error sample",
                },
                {
                    "label": "Truncated (>256)",
                    "value": (
                        f"{(display['Length group'].astype(str).str.contains('Long')).sum()}"
                        if "Length group" in display.columns
                        else "n/a"
                    ),
                    "sub": "Rows exceeding MAX_LEN",
                },
            ],
            columns=3,
        )
        fmt = {col: "{:.3f}" for col in prob_cols}
        st.dataframe(display.head(100).style.format(fmt, na_rep="—"), hide_index=True, width="stretch", height=400)
    else:
        selected_model = st.selectbox(
            "Filter saved subset by model output",
            MODEL_NAMES,
            index=MODEL_NAMES.index("GRU") if "GRU" in MODEL_NAMES else 0,
            key="error_model_filter",
        )
        pred_col = f"{selected_model}_pred"
        prob_col = f"{selected_model}_prob"
        if pred_col in data.columns:
            predicted = pd.to_numeric(data[pred_col], errors="coerce")
        elif prob_col in data.columns:
            scores = pd.to_numeric(data[prob_col], errors="coerce")
            predicted = scores.ge(0.5).where(scores.notna()).astype("Int64")
        else:
            st.warning(f"No outputs found for {selected_model} in `{path.name}`.")
            return

        wanted_label, wanted_pred = (
            (1, 0) if selected_label.startswith("False negatives") else (0, 1)
        )
        matched = data.loc[(labels == wanted_label) & (predicted == wanted_pred)].copy()
        display = pd.DataFrame(
            {
                "True sentiment": labels.loc[matched.index].map({0: "Negative", 1: "Positive"}),
                "Model prediction": predicted.loc[matched.index].map({0: "Negative", 1: "Positive"}),
            }
        )
        if prob_col in matched.columns:
            display["P(positive)"] = pd.to_numeric(matched[prob_col], errors="coerce").to_numpy()
        if "words" in matched.columns:
            display["Review words"] = pd.to_numeric(matched["words"], errors="coerce").to_numpy()
        if "length_group" in matched.columns:
            display["Length group"] = matched["length_group"].to_numpy()
        if "text" in matched.columns:
            display["Review text"] = matched["text"].to_numpy()

        st.caption(
            f"Showing **{len(display):,}** matching records in `{path.name}` for **{selected_model}** "
            "(these files store the 30 highest-confidence errors selected by the notebook's best model)."
        )
        if display.empty:
            st.info("No rows in this pre-filtered subset match the selected model and error direction.")
        else:
            fmt = {"P(positive)": "{:.3f}"} if "P(positive)" in display.columns else {}
            st.dataframe(display.head(100).style.format(fmt, na_rep="—"), hide_index=True, width="stretch", height=380)
