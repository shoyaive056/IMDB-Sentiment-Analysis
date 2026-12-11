"""Corpus Telemetry & Dataset Explorer page."""

import pandas as pd
import streamlit as st

from ui.charts import (
    class_distribution_chart,
    data_split_chart,
    negation_frequency_chart,
    vocab_coverage_chart,
)
from ui.components import render_kpi_grid, render_page_header, render_styled_figure
from ui.data_loader import ART, FIG, TAB, read_csv, read_json


def render_dataset_explorer(show_header=True):
    """Render saved corpus inspection metrics, interactive charts, and figures."""
    if show_header:
        render_page_header(
            "Dataset Explorer",
            "Explore verified cleaning statistics, stratified splits, vocabulary coverage, and preserved negation patterns from the IMDB 50K corpus.",
            eyebrow="Corpus Telemetry",
            badge="Aggregate Artifacts Only",
        )

    st.info(
        "The raw 50,000-review CSV (`IMDB Dataset.csv`) is intentionally excluded from this deployment repository. "
        "All charts and tables below come directly from saved notebook summaries."
    )

    inspection = read_json(TAB / "s1_data_inspection.json")
    split = read_csv(TAB / "s6_split_summary.csv")
    coverage = read_csv(TAB / "s3_vocab_coverage.csv")
    features = read_csv(TAB / "s3_feature_means_by_class.csv")
    sequence = read_csv(TAB / "s7_sequence_summary.csv")
    negation = read_csv(TAB / "s2_negation_check.csv")
    config = read_json(ART / "config.json")
    active_vocab = int(config["VOCAB_SIZE"]) if config and "VOCAB_SIZE" in config else 10000

    if inspection:
        raw = inspection.get("rows_raw")
        final = inspection.get("final_rows")
        dups = inspection.get("duplicate_reviews")
        html_before = inspection.get("reviews_with_html_before")
        render_kpi_grid(
            [
                {
                    "label": "Raw Corpus",
                    "value": f"{raw:,}" if isinstance(raw, int) else "n/a",
                    "sub": "Original Kaggle IMDB rows",
                    "accent": True,
                },
                {
                    "label": "Clean Final Corpus",
                    "value": f"{final:,}" if isinstance(final, int) else "n/a",
                    "sub": "After deduplication & normalization",
                    "tone": "pos",
                },
                {
                    "label": "Duplicates Removed",
                    "value": (
                        f"{dups + inspection.get('duplicates_after_preprocessing', 0):,}"
                        if isinstance(dups, int)
                        else "n/a"
                    ),
                    "sub": f"{dups:,} exact + {inspection.get('duplicates_after_preprocessing', 0)} post-clean",
                },
                {
                    "label": "HTML Markup Stripped",
                    "value": f"{html_before:,}" if isinstance(html_before, int) else "n/a",
                    "sub": f"Remaining HTML reviews: {inspection.get('reviews_with_html_after', 0)}",
                },
            ],
            columns=4,
        )

    col_cls, col_split = st.columns(2, gap="large")
    with col_cls:
        st.markdown("#### Sentiment Class Balance")
        class_counts = inspection.get("class_counts_after_cleaning") if inspection else None
        if isinstance(class_counts, dict) and class_counts:
            st.altair_chart(class_distribution_chart(class_counts), width="stretch")
        else:
            st.info("Class distribution counts are unavailable.")
    with col_split:
        st.markdown("#### Stratified 80 / 10 / 10 Split")
        if split is not None and {"split", "reviews"}.issubset(split.columns):
            st.altair_chart(data_split_chart(split), width="stretch")
        else:
            st.info("Split summary data is unavailable.")

    col_cov, col_neg = st.columns(2, gap="large")
    with col_cov:
        st.markdown("#### Vocabulary Token Coverage")
        if coverage is not None and not coverage.empty:
            st.altair_chart(
                vocab_coverage_chart(coverage, active_vocab_size=active_vocab),
                width="stretch",
            )
            st.caption(
                f"Configured `VOCAB_SIZE = {active_vocab:,}` captures "
                "94.38% of all word occurrences while keeping the embedding matrix compact."
            )
        else:
            st.info("Vocabulary coverage table (`s3_vocab_coverage.csv`) is unavailable.")
    with col_neg:
        st.markdown("#### Preserved Negation Cues (`s2_negation_check.csv`)")
        if negation is not None and not negation.empty:
            st.altair_chart(negation_frequency_chart(negation), width="stretch")
            st.caption(
                "Removing apostrophes (`don't -> dont`) retains negation cues (`not` in 59.6%, `dont` in 25.3% of reviews)."
            )
        else:
            st.info("Negation check table (`s2_negation_check.csv`) is unavailable.")

    st.markdown("#### Review Lengths & Word Frequencies (Notebook Figures)")
    fig_left, fig_right = st.columns(2, gap="large")
    with fig_left:
        render_styled_figure(
            FIG / "s3_length_analysis.png",
            "Review Length Distribution & Cumulative Coverage",
            subtitle="~71% of reviews fit inside MAX_LEN = 256 tokens; longer reviews are truncated.",
        )
    with fig_right:
        render_styled_figure(
            FIG / "s3_word_frequency.png",
            "Top 15 Tokens by Sentiment Class",
            subtitle="Saved word-frequency comparison across negative and positive reviews.",
        )

    tab_seq, tab_split, tab_feat, tab_cov = st.tabs(
        ["Encoded Sequences", "Split Summary", "Feature Means", "Coverage Table"]
    )
    with tab_seq:
        if sequence is not None:
            st.dataframe(sequence, hide_index=True, width="stretch")
            st.caption("OOV rate stays ~5.6–5.8% across train, validation, and test splits; ~28.5–29.2% of reviews exceed 256 tokens.")
        else:
            st.info("Sequence summary unavailable.")
    with tab_split:
        if split is not None:
            st.dataframe(split, hide_index=True, width="stretch")
        else:
            st.info("Split summary unavailable.")
    with tab_feat:
        if features is not None:
            st.dataframe(features, hide_index=True, width="stretch")
            st.caption("Descriptive exploratory averages only; models receive token ID sequences exclusively.")
        else:
            st.info("Feature means unavailable.")
    with tab_cov:
        if coverage is not None:
            st.dataframe(coverage, hide_index=True, width="stretch")
        else:
            st.info("Coverage table unavailable.")
