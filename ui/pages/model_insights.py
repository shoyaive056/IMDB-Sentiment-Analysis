"""Model Insights Hub — unifies Comparison, Diagnostics, Error Analysis, and Dataset Explorer."""

import streamlit as st

from ui.components import render_page_header
from ui.pages.dashboard import render_dashboard
from ui.pages.dataset_explorer import render_dataset_explorer
from ui.pages.error_analysis import render_error_analysis
from ui.pages.model_comparison import render_model_comparison
from ui.styles import INSIGHTS_TABS


def render_model_insights(data):
    """Render the unified Model Insights analytical workspace."""
    render_page_header(
        "Model Insights & Research Analytics",
        "Inspect saved held-out test benchmarks, confusion matrices, error patterns by review length, and IMDB corpus telemetry.",
        eyebrow="Experimental Research Hub",
        badge="4 Trained Models",
    )

    if "insights_tab" not in st.session_state or st.session_state["insights_tab"] not in INSIGHTS_TABS:
        st.session_state["insights_tab"] = INSIGHTS_TABS[0]

    selected_tab = st.segmented_control(
        "Insights Section",
        INSIGHTS_TABS,
        key="insights_tab",
        label_visibility="collapsed",
    )
    if selected_tab is None:
        selected_tab = INSIGHTS_TABS[0]

    st.divider()

    if selected_tab == "Model Comparison":
        render_model_comparison(data, show_header=False)
    elif selected_tab == "Performance Dashboard":
        render_dashboard(data, show_header=False)
    elif selected_tab == "Error Analysis":
        render_error_analysis(show_header=False)
    else:
        render_dataset_explorer(show_header=False)
