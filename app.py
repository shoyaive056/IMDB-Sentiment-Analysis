"""Streamlit entry point for CINE·SCOPE — Movie Discovery & AI Sentiment Platform."""

import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from ui.components import render_footer, render_global_nav  # noqa: E402
from ui.data_loader import comparison_results  # noqa: E402
from ui.pages.about import render_about  # noqa: E402
from ui.pages.analyzer import render_analyzer  # noqa: E402
from ui.pages.model_insights import render_model_insights  # noqa: E402
from ui.pages.movies import render_movies  # noqa: E402
from ui.pages.overview import render_overview  # noqa: E402
from ui.styles import PAGE_NAMES, inject_global_styles  # noqa: E402

st.set_page_config(
    page_title="CINE·SCOPE — AI Movie Review Sentiment Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_global_styles()

if "current_page" not in st.session_state or st.session_state["current_page"] not in PAGE_NAMES:
    st.session_state["current_page"] = PAGE_NAMES[0]

page = render_global_nav()

if page == "Home":
    render_overview(comparison_results())
elif page == "Movies":
    render_movies()
elif page == "AI Review Analyzer":
    render_analyzer(comparison_results())
elif page == "Model Insights":
    render_model_insights(comparison_results())
else:
    render_about(comparison_results())

render_footer()
