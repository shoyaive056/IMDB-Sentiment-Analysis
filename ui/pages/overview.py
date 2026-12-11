"""CINE·SCOPE Home — Editorial movie review discovery & sentiment platform."""

import html

import pandas as pd
import streamlit as st

from src.inference import MODEL_NAMES
from ui.components import (
    navigate_to,
    render_kpi_grid,
    render_spotlight_card,
)
from ui.movie_catalog import DEMO_SPOTLIGHTS, make_poster_data_uri
from ui.styles import MODEL_DESCRIPTIONS


def render_overview(data):
    """Render the Metacritic-inspired CINE·SCOPE editorial homepage."""
    featured = DEMO_SPOTLIGHTS[0]
    featured_poster = make_poster_data_uri(
        featured["title"],
        featured["eyebrow"],
        featured["poster_code"],
        featured["poster_accent"],
    )

    hero_left, hero_right = st.columns([1.85, 1.0], gap="large")
    with hero_left:
        st.markdown(
            """
<div class="hero-editorial">
  <span class="hero-kicker">CINE·SCOPE · AI Movie Review Intelligence</span>
  <h1>Discover the Stories Behind Every Review.</h1>
  <p>
    Explore movies and uncover audience sentiment through intelligent deep learning analysis.
    Read curated review spotlights, inspect how four recurrent architectures interpret nuance,
    and test any review live in our AI chat studio.
  </p>
</div>
""",
            unsafe_allow_html=True,
        )
        cta1, cta2, _ = st.columns([1.2, 1.2, 1.0], gap="small")
        with cta1:
            st.button(
                "✦ Analyze a Review",
                type="primary",
                width="stretch",
                key="home_cta_analyze",
                on_click=navigate_to,
                args=("AI Review Analyzer",),
            )
        with cta2:
            st.button(
                "▤ Explore Movies",
                width="stretch",
                key="home_cta_movies",
                on_click=navigate_to,
                args=("Movies",),
            )

    with hero_right:
        st.markdown(
            f"""
<div class="poster-card">
  <div class="poster-img-wrap" style="max-height: 250px;">
    <img src="{featured_poster}" alt="{html.escape(featured['title'])}"/>
  </div>
  <div class="poster-body">
    <div class="poster-tag-row">
      <span class="sentiment-pill pos">Featured Sample</span>
      <span class="kpi-sub">{html.escape(featured["source_label"])}</span>
    </div>
    <div class="poster-title">{html.escape(featured["title"])}</div>
    <div class="poster-quote">"{html.escape(featured["review"])}"</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.button(
            "Test Featured Review in AI Chat",
            key="home_featured_test",
            width="stretch",
            on_click=navigate_to,
            args=("AI Review Analyzer", None, featured["review"]),
        )

    # Editorial Movie Review Spotlights
    st.subheader("Featured Review Spotlights")
    st.caption(
        "Clearly labeled demonstration review spotlights grounded in the project's benchmark samples "
        "(the deployed dataset contains review text and sentiment labels, not external movie catalog metadata)."
    )
    spot_cols = st.columns(4, gap="medium")
    for col, spotlight in zip(spot_cols, DEMO_SPOTLIGHTS[:4]):
        with col:
            render_spotlight_card(spotlight, key_prefix="home_spot")

    st.divider()

    # Signature AI Analyzer Feature Banner
    ai_left, ai_right = st.columns([2.1, 1.0], gap="large")
    with ai_left:
        st.markdown(
            """
<div class="editorial-header" style="margin-bottom: 0.75rem;">
  <div class="editorial-header-left">
    <div class="editorial-icon" aria-hidden="true">✦</div>
    <div>
      <div class="editorial-eyebrow">Signature Experience</div>
      <h2 class="editorial-title">Every Review Has a Story. Let AI Understand It.</h2>
      <p class="editorial-desc">
        Submit any English movie review in our conversational AI studio to compare live sigmoid scores,
        model consensus, negation handling, and token diagnostics across all four trained networks:
        <strong>Simple RNN</strong>, <strong>LSTM</strong>, <strong>GRU</strong>, and <strong>Bidirectional LSTM</strong>.
      </p>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with ai_right:
        st.markdown("#### Four Live Models")
        st.markdown(
            "- **Simple RNN** — Baseline sequential pass\n"
            "- **LSTM** — Long-term memory gating\n"
            "- **GRU** — Fastest & top test F1\n"
            "- **Bidirectional LSTM** — Forward & reverse context"
        )
        st.button(
            "✦ Open AI Review Analyzer",
            type="primary",
            width="stretch",
            key="home_open_analyzer",
            on_click=navigate_to,
            args=("AI Review Analyzer",),
        )

    st.divider()

    # Verified Test Performance Highlights (never presented as movie/critic ratings)
    st.subheader("Model Test Performance Highlights")
    st.caption(
        "Recorded held-out test metrics from `outputs/tables/s9_model_comparison.csv` "
        "(experimental benchmark figures, not movie critic ratings)."
    )
    if data is not None and not data.empty:
        cards = []
        best_f1 = data["F1-score"].dropna().idxmax() if "F1-score" in data.columns else None
        for name in MODEL_NAMES:
            if name in data.index:
                f1_val = data.loc[name, "F1-score"] if "F1-score" in data.columns else float("nan")
                acc_val = data.loc[name, "Accuracy"] if "Accuracy" in data.columns else float("nan")
                cards.append(
                    {
                        "label": f"{name} · Test F1",
                        "value": f"{f1_val:.4f}" if pd.notna(f1_val) else "n/a",
                        "sub": f"Test Accuracy: {acc_val:.4f}" if pd.notna(acc_val) else "",
                        "accent": name == best_f1,
                        "tone": "gold" if name == best_f1 else "",
                    }
                )
        render_kpi_grid(cards, columns=4)
    else:
        st.info("Saved evaluation metrics (`s9_model_comparison.csv`) are unavailable.")

    # Editorial & Educational Section
    st.subheader("How Editorial Reviews Meet Deep Learning")
    edu_cards = []
    for name in MODEL_NAMES:
        meta = MODEL_DESCRIPTIONS[name]
        edu_cards.append(
            f'<div class="arch-card">'
            f'<span class="arch-tag">{html.escape(meta["tag"])}</span>'
            f'<div class="arch-name">{html.escape(name)}</div>'
            f'<div class="arch-desc">{html.escape(meta["summary"])}</div>'
            f'<div class="arch-meta"><span>Shared Vocab: 10K</span><span>Cap: 256 tokens</span></div>'
            f"</div>"
        )
    st.markdown(f'<div class="arch-grid">{"".join(edu_cards)}</div>', unsafe_allow_html=True)

    link_c1, link_c2, _ = st.columns([1.2, 1.2, 1.5])
    with link_c1:
        st.button(
            "▥ View Model Insights",
            width="stretch",
            key="home_goto_insights",
            on_click=navigate_to,
            args=("Model Insights", "Model Comparison"),
        )
    with link_c2:
        st.button(
            "ⓘ Read Methodology",
            width="stretch",
            key="home_goto_about",
            on_click=navigate_to,
            args=("About",),
        )
