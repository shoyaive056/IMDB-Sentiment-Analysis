"""Reusable global navigation, spotlight cards, headers, KPIs, and footer."""

import html
from pathlib import Path

import streamlit as st

from ui.data_loader import model_file_status
from ui.movie_catalog import make_poster_data_uri
from ui.styles import INSIGHTS_TABS, PAGE_ICONS, PAGE_NAMES


def navigate_to(page_name, insights_tab=None, prefill_review=None):
    """Navigate cleanly between pages and optional sub-views."""
    if page_name in PAGE_NAMES:
        st.session_state["current_page"] = page_name
    if insights_tab and insights_tab in INSIGHTS_TABS:
        st.session_state["insights_tab"] = insights_tab
    if prefill_review is not None:
        st.session_state["composer_text"] = prefill_review


def render_global_nav():
    """Render both the responsive top navigation bar and synchronized sidebar."""
    current = st.session_state.get("current_page", PAGE_NAMES[0])

    # Sidebar (especially useful for mobile drawer & live model status)
    st.sidebar.markdown(
        """
<div class="brand-lockup" style="padding: 0.2rem 0 0.85rem;">
  <div class="brand-mark" aria-hidden="true">CS</div>
  <div>
    <div class="brand-name">CINE·SCOPE</div>
    <div class="brand-tagline">Explore Movies · Discover Sentiment</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="sidebar-section">Navigation</div>', unsafe_allow_html=True)
    st.sidebar.radio(
        "Site navigation",
        PAGE_NAMES,
        key="current_page",
        format_func=lambda name: f"{PAGE_ICONS[name]}  {name}",
        label_visibility="collapsed",
    )
    st.sidebar.divider()

    status = model_file_status()
    rows = "".join(
        (
            '<div class="model-status-row">'
            f'<span class="status-dot{" ready" if ready else ""}"></span>'
            f"<span>{html.escape(name)}</span>"
            f'<span class="status-label{" ready" if ready else ""}">'
            f'{"READY" if ready else "MISSING"}</span>'
            "</div>"
        )
        for name, ready in status.items()
    )
    st.sidebar.markdown(
        f'<div class="sidebar-section">Inference Engines · {sum(status.values())}/{len(status)}</div>'
        f'<div class="model-status-list">{rows}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Uses saved Keras weights and training vocabulary.")

    # Top horizontal global bar
    with st.container():
        brand_col, *nav_cols = st.columns([2.2, 1.0, 1.0, 1.55, 1.3, 1.0], gap="small")
        with brand_col:
            st.markdown(
                """
<div class="brand-lockup" style="padding-top: 0.2rem;">
  <div class="brand-mark" aria-hidden="true">CS</div>
  <div>
    <div class="brand-name">CINE·SCOPE</div>
    <div class="brand-tagline">Explore Movies. Understand Reviews.</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
        for col, name in zip(nav_cols, PAGE_NAMES):
            with col:
                is_active = current == name
                st.button(
                    name,
                    key=f"top_nav_{name}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=navigate_to,
                    args=(name,),
                )
        st.divider()

    return st.session_state["current_page"]


def render_page_header(title, description, eyebrow="CINE·SCOPE", badge=None):
    """Render an editorial section header."""
    icon = PAGE_ICONS.get(title, "◈")
    badge_html = f'<div class="editorial-badge">{html.escape(badge)}</div>' if badge else ""
    st.markdown(
        f"""
<div class="editorial-header">
  <div class="editorial-header-left">
    <div class="editorial-icon" aria-hidden="true">{html.escape(icon)}</div>
    <div>
      <div class="editorial-eyebrow">{html.escape(eyebrow)}</div>
      <h1 class="editorial-title">{html.escape(title)}</h1>
      <p class="editorial-desc">{html.escape(description)}</p>
    </div>
  </div>
  {badge_html}
</div>
""",
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards, columns=4):
    """Render a responsive CSS-grid row of KPI cards."""
    grid_class = "kpi-grid-3" if columns == 3 else "kpi-grid"
    items_html = []
    for card in cards:
        accent_cls = " accent" if card.get("accent") else ""
        tone_cls = f" {card['tone']}" if card.get("tone") else ""
        sub_html = (
            f'<div class="kpi-sub">{html.escape(str(card["sub"]))}</div>'
            if card.get("sub")
            else ""
        )
        items_html.append(
            f'<div class="kpi-card{accent_cls}">'
            f'<div class="kpi-label">{html.escape(str(card["label"]))}</div>'
            f'<div class="kpi-value{tone_cls}">{html.escape(str(card["value"]))}</div>'
            f"{sub_html}</div>"
        )
    st.markdown(f'<div class="{grid_class}">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_workflow_stepper(steps):
    """Render a 5-step responsive workflow strip."""
    cards_html = [
        (
            '<div class="step-card">'
            f'<div class="step-num">{idx:02d}</div>'
            f'<div class="step-title">{html.escape(step["title"])}</div>'
            f'<div class="step-desc">{html.escape(step["desc"])}</div>'
            "</div>"
        )
        for idx, step in enumerate(steps, start=1)
    ]
    st.markdown(f'<div class="stepper-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_spotlight_card(spotlight, key_prefix="spot", show_full_quote=False):
    """Render an editorial 2:3 SVG poster spotlight card with an Analyze CTA."""
    poster_uri = make_poster_data_uri(
        spotlight["title"],
        spotlight["eyebrow"],
        spotlight["poster_code"],
        spotlight["poster_accent"],
    )
    expected = spotlight["expected"]
    if expected == "Positive":
        pill_cls = "pos"
    elif expected in ("Negative", "Negation"):
        pill_cls = "neg"
    elif expected == "Mixed":
        pill_cls = "neu"
    else:
        pill_cls = "gold"

    quote_text = (
        spotlight["review"]
        if show_full_quote or len(spotlight["review"]) <= 135
        else spotlight["review"][:132].rstrip() + "..."
    )

    st.markdown(
        f"""
<div class="poster-card">
  <div class="poster-img-wrap">
    <img src="{poster_uri}" alt="{html.escape(spotlight['title'])} editorial card"/>
  </div>
  <div class="poster-body">
    <div class="poster-tag-row">
      <span class="sentiment-pill {pill_cls}">{html.escape(expected)}</span>
      <span class="kpi-sub">{html.escape(spotlight["theme"])}</span>
    </div>
    <div class="poster-title">{html.escape(spotlight["title"])}</div>
    <div class="poster-summary">{html.escape(spotlight["summary"])}</div>
    <div class="poster-quote">"{html.escape(quote_text)}"</div>
    <div class="kpi-sub">{html.escape(spotlight["source_label"])}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.button(
        "✦ Analyze in AI Chat",
        key=f"{key_prefix}_{spotlight['id']}",
        width="stretch",
        on_click=navigate_to,
        args=("AI Review Analyzer", None, spotlight["review"]),
    )


def render_styled_figure(path, title, subtitle=None, caption=None):
    """Display a saved notebook PNG inside a dark elevated figure card."""
    path = Path(path)
    if not path.is_file():
        st.info(f"`{path.name}` is not available in this deployment copy.")
        return
    sub_html = f'<div class="figure-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="figure-card"><div class="figure-title">{html.escape(title)}</div>{sub_html}',
        unsafe_allow_html=True,
    )
    st.image(str(path), caption=caption, width="stretch", alt=title)
    st.markdown("</div>", unsafe_allow_html=True)


def render_footer():
    """Render the consistent CINE·SCOPE footer across every page."""
    st.markdown(
        """
<div class="site-footer">
  <div>
    <strong>CINE·SCOPE</strong> · Explore Movies. Understand Reviews. Discover Sentiment.
  </div>
  <div>
    Powered by Simple RNN, LSTM, GRU &amp; Bidirectional LSTM · Independent research platform (not affiliated with IMDb or Metacritic).
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
