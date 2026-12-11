"""Movies — Honest Discovery & Curated Review Spotlight Catalog."""

import html

import streamlit as st

from ui.components import navigate_to, render_page_header, render_spotlight_card
from ui.data_loader import TAB, read_csv
from ui.movie_catalog import DEMO_SPOTLIGHTS


def render_movies():
    """Render the transparent review discovery catalog and saved benchmark samples."""
    render_page_header(
        "Movies & Review Discovery",
        "Browse curated review spotlights and saved benchmark examples to test how recurrent models read tone, negation, and irony.",
        eyebrow="Discovery Catalog",
        badge="Demo Review Spotlights",
    )

    st.info(
        "**Data Scope Notice:** The IMDB 50K dataset used to train these models contains movie review text "
        "and binary sentiment labels only—it does not include movie titles, release years, genres, critic scores, "
        "or film posters. Rather than fabricating movie metadata, this discovery view pairs clearly labeled "
        "demonstration spotlights with the notebook's saved `s10_sample_predictions.csv` benchmark table."
    )

    f_col1, f_col2, f_col3 = st.columns([2.0, 1.1, 1.1], gap="medium")
    with f_col1:
        query = st.text_input(
            "Search review spotlights",
            placeholder="Search by keyword (e.g., acting, pacing, sarcasm, negation, cinematography)...",
            key="movies_search_query",
        ).strip().lower()
    with f_col2:
        expected_options = ["All Categories", "Positive", "Negative", "Mixed", "Negation", "Sarcasm"]
        selected_category = st.selectbox(
            "Filter by sentiment / challenge",
            expected_options,
            key="movies_category_filter",
        )
    with f_col3:
        sort_by = st.selectbox(
            "Sort spotlights",
            ["Featured Order", "Word Count (Shortest)", "Word Count (Longest)", "Category"],
            key="movies_sort_order",
        )

    filtered = []
    for item in DEMO_SPOTLIGHTS:
        searchable = " ".join(
            [item["title"], item["theme"], item["expected"], item["summary"], item["review"]]
        ).lower()
        if query and query not in searchable:
            continue
        if selected_category != "All Categories" and item["expected"] != selected_category:
            continue
        filtered.append(item)

    if sort_by == "Word Count (Shortest)":
        filtered.sort(key=lambda x: len(x["review"].split()))
    elif sort_by == "Word Count (Longest)":
        filtered.sort(key=lambda x: len(x["review"].split()), reverse=True)
    elif sort_by == "Category":
        filtered.sort(key=lambda x: x["expected"])

    st.caption(f"Showing **{len(filtered)}** of {len(DEMO_SPOTLIGHTS)} curated demonstration spotlights.")

    if not filtered:
        st.warning("No spotlights match your search or filter. Clear the search box to restore all entries.")
    else:
        for row_start in range(0, len(filtered), 3):
            row_items = filtered[row_start : row_start + 3]
            cols = st.columns(3, gap="large")
            for col, spotlight in zip(cols, row_items):
                with col:
                    render_spotlight_card(spotlight, key_prefix="movies_grid", show_full_quote=False)

    st.divider()

    # Spotlight Detail Inspector (loads full text & word count cleanly)
    st.subheader("Spotlight Detail Reader")
    titles = [item["title"] for item in DEMO_SPOTLIGHTS]
    chosen_title = st.selectbox("Inspect full review text", titles, key="movies_detail_select")
    chosen = next(item for item in DEMO_SPOTLIGHTS if item["title"] == chosen_title)
    d1, d2 = st.columns([2.4, 1.0], gap="large")
    with d1:
        st.markdown(
            f"""
<div class="editorial-header" style="margin-bottom: 0.5rem;">
  <div>
    <div class="editorial-eyebrow">{html.escape(chosen['source_label'])}</div>
    <div class="editorial-title" style="font-size: 1.2rem;">{html.escape(chosen['title'])}</div>
    <p class="editorial-desc" style="margin-top: 0.45rem;">{html.escape(chosen['review'])}</p>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with d2:
        st.metric("Whitespace Words", f"{len(chosen['review'].split()):,}")
        st.caption(f"Challenge theme: **{chosen['theme']}**")
        st.button(
            "✦ Open in AI Review Analyzer",
            type="primary",
            width="stretch",
            key="movies_detail_send",
            on_click=navigate_to,
            args=("AI Review Analyzer", None, chosen["review"]),
        )

    # Verified Saved Benchmark Samples from Notebook Stage 10
    st.subheader("Saved Stage 10 Benchmark Predictions")
    sample_df = read_csv(TAB / "s10_sample_predictions.csv")
    if sample_df is not None and not sample_df.empty:
        st.caption(
            "Authentic saved predictions from `outputs/tables/s10_sample_predictions.csv` across all four models. "
            "Review text previews in this CSV were truncated at export time by the notebook."
        )
        if query:
            mask = sample_df.apply(
                lambda row: query in " ".join(str(v).lower() for v in row.values), axis=1
            )
            shown_df = sample_df[mask]
        else:
            shown_df = sample_df
        st.dataframe(shown_df, hide_index=True, width="stretch")
    else:
        st.info("Saved sample predictions table (`s10_sample_predictions.csv`) is unavailable.")
