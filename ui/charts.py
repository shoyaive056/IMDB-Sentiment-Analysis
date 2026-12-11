"""Dark-themed Altair visualizations for CINE·SCOPE."""

import altair as alt
import pandas as pd

from ui.styles import COLORS, MODEL_COLOR_MAP


def _base_chart(chart):
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            labelColor=COLORS["text_secondary"],
            titleColor=COLORS["text_secondary"],
            gridColor="rgba(255, 255, 255, 0.06)",
            domainColor=COLORS["border"],
            tickColor=COLORS["border"],
            labelFontSize=12,
            titleFontSize=12,
            labelLimit=200,
        )
        .configure_legend(
            labelColor=COLORS["text_secondary"],
            titleColor=COLORS["text"],
            labelFontSize=12,
            titleFontSize=12,
            orient="bottom",
        )
        .configure_title(color=COLORS["text"], fontSize=14, anchor="start")
    )


def model_comparison_bar_chart(data, metric):
    """Horizontal sorted bar chart highlighting the top scorer in CINE·SCOPE gold."""
    df = data[[metric]].dropna().reset_index()
    df.columns = ["Model", "Score"]
    max_val = df["Score"].max() if not df.empty else 0
    df["IsTop"] = df["Score"] == max_val

    min_score = max(0.0, float(df["Score"].min()) - 0.08) if not df.empty else 0.0
    max_score = min(1.0, float(df["Score"].max()) + 0.03) if not df.empty else 1.0
    if max_score <= min_score:
        min_score, max_score = 0.0, 1.0

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, height=26)
        .encode(
            x=alt.X(
                "Score:Q",
                title=metric,
                scale=alt.Scale(domain=[min_score, max_score], clamp=True),
                axis=alt.Axis(format=".3f"),
            ),
            y=alt.Y("Model:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.IsTop,
                alt.value(COLORS["accent"]),
                alt.value("#475569"),
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Score:Q", title=metric, format=".4f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=12, fontWeight="bold")
        .encode(
            x="Score:Q",
            y=alt.Y("Model:N", sort="-x"),
            text=alt.Text("Score:Q", format=".4f"),
            color=alt.condition(
                alt.datum.IsTop,
                alt.value(COLORS["accent"]),
                alt.value(COLORS["text_secondary"]),
            ),
        )
    )
    return _base_chart((bars + labels).properties(height=230))


def training_time_bar_chart(data):
    """Horizontal sorted bar chart of training durations."""
    if "Training time (s)" not in data.columns:
        return None
    df = data[["Training time (s)"]].dropna().reset_index()
    df.columns = ["Model", "Seconds"]
    if df.empty:
        return None
    min_time = df["Seconds"].min()
    df["IsFastest"] = df["Seconds"] == min_time
    max_sec = float(df["Seconds"].max()) * 1.16

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, height=26)
        .encode(
            x=alt.X(
                "Seconds:Q",
                title="Training Time (seconds, lower is faster)",
                scale=alt.Scale(domain=[0, max_sec]),
            ),
            y=alt.Y("Model:N", sort="x", title=None),
            color=alt.condition(
                alt.datum.IsFastest,
                alt.value(COLORS["positive"]),
                alt.value("#475569"),
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Seconds:Q", title="Training time (s)", format=".1f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=12, fontWeight="bold")
        .encode(
            x="Seconds:Q",
            y=alt.Y("Model:N", sort="x"),
            text=alt.Text("Seconds:Q", format=".1f"),
            color=alt.condition(
                alt.datum.IsFastest,
                alt.value(COLORS["positive"]),
                alt.value(COLORS["text_secondary"]),
            ),
        )
    )
    return _base_chart((bars + labels).properties(height=230))


def efficiency_scatter_chart(data):
    """Scatter plot comparing Test F1-score vs. Training time (s)."""
    needed = {"F1-score", "Training time (s)"}
    if not needed.issubset(data.columns):
        return None
    df = data.dropna(subset=list(needed)).reset_index()
    df.rename(columns={df.columns[0]: "Model"}, inplace=True)
    has_params = "Parameters" in df.columns and df["Parameters"].notna().any()

    color_scale = alt.Scale(
        domain=list(MODEL_COLOR_MAP.keys()),
        range=list(MODEL_COLOR_MAP.values()),
    )
    y_min = max(0.75, float(df["F1-score"].min()) - 0.02)
    y_max = min(0.95, float(df["F1-score"].max()) + 0.02)
    x_min = max(0.0, float(df["Training time (s)"].min()) - 5.0)
    x_max = float(df["Training time (s)"].max()) + 6.0

    enc = {
        "x": alt.X(
            "Training time (s):Q",
            title="Training Time (seconds)",
            scale=alt.Scale(domain=[x_min, x_max]),
        ),
        "y": alt.Y(
            "F1-score:Q",
            title="Test F1-score",
            scale=alt.Scale(domain=[y_min, y_max]),
            axis=alt.Axis(format=".3f"),
        ),
        "color": alt.Color("Model:N", scale=color_scale, legend=None),
        "tooltip": [
            alt.Tooltip("Model:N"),
            alt.Tooltip("F1-score:Q", format=".4f"),
            alt.Tooltip("Training time (s):Q", format=".1f"),
        ],
    }
    if has_params:
        enc["size"] = alt.Size(
            "Parameters:Q",
            scale=alt.Scale(range=[240, 680]),
            legend=None,
        )
        enc["tooltip"].append(alt.Tooltip("Parameters:Q", format=","))
        points = alt.Chart(df).mark_circle(
            opacity=0.92, stroke=COLORS["bg"], strokeWidth=1.5
        ).encode(**enc)
    else:
        points = alt.Chart(df).mark_circle(
            size=340, opacity=0.92, stroke=COLORS["bg"], strokeWidth=1.5
        ).encode(**enc)

    labels = (
        alt.Chart(df)
        .mark_text(dy=-16, fontSize=11, fontWeight="bold", color=COLORS["text"])
        .encode(x="Training time (s):Q", y="F1-score:Q", text="Model:N")
    )
    return _base_chart((points + labels).properties(height=255))


def analyzer_probability_chart(predictions):
    """Horizontal P(positive) comparison chart with 0.50 decision threshold."""
    df = pd.DataFrame(predictions).copy()
    df["p_positive"] = df["P(positive)"].astype(float)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, height=24)
        .encode(
            x=alt.X(
                "p_positive:Q",
                title="P(positive) sigmoid score (0.50 threshold)",
                scale=alt.Scale(domain=[0.0, 1.0]),
                axis=alt.Axis(format=".2f"),
            ),
            y=alt.Y("Model:N", sort=list(df["Model"]), title=None),
            color=alt.condition(
                alt.datum.p_positive >= 0.5,
                alt.value(COLORS["positive"]),
                alt.value(COLORS["negative"]),
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Prediction:N"),
                alt.Tooltip("Model score:Q", title="Predicted-class score", format=".1%"),
                alt.Tooltip("p_positive:Q", title="P(positive)", format=".3f"),
                alt.Tooltip("P(negative):Q", format=".3f"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [0.5]}))
        .mark_rule(color=COLORS["accent"], strokeDash=[5, 4], strokeWidth=2)
        .encode(x="threshold:Q")
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=11, color=COLORS["text_secondary"])
        .encode(
            x="p_positive:Q",
            y=alt.Y("Model:N", sort=list(df["Model"])),
            text=alt.Text("p_positive:Q", format=".3f"),
        )
    )
    return _base_chart((bars + rule + text).properties(height=215))


def accuracy_by_length_chart(length_df):
    """Grouped bar chart of test accuracy across review-length buckets."""
    long_df = (
        length_df.reset_index()
        .melt(id_vars=length_df.index.name or "index", var_name="Length group", value_name="Accuracy")
    )
    long_df.rename(columns={long_df.columns[0]: "Model"}, inplace=True)
    long_df["Accuracy"] = pd.to_numeric(long_df["Accuracy"], errors="coerce")
    long_df = long_df.dropna(subset=["Accuracy"])

    group_order = list(length_df.columns)
    model_order = list(length_df.index)
    color_scale = alt.Scale(
        domain=list(MODEL_COLOR_MAP.keys()),
        range=list(MODEL_COLOR_MAP.values()),
    )
    y_min = max(0.0, float(long_df["Accuracy"].min()) - 0.06) if not long_df.empty else 0.0

    chart = (
        alt.Chart(long_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Length group:N", sort=group_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Model:N", sort=model_order),
            y=alt.Y(
                "Accuracy:Q",
                title="Test Accuracy",
                scale=alt.Scale(domain=[y_min, 0.96], clamp=True),
                axis=alt.Axis(format=".2f"),
            ),
            color=alt.Color("Model:N", sort=model_order, scale=color_scale),
            tooltip=[
                alt.Tooltip("Length group:N"),
                alt.Tooltip("Model:N"),
                alt.Tooltip("Accuracy:Q", format=".4f"),
            ],
        )
        .properties(height=290)
    )
    return _base_chart(chart)


def class_distribution_chart(class_counts):
    """Bar chart of cleaned review counts by class."""
    df = pd.DataFrame(
        [{"Sentiment": k.title(), "Reviews": int(v)} for k, v in class_counts.items()]
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, width=60)
        .encode(
            x=alt.X("Sentiment:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Reviews:Q", title="Cleaned Reviews", axis=alt.Axis(format=",")),
            color=alt.Color(
                "Sentiment:N",
                scale=alt.Scale(
                    domain=["Positive", "Negative"],
                    range=[COLORS["positive"], COLORS["negative"]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Sentiment:N"),
                alt.Tooltip("Reviews:Q", format=","),
            ],
        )
        .properties(height=240)
    )
    return _base_chart(chart)


def data_split_chart(split_df):
    """Bar chart of stratified train/validation/test split sizes."""
    df = split_df.copy()
    df["Split"] = df["split"].astype(str).str.title()
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, width=54)
        .encode(
            x=alt.X("Split:N", sort=["Train", "Validation", "Test"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("reviews:Q", title="Reviews", axis=alt.Axis(format=",")),
            color=alt.condition(
                alt.datum.Split == "Train",
                alt.value(COLORS["accent"]),
                alt.value("#60A5FA"),
            ),
            tooltip=[
                alt.Tooltip("Split:N"),
                alt.Tooltip("reviews:Q", title="Reviews", format=","),
                alt.Tooltip("share_%:Q", title="Share (%)", format=".1f"),
                alt.Tooltip("positive_share_%:Q", title="Positive (%)", format=".2f"),
            ],
        )
        .properties(height=240)
    )
    return _base_chart(chart)


def vocab_coverage_chart(coverage_df, active_vocab_size=10000):
    """Line + point chart showing cumulative token coverage vs vocabulary size."""
    df = coverage_df.copy()
    df["Vocab label"] = df["vocabulary_size"].map(lambda x: f"{int(x):,}")
    df["Selected"] = df["vocabulary_size"] == active_vocab_size

    line = (
        alt.Chart(df)
        .mark_line(color=COLORS["accent"], strokeWidth=2.5)
        .encode(
            x=alt.X("Vocab label:N", sort=list(df["Vocab label"]), title="Vocabulary Size", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "share_of_all_word_occurrences_%:Q",
                title="Token Coverage (%)",
                scale=alt.Scale(domain=[70, 100]),
            ),
        )
    )
    points = (
        alt.Chart(df)
        .mark_circle(size=120)
        .encode(
            x=alt.X("Vocab label:N", sort=list(df["Vocab label"])),
            y="share_of_all_word_occurrences_%:Q",
            color=alt.condition(
                alt.datum.Selected,
                alt.value(COLORS["positive"]),
                alt.value(COLORS["accent"]),
            ),
            tooltip=[
                alt.Tooltip("Vocab label:N", title="Vocabulary size"),
                alt.Tooltip("share_of_all_word_occurrences_%:Q", title="Coverage (%)", format=".2f"),
            ],
        )
    )
    return _base_chart((line + points).properties(height=240))


def negation_frequency_chart(negation_df):
    """Horizontal bar chart of preserved negation tokens across IMDB reviews."""
    df = negation_df.sort_values("share_of_reviews_%", ascending=False).head(12).copy()
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=COLORS["accent"])
        .encode(
            x=alt.X("share_of_reviews_%:Q", title="Share of Reviews Containing Token (%)"),
            y=alt.Y("word:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("word:N", title="Negation token"),
                alt.Tooltip("reviews_containing_word:Q", title="Reviews", format=","),
                alt.Tooltip("share_of_reviews_%:Q", title="Share (%)", format=".1f"),
            ],
        )
        .properties(height=300)
    )
    return _base_chart(bars)
