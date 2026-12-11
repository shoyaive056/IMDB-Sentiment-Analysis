"""Design tokens, typography, and responsive CSS for CINE·SCOPE."""

import streamlit as st

COLORS = {
    "bg": "#101318",
    "surface": "#171C24",
    "card": "#1E2530",
    "input": "#0B0D12",
    "text": "#F5F6F8",
    "text_secondary": "#A7AFBC",
    "accent": "#E8B84A",
    "positive": "#35A66F",
    "negative": "#D95757",
    "neutral": "#D5A542",
    "border": "#303947",
}

MODEL_COLOR_MAP = {
    "Simple RNN": "#A7AFBC",
    "LSTM": "#60A5FA",
    "GRU": "#E8B84A",
    "Bidirectional LSTM": "#35A66F",
}

MODEL_DESCRIPTIONS = {
    "Simple RNN": {
        "tag": "Baseline Recurrent",
        "summary": "Processes tokens sequentially without gating; fast baseline with sharper degradation on long sequences.",
        "layer_spec": "Embedding(64) -> SimpleRNN(64) -> Dropout(0.5) -> Dense(1, sigmoid)",
    },
    "LSTM": {
        "tag": "Gated Memory",
        "summary": "Uses input, forget, and output gates to retain sentiment cues across longer reviews.",
        "layer_spec": "Embedding(64) -> LSTM(64) -> Dropout(0.5) -> Dense(1, sigmoid)",
    },
    "GRU": {
        "tag": "Streamlined Gates",
        "summary": "Compact update/reset gating achieving the strongest recorded test accuracy and fastest training.",
        "layer_spec": "Embedding(64) -> GRU(64) -> Dropout(0.5) -> Dense(1, sigmoid)",
    },
    "Bidirectional LSTM": {
        "tag": "Dual-Context",
        "summary": "Reads sequences forward and backward to capture context on both sides of sentiment shifts.",
        "layer_spec": "Embedding(64) -> Bi-LSTM(64x2) -> Dropout(0.5) -> Dense(1, sigmoid)",
    },
}

PAGE_NAMES = [
    "Home",
    "Movies",
    "AI Review Analyzer",
    "Model Insights",
    "About",
]

PAGE_ICONS = {
    "Home": "◈",
    "Movies": "▤",
    "AI Review Analyzer": "✦",
    "Model Insights": "▥",
    "About": "ⓘ",
}

INSIGHTS_TABS = [
    "Model Comparison",
    "Performance Dashboard",
    "Error Analysis",
    "Dataset Explorer",
]


GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --bg-main: #101318;
    --bg-secondary: #171C24;
    --bg-card: #1E2530;
    --bg-input: #0B0D12;
    --text-primary: #F5F6F8;
    --text-secondary: #A7AFBC;
    --accent: #E8B84A;
    --accent-soft: rgba(232, 184, 74, 0.14);
    --pos: #35A66F;
    --pos-soft: rgba(53, 166, 111, 0.14);
    --neg: #D95757;
    --neg-soft: rgba(217, 87, 87, 0.14);
    --neu: #D5A542;
    --neu-soft: rgba(213, 165, 66, 0.14);
    --border: #303947;
    --font-display: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, sans-serif;
    --font-sans: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, [class*="css"] {
    font-family: var(--font-sans);
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-main);
    color: var(--text-primary);
    overflow-x: hidden;
}

.block-container {
    max-width: 1360px;
    padding: 1rem clamp(1rem, 2.8vw, 2.5rem) 3rem;
}

.block-container h1,
.block-container h2,
.block-container h3,
.block-container h4 {
    font-family: var(--font-display);
    color: var(--text-primary);
    letter-spacing: -0.02em;
}

[data-testid="stHeader"] {
    background: rgba(16, 19, 24, 0.88);
    border-bottom: 1px solid var(--border);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--bg-secondary);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    background: transparent;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--text-secondary);
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 0.25rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 8px;
    padding: 0.45rem 0.65rem;
    border: 1px solid transparent;
    width: 100%;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background-color: var(--bg-card);
    border-color: var(--border);
}

[data-testid="stSidebar"] [role="radio"][aria-checked="true"],
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background-color: var(--accent-soft);
    border-color: var(--accent);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: var(--text-primary);
    font-weight: 600;
    font-size: 0.9rem;
}

/* Brand & Top Bar */
.brand-lockup {
    display: flex;
    align-items: center;
    gap: 0.72rem;
}

.brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0.38rem 0.62rem;
    border-radius: 6px;
    background: var(--accent);
    color: #101318;
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 0.88rem;
    letter-spacing: 0.05em;
    flex-shrink: 0;
}

.brand-name {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 1.05rem;
    letter-spacing: 0.04em;
    color: var(--text-primary);
    line-height: 1.1;
}

.brand-tagline {
    font-size: 0.74rem;
    color: var(--text-secondary);
    margin-top: 0.14rem;
}

.global-nav-shell {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 1.35rem;
}

.sidebar-section {
    color: var(--text-secondary);
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 0.55rem 0 0.45rem;
}

.model-status-list {
    display: grid;
    gap: 0.4rem;
}

.model-status-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.38rem 0.55rem;
    border-radius: 6px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.status-dot {
    width: 0.45rem;
    height: 0.45rem;
    border-radius: 50%;
    background: #64748B;
    flex-shrink: 0;
}

.status-dot.ready {
    background: var(--pos);
}

.status-label {
    margin-left: auto;
    font-family: var(--font-mono);
    font-size: 0.65rem;
    font-weight: 600;
    color: var(--text-secondary);
}

.status-label.ready {
    color: var(--pos);
}

/* Editorial Section Headers */
.editorial-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1.35rem;
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 12px;
}

.editorial-header-left {
    display: flex;
    align-items: center;
    gap: 0.95rem;
    min-width: 0;
}

.editorial-icon {
    width: 2.75rem;
    height: 2.75rem;
    border-radius: 10px;
    display: grid;
    place-items: center;
    background: var(--accent-soft);
    border: 1px solid var(--accent);
    color: var(--accent);
    font-size: 1.15rem;
    flex-shrink: 0;
}

.editorial-eyebrow {
    color: var(--accent);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}

.editorial-title {
    font-family: var(--font-display);
    font-size: clamp(1.35rem, 2.2vw, 1.9rem);
    font-weight: 800;
    color: var(--text-primary);
    margin: 0.16rem 0 0.22rem;
    line-height: 1.18;
}

.editorial-desc {
    color: var(--text-secondary);
    font-size: 0.92rem;
    line-height: 1.5;
    margin: 0;
}

.editorial-badge {
    padding: 0.34rem 0.72rem;
    border-radius: 999px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    color: var(--text-secondary);
    font-family: var(--font-mono);
    font-size: 0.74rem;
    white-space: nowrap;
    flex-shrink: 0;
}

/* Editorial Hero (Home) */
.hero-editorial {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent);
    border-radius: 14px;
    padding: clamp(1.35rem, 3vw, 2.2rem);
    margin-bottom: 1.1rem;
}

.hero-kicker {
    display: inline-block;
    padding: 0.24rem 0.65rem;
    border-radius: 6px;
    background: var(--accent-soft);
    border: 1px solid var(--accent);
    color: var(--accent);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.hero-editorial h1 {
    font-family: var(--font-display);
    font-size: clamp(1.7rem, 3.2vw, 2.55rem);
    font-weight: 800;
    line-height: 1.12;
    margin: 0.75rem 0 0.6rem;
}

.hero-editorial p {
    color: var(--text-secondary);
    font-size: 1rem;
    line-height: 1.58;
    max-width: 680px;
    margin: 0;
}

/* Spotlight & Movie Cards */
.poster-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    height: 100%;
    transition: border-color 0.16s ease, transform 0.16s ease;
}

.poster-card:hover {
    border-color: var(--accent);
    transform: translateY(-2px);
}

.poster-img-wrap {
    width: 100%;
    aspect-ratio: 2 / 3;
    overflow: hidden;
    background: var(--bg-input);
    border-bottom: 1px solid var(--border);
}

.poster-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}

.poster-body {
    padding: 0.85rem 0.95rem 0.95rem;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
}

.poster-tag-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    flex-wrap: wrap;
}

.sentiment-pill {
    display: inline-block;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 600;
}

.sentiment-pill.pos { background: var(--pos-soft); color: var(--pos); border: 1px solid var(--pos); }
.sentiment-pill.neg { background: var(--neg-soft); color: var(--neg); border: 1px solid var(--neg); }
.sentiment-pill.neu { background: var(--neu-soft); color: var(--neu); border: 1px solid var(--neu); }
.sentiment-pill.gold { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent); }

.poster-title {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 0.98rem;
    color: var(--text-primary);
    line-height: 1.25;
}

.poster-summary {
    color: var(--text-secondary);
    font-size: 0.82rem;
    line-height: 1.45;
}

.poster-quote {
    color: var(--text-secondary);
    font-size: 0.8rem;
    font-style: italic;
    line-height: 1.45;
    padding-top: 0.35rem;
    border-top: 1px solid var(--border);
}

/* KPI & Architecture Grids */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.5rem 0 1.25rem;
}

.kpi-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.5rem 0 1.25rem;
}

.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
}

.kpi-card.accent {
    border-top: 3px solid var(--accent);
}

.kpi-label {
    color: var(--text-secondary);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.kpi-value {
    font-family: var(--font-display);
    font-size: clamp(1.3rem, 1.9vw, 1.65rem);
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
    margin: 0.28rem 0 0.18rem;
}

.kpi-value.gold { color: var(--accent); }
.kpi-value.pos { color: var(--pos); }
.kpi-value.neg { color: var(--neg); }

.kpi-sub {
    color: var(--text-secondary);
    font-size: 0.79rem;
    line-height: 1.38;
}

.arch-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.5rem 0 1.3rem;
}

.arch-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}

.arch-card.top-model {
    border-color: var(--accent);
}

.arch-tag {
    display: inline-block;
    width: fit-content;
    padding: 0.16rem 0.52rem;
    border-radius: 6px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    background: var(--bg-secondary);
    color: var(--text-secondary);
    border: 1px solid var(--border);
}

.arch-card.top-model .arch-tag {
    background: var(--accent-soft);
    color: var(--accent);
    border-color: var(--accent);
}

.arch-name {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 1.02rem;
    color: var(--text-primary);
}

.arch-desc {
    color: var(--text-secondary);
    font-size: 0.84rem;
    line-height: 1.48;
    flex-grow: 1;
}

.arch-meta {
    display: flex;
    justify-content: space-between;
    padding-top: 0.5rem;
    border-top: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--text-secondary);
}

.arch-meta strong {
    color: var(--accent);
}

.stepper-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0 1.25rem;
}

.step-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 0.9rem;
}

.step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.55rem;
    height: 1.55rem;
    border-radius: 6px;
    background: var(--accent-soft);
    border: 1px solid var(--accent);
    color: var(--accent);
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    margin-bottom: 0.45rem;
}

.step-title {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 0.9rem;
    color: var(--text-primary);
    margin-bottom: 0.2rem;
}

.step-desc {
    font-size: 0.79rem;
    color: var(--text-secondary);
    line-height: 1.42;
}

/* SIGNATURE AI CHAT WORKSPACE */
.chat-shell-header {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1rem;
}

.chat-assistant-id {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    min-width: 0;
}

.chat-avatar {
    width: 2.8rem;
    height: 2.8rem;
    border-radius: 10px;
    background: var(--accent);
    color: #101318;
    display: grid;
    place-items: center;
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 1.15rem;
    flex-shrink: 0;
}

.chat-title {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 1.18rem;
    color: var(--text-primary);
    line-height: 1.15;
}

.chat-subtitle {
    color: var(--text-secondary);
    font-size: 0.84rem;
    margin-top: 0.16rem;
}

.chat-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.32rem 0.7rem;
    border-radius: 999px;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text-secondary);
    white-space: nowrap;
}

.chat-status-pill.ready {
    border-color: var(--pos);
    background: var(--pos-soft);
    color: var(--pos);
}

.chat-welcome-box {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 2.1rem 1.5rem;
    text-align: center;
    margin-bottom: 1rem;
}

.chat-welcome-motif {
    width: 3.1rem;
    height: 3.1rem;
    margin: 0 auto 0.9rem;
    border-radius: 12px;
    border: 1px solid var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
    display: grid;
    place-items: center;
    font-size: 1.35rem;
}

.chat-welcome-box h2 {
    font-family: var(--font-display);
    font-size: clamp(1.35rem, 2.3vw, 1.85rem);
    font-weight: 800;
    margin: 0 0 0.45rem;
}

.chat-welcome-box p {
    color: var(--text-secondary);
    font-size: 0.96rem;
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.55;
}

.chat-msg-user {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-right: 3px solid var(--accent);
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin: 0.75rem 0 0.45rem auto;
    max-width: 88%;
}

.chat-msg-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-secondary);
    margin-bottom: 0.4rem;
}

.chat-msg-body {
    color: var(--text-primary);
    font-size: 0.94rem;
    line-height: 1.58;
    overflow-wrap: anywhere;
    word-break: break-word;
}

.chat-msg-assistant {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    margin: 0.35rem 0 0.9rem;
}

.verdict-banner {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    margin: 0.45rem 0 0.85rem;
}

.verdict-banner.positive { border-left: 4px solid var(--pos); }
.verdict-banner.negative { border-left: 4px solid var(--neg); }
.verdict-banner.split { border-left: 4px solid var(--neutral); }

.verdict-headline {
    font-family: var(--font-display);
    font-size: clamp(1.25rem, 2vw, 1.65rem);
    font-weight: 800;
    margin: 0.25rem 0;
}

.verdict-headline.pos { color: var(--pos); }
.verdict-headline.neg { color: var(--neg); }
.verdict-headline.neu { color: var(--neutral); }

.pole-meter {
    display: flex;
    height: 10px;
    width: 100%;
    border-radius: 999px;
    overflow: hidden;
    background: var(--bg-input);
    border: 1px solid var(--border);
    margin: 0.75rem 0 0.4rem;
}

.pole-neg { background: var(--neg); height: 100%; }
.pole-pos { background: var(--pos); height: 100%; }

.pole-labels {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--text-secondary);
    gap: 0.4rem;
    flex-wrap: wrap;
}

.compare-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.6rem 0 0.85rem;
}

.model-pred-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 0.9rem;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
}

.model-pred-card.positive { border-top: 3px solid var(--pos); }
.model-pred-card.negative { border-top: 3px solid var(--neg); }

.model-pred-name {
    font-family: var(--font-display);
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-primary);
}

.model-pred-score {
    font-family: var(--font-mono);
    font-size: 1.22rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}

.model-pred-score.positive { color: var(--pos); }
.model-pred-score.negative { color: var(--neg); }

.mini-bar-track {
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background: var(--bg-input);
    overflow: hidden;
}

.mini-bar-fill.positive { background: var(--pos); height: 100%; }
.mini-bar-fill.negative { background: var(--neg); height: 100%; }

.composer-shell {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.15rem 1.05rem;
    margin-top: 0.75rem;
}

.composer-label-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
    flex-wrap: wrap;
}

.composer-title {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 0.92rem;
    color: var(--text-primary);
}

.composer-hint {
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.token-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
    margin-top: 0.45rem;
}

.token-chip {
    display: inline-block;
    padding: 0.18rem 0.5rem;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    background: var(--neg-soft);
    border: 1px solid var(--neg);
    color: #FCA5A5;
}

/* Dark Figure Container */
.figure-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.85rem 0.95rem 0.4rem;
    margin-bottom: 0.85rem;
}

.figure-title {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 0.95rem;
    color: var(--text-primary);
    margin-bottom: 0.18rem;
}

.figure-sub {
    color: var(--text-secondary);
    font-size: 0.8rem;
    margin-bottom: 0.55rem;
}

/* Footer */
.site-footer {
    margin-top: 2.5rem;
    padding: 1.25rem 0 0.5rem;
    border-top: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
    color: var(--text-secondary);
    font-size: 0.8rem;
}

/* Native Streamlit widget overrides */
div[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 1rem;
}

div[data-testid="stMetricLabel"] p {
    color: var(--text-secondary);
    font-size: 0.78rem;
}

div[data-testid="stMetricValue"] p {
    color: var(--text-primary);
    font-family: var(--font-display);
    font-variant-numeric: tabular-nums;
    font-size: clamp(1.18rem, 1.8vw, 1.5rem) !important;
}

.stButton > button {
    min-height: 2.55rem;
    border-radius: 8px;
    border: 1px solid var(--border);
    background-color: var(--bg-card);
    color: var(--text-primary);
    font-weight: 600;
    font-size: 0.87rem;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}

.stButton > button:hover {
    border-color: var(--accent);
    background-color: #252E3C;
    color: var(--accent);
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background-color: var(--accent);
    color: #101318;
    border: 1px solid var(--accent);
    font-weight: 700;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background-color: #F2C963;
    border-color: #F2C963;
    color: #101318;
}

[data-testid="stTextArea"] textarea {
    background-color: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 0.85rem 1rem !important;
    font-size: 0.96rem !important;
    line-height: 1.6 !important;
}

[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}

[data-testid="stTextInput"] input {
    background-color: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--accent) !important;
}

[data-testid="stSelectbox"] > div > div {
    background-color: var(--bg-input);
    border-color: var(--border);
    border-radius: 8px;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    background-color: var(--bg-secondary);
}

[data-testid="stTabs"] [role="tablist"] {
    flex-wrap: wrap;
    gap: 0.25rem;
}

[data-testid="stTabs"] button[role="tab"] {
    font-family: var(--font-display);
    font-weight: 600;
    color: var(--text-secondary);
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--accent);
}

[data-testid="stRadio"] > div {
    flex-wrap: wrap;
    gap: 0.45rem;
}

[data-testid="stCode"] pre,
[data-testid="stCode"] code {
    white-space: pre-wrap !important;
    word-break: break-word !important;
}

hr {
    border-color: var(--border);
}

/* Tablet breakpoint: <= 1120px (1024px & 768px) */
@media (max-width: 1120px) {
    .kpi-grid,
    .arch-grid,
    .compare-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .stepper-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
}

/* Tablet / Mobile column stack: <= 820px */
@media (max-width: 820px) {
    .block-container {
        padding: 0.9rem 0.9rem 2.25rem;
    }
    .editorial-header,
    .chat-shell-header {
        flex-direction: column;
        align-items: flex-start;
        padding: 1rem;
    }
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
        gap: 0.65rem;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"],
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100% !important;
        min-width: 0 !important;
        width: 100% !important;
    }
    .chat-msg-user {
        max-width: 100%;
    }
    .stepper-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

/* Narrow mobile: <= 520px (390px & 360px) */
@media (max-width: 520px) {
    .kpi-grid,
    .kpi-grid-3,
    .arch-grid,
    .compare-grid,
    .stepper-grid {
        grid-template-columns: 1fr;
    }
    .hero-editorial,
    .chat-welcome-box,
    .composer-shell {
        padding: 1rem;
    }
    .stButton > button {
        min-height: 2.75rem;
        font-size: 0.85rem;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        scroll-behavior: auto !important;
        transition-duration: 0.01ms !important;
    }
}
</style>
"""


def inject_global_styles():
    """Inject the CINE·SCOPE design system CSS."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
