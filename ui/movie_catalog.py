"""Curated demonstration review spotlights and editorial SVG poster cards.

Note: The deployed IMDB 50K dataset provides review text and binary sentiment
labels only—it does not include movie titles, release years, genres, critic
scores, or external poster URLs. All cards here are clearly labeled as curated
demonstration spotlights grounded in the project's saved benchmark samples and
error-analysis themes without fabricating movie catalog metadata.
"""

import base64
import html

DEMO_SPOTLIGHTS = [
    {
        "id": "spot-01",
        "eyebrow": "SAMPLE SPOTLIGHT 01",
        "title": "Unanimous Praise · Acting & Pacing",
        "theme": "Acting & Story",
        "expected": "Positive",
        "source_label": "Demo Sample · s10 Benchmark #1",
        "poster_accent": "#35A66F",
        "poster_code": "POS · 01",
        "summary": "A clear-cut positive critique highlighting strong lead performances and narrative momentum.",
        "review": (
            "An absolutely wonderful film. The acting was superb and the story kept me "
            "hooked until the very end."
        ),
    },
    {
        "id": "spot-02",
        "eyebrow": "SAMPLE SPOTLIGHT 02",
        "title": "Harsh Critique · Plot & Execution",
        "theme": "Screenplay",
        "expected": "Negative",
        "source_label": "Demo Sample · s10 Benchmark #5",
        "poster_accent": "#D95757",
        "poster_code": "NEG · 02",
        "summary": "Direct negative evaluation focusing on narrative incoherence and flat performances.",
        "review": (
            "This was a complete waste of time. The plot made no sense and the acting "
            "was terrible."
        ),
    },
    {
        "id": "spot-03",
        "eyebrow": "SAMPLE SPOTLIGHT 03",
        "title": "Mixed Reception · Craft vs. Ending",
        "theme": "Mixed Opinion",
        "expected": "Mixed",
        "source_label": "Demo Sample · Binary Edge Case",
        "poster_accent": "#D5A542",
        "poster_code": "MIX · 03",
        "summary": "Praises acting and score while criticizing slow pacing and a weak finale—ideal for testing model disagreement.",
        "review": (
            "The performances were excellent and the music was beautiful, but the story "
            "felt slow and the ending was disappointing."
        ),
    },
    {
        "id": "spot-04",
        "eyebrow": "SAMPLE SPOTLIGHT 04",
        "title": "Negation Shift · Preserved Cues",
        "theme": "Negation Handling",
        "expected": "Negation",
        "source_label": "Demo Sample · Negation Stress Test",
        "poster_accent": "#D95757",
        "poster_code": "NEG · 04",
        "summary": "Pairs positive words ('good', 'enjoyable') with explicit negation ('not') to test sequence gating.",
        "review": (
            "I expected this movie to be good, but it was not enjoyable and I would not "
            "recommend it."
        ),
    },
    {
        "id": "spot-05",
        "eyebrow": "SAMPLE SPOTLIGHT 05",
        "title": "Sarcasm Trap · Surface Positivity",
        "theme": "Sarcasm & Irony",
        "expected": "Sarcasm",
        "source_label": "Demo Sample · s10 Benchmark #10",
        "poster_accent": "#E8B84A",
        "poster_code": "HARD · 05",
        "summary": "Taken directly from s10_sample_predictions.csv—all four models historically misread the ironic 'Great'.",
        "review": "Great, another two hours of my life I will never get back.",
    },
    {
        "id": "spot-06",
        "eyebrow": "SAMPLE SPOTLIGHT 06",
        "title": "Long-Form Review · Truncation Test",
        "theme": "Long-Form (>256)",
        "expected": "Mixed",
        "source_label": "Demo Sample · MAX_LEN Stress Test",
        "poster_accent": "#E8B84A",
        "poster_code": "256+ · 06",
        "summary": "Exceeds the 256-token cutoff to demonstrate how late-review sentiment turns are truncated by fixed-length models.",
        "review": (
            "From the very first frame, the cinematography establishes an atmospheric mood that "
            "promises an unforgettable theater experience. The production design feels tactile, the "
            "lighting captures every subtle expression, and the supporting cast brings genuine warmth "
            "to the opening act. Even the musical score elevates quiet dialogue scenes into memorable "
            "moments of tension and reflection. For the first hour, the film balances mystery, character "
            "motivation, and sharp editing with remarkable confidence, making every subplot feel purposeful "
            "and earned. Unfortunately, once the central secret is revealed halfway through, the screenplay "
            "collapses under the weight of contrived coincidences and repetitive exposition. Characters "
            "suddenly abandon every lesson they learned earlier, action sequences drag without stakes, "
            "and the dialogue turns stiff and melodramatic. By the final act, the pacing stalls completely, "
            "relying on cheap visual noise instead of emotional payoff. What began as a thoughtful, gripping "
            "drama ultimately unravels into a tedious and deeply frustrating mess that leaves almost none "
            "of its early promise intact. Wait until the final scenes and you realize the whole third act "
            "wastes all the goodwill built in the beginning, turning a promising setup into a hollow, "
            "forgettable disappointment that I simply cannot recommend to anyone looking for a satisfying ending."
        ),
    },
]


def make_poster_data_uri(title, eyebrow, code_label, accent="#E8B84A"):
    """Generate a clean 2:3 SVG editorial poster card data URI (no external assets)."""
    safe_title = html.escape(title[:42])
    safe_eyebrow = html.escape(eyebrow[:28])
    safe_code = html.escape(code_label[:14])
    safe_accent = html.escape(accent)

    words = safe_title.split()
    line1 = " ".join(words[:3])
    line2 = " ".join(words[3:6])
    line3 = " ".join(words[6:9])

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 480" width="320" height="480">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#1E2530"/>
      <stop offset="100%" stop-color="#101318"/>
    </linearGradient>
  </defs>
  <rect width="320" height="480" rx="14" fill="url(#bg)"/>
  <rect x="14" y="14" width="292" height="452" rx="10" fill="none" stroke="#303947" stroke-width="1.5"/>
  <rect x="28" y="34" width="108" height="26" rx="13" fill="{safe_accent}" fill-opacity="0.18" stroke="{safe_accent}" stroke-width="1"/>
  <text x="82" y="51" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="11" font-weight="700" fill="{safe_accent}" letter-spacing="1.2">{safe_code}</text>
  <circle cx="160" cy="176" r="56" fill="#171C24" stroke="#303947" stroke-width="2"/>
  <circle cx="160" cy="176" r="34" fill="none" stroke="{safe_accent}" stroke-width="2" stroke-dasharray="6 5"/>
  <polygon points="151,161 177,176 151,191" fill="{safe_accent}"/>
  <text x="28" y="294" font-family="Inter, Arial, sans-serif" font-size="11" font-weight="700" fill="#A7AFBC" letter-spacing="1.6">{safe_eyebrow}</text>
  <text x="28" y="330" font-family="Plus Jakarta Sans, Inter, Arial, sans-serif" font-size="22" font-weight="800" fill="#F5F6F8">{line1}</text>
  <text x="28" y="360" font-family="Plus Jakarta Sans, Inter, Arial, sans-serif" font-size="22" font-weight="800" fill="#F5F6F8">{line2}</text>
  <text x="28" y="390" font-family="Plus Jakarta Sans, Inter, Arial, sans-serif" font-size="22" font-weight="800" fill="#F5F6F8">{line3}</text>
  <line x1="28" y1="422" x2="292" y2="422" stroke="#303947" stroke-width="1"/>
  <text x="28" y="444" font-family="JetBrains Mono, monospace" font-size="11" fill="#A7AFBC">CINE·SCOPE · DEMO CASE STUDY</text>
</svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"
