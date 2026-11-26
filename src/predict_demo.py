"""Optional Gradio demo using the same inference helpers as the Streamlit app.

Run from the project root after training:
    python -m src.predict_demo
"""

from functools import lru_cache
from pathlib import Path

import gradio as gr

from src.inference import (
    MODEL_NAMES,
    describe_prediction,
    encode_review,
    load_config_and_vocab,
    load_model,
    model_file,
    predict_probability,
    validate_review,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "outputs" / "artifacts"
MODELS_DIR = ROOT / "outputs" / "models"


@lru_cache(maxsize=len(MODEL_NAMES))
def cached_model(name, modified_at):
    del modified_at
    return load_model(model_file(name, MODELS_DIR))


def main():
    missing = [
        name for name in MODEL_NAMES
        if not model_file(name, MODELS_DIR).is_file()
    ]
    if missing:
        raise SystemExit(
            "Missing trained model file(s): "
            + ", ".join(missing)
            + ". Run the notebook's training stage first."
        )
    if not (ARTIFACTS / "config.json").is_file() or not (ARTIFACTS / "vocab.json").is_file():
        raise SystemExit(
            "Saved config.json and vocab.json are required. Run the notebook's "
            "sequence-generation stage first."
        )

    config, word2idx = load_config_and_vocab(ARTIFACTS)
    max_len = int(config["MAX_LEN"])

    def predict_all_models(review):
        model_input, _ = encode_review(review, word2idx, max_len)
        rows = []
        for name in MODEL_NAMES:
            path = model_file(name, MODELS_DIR)
            model = cached_model(name, path.stat().st_mtime_ns)
            score = predict_probability(model, model_input)
            label, model_score = describe_prediction(score)
            rows.append(
                {
                    "Model": name,
                    "Prediction": label,
                    "Model score": model_score,
                    "P(positive)": score,
                }
            )
        return rows

    def predict_selected(review, model_choice):
        valid, message = validate_review(review)
        if not valid:
            return None, [], message
        rows = predict_all_models(review)
        selected = next(row for row in rows if row["Model"] == model_choice)
        chart = {
            "Positive": selected["P(positive)"],
            "Negative": 1.0 - selected["P(positive)"],
        }
        table = [
            [row["Model"], row["Prediction"], f"{row['Model score']:.1%}"]
            for row in rows
        ]
        return chart, table, ""

    demo = gr.Interface(
        fn=predict_selected,
        inputs=[
            gr.Textbox(lines=6, label="Movie review"),
            gr.Dropdown(choices=MODEL_NAMES, value=MODEL_NAMES[0], label="Model"),
        ],
        outputs=[
            gr.Label(num_top_classes=2, label="Selected model output"),
            gr.Dataframe(
                headers=["Model", "Prediction", "Model score"],
                label="Four-model comparison",
            ),
            gr.Textbox(label="Input status"),
        ],
        title="IMDB Movie Review Sentiment Analyzer",
        description=(
            "Predictions use the saved models and the same vocabulary and text "
            "pipeline as the training notebook. Model scores are not calibrated confidence."
        ),
    )
    demo.launch(share=False)


if __name__ == "__main__":
    main()
