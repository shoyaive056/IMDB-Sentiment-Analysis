# IMDB Movie Review Sentiment Analysis

Compare four trained recurrent neural networks for binary sentiment classification of IMDB movie reviews: Simple RNN, LSTM, GRU, and Bidirectional LSTM.

This repository contains the Streamlit application, the saved models and preprocessing artifacts, and the evaluation outputs available from the original project. The app performs inference only; it does not train models or require the original dataset CSV.

## Features

The **CINE·SCOPE** application organizes the project into five top-level sections:

1. **Home** — editorial movie review spotlights, AI analyzer showcase, and recorded test highlights.
2. **Movies** — searchable review spotlight discovery catalog and saved Stage 10 benchmark predictions (explicitly scoped to review text since movie catalog metadata is not in the dataset).
3. **AI Review Analyzer** — conversational review analysis studio supporting single-model and four-model consensus predictions, sample chips, and token/OOV diagnostics.
4. **Model Insights** — interactive hub for **Model Comparison**, **Performance Dashboard**, **Error Analysis**, and **Dataset Explorer**.
5. **About** — architecture specifications, preprocessing methodology, and limitations.

The interface uses a dark editorial cinema theme (`#101318` / `#171C24` / `#E8B84A`), modular `ui/` components, Altair charts, and responsive layouts. Predictions use the saved vocabulary and configuration; model files are cached after loading. The displayed sigmoid output is a model score, not calibrated confidence. Optional reports are shown only when their files exist.

## Models and saved results

The four original trained models are included without modification:

| Model | File |
|---|---|
| Simple RNN | `outputs/models/Simple_RNN.keras` |
| LSTM | `outputs/models/LSTM.keras` |
| GRU | `outputs/models/GRU.keras` |
| Bidirectional LSTM | `outputs/models/Bidirectional_LSTM.keras` |

The saved preprocessing artifacts are `outputs/artifacts/config.json` and `outputs/artifacts/vocab.json`. Evaluation tables, figures, and error-analysis exports are in `outputs/`.

The values below are copied from the supplied `outputs/tables/s9_model_comparison.csv`; they have not been recalculated for this deployment copy.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Simple RNN | 0.8201 | 0.7802 | 0.8931 | 0.8328 |
| LSTM | 0.8729 | 0.8746 | 0.8718 | 0.8732 |
| GRU | 0.8907 | 0.8892 | 0.8935 | 0.8913 |
| Bidirectional LSTM | 0.8804 | 0.8545 | 0.9180 | 0.8851 |

The supplied comparison table contains final-test metrics but does not contain a validation-F1 column. Therefore this README does not claim which model was selected by validation F1. The source project did not contain separate training-history CSV or per-model classification-report CSV files; the application reports those artifacts as unavailable rather than fabricating them.

The public error-analysis CSVs retain labels, sequence lengths, and model scores but omit the original review text. The original source dataset is not included.

## Methodology

The training notebook compares the four architectures with the same cleaned review data, vocabulary, sequence length, and stratified data split. Text is cleaned and normalized, labels are encoded as negative `0` and positive `1`, and the vocabulary uses padding ID `0` and OOV ID `1`. Sequences are padded or truncated to the configured length. Model selection is intended to use validation F1 before final test-set comparison.

The original notebook is included as a training reference. It is not required by the deployed app and is not run by Streamlit Community Cloud. The dataset is intentionally excluded.

## Project structure

```text
IMDB_Sentiment_Analysis_GitHub_Upload/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── IMDB_Sentiment_Analysis_RNN_LSTM_GRU.ipynb
├── .streamlit/
│   └── config.toml
├── data/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── inference.py
│   ├── predict_demo.py
│   └── text_pipeline.py
├── ui/
│   ├── __init__.py
│   ├── charts.py
│   ├── components.py
│   ├── data_loader.py
│   ├── movie_catalog.py
│   ├── styles.py
│   └── pages/
│       ├── __init__.py
│       ├── about.py
│       ├── analyzer.py
│       ├── dashboard.py
│       ├── dataset_explorer.py
│       ├── error_analysis.py
│       ├── model_comparison.py
│       ├── model_insights.py
│       ├── movies.py
│       └── overview.py
├── tests/
│   ├── test_inference.py
│   └── test_preprocessing.py
└── outputs/
    ├── artifacts/
    ├── figures/
    ├── models/
    ├── predictions/
    └── tables/
```

`app.py` serves as the entry point and routes to the modular CINE·SCOPE views under `ui/pages/`; there is no separate Streamlit `pages/` directory. The app resolves paths relative to its own file and does not load the dataset CSV.

## Runtime and dependencies

The app dependencies are pinned to versions tested with the saved models in the original Python 3.13.14 environment. Python 3.12 is the recommended deployment runtime because it is Streamlit Community Cloud's current default and the pinned packages publish compatible Linux wheels for it:

- Python 3.12 (recommended for Community Cloud)
- TensorFlow 2.21.0 (includes the Keras runtime)
- Keras 3.15.1
- NumPy 2.5.5
- pandas 3.1.1
- Streamlit 1.67.0

Matplotlib, scikit-learn, Gradio, IPython, and Jupyter are not required by the Streamlit entry point. The saved figures are served as image files. The optional `src/predict_demo.py` Gradio demo is included for reference; install Gradio separately if you want to run it.

The app's integration tests were run locally on Python 3.13.14. Python 3.12 package metadata and Linux wheel availability were checked, but a Python 3.12 environment was not available for local end-to-end testing.

## Run locally on Windows

From this repository root, create a Python 3.12 environment and install the pinned app dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app should open at `http://localhost:8501`. It does not need `data/IMDB Dataset.csv`.

Run the included tests with:

```powershell
python -m unittest discover -s tests -v
```

The model-loading test loads each of the four saved `.keras` files and checks that inference returns a sigmoid score.

## GitHub repository

Source repository: [shoyaive056/IMDB-Sentiment-Analysis](https://github.com/shoyaive056/IMDB-Sentiment-Analysis)

## Notes

- The original 50,000-review CSV, virtual environment, temporary files, and duplicate `outputs/outputs/` tree are excluded.
- No model was retrained and no evaluation result was changed.
- Separate training-history and classification-report CSV files were not present in the source outputs; those views remain optional in the app.
