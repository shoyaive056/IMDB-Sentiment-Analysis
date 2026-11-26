# Dataset

The original IMDB 50K review CSV is intentionally not included in this deployment repository. The Streamlit app uses the saved model, vocabulary, and evaluation artifacts under `outputs/` and does not read the CSV at runtime.

For training or reproducing the notebook workflow, obtain the dataset from the [Kaggle IMDB 50K Movie Reviews dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place `IMDB Dataset.csv` in the training project's expected data location. Do not commit the downloaded CSV to this deployment repository.
