"""Shared text pipeline for the IMDB sentiment project.

These are the SAME functions used in the notebook (Stages 1, 2, 4 and 5).
Using one copy guarantees that predictions use exactly the preprocessing,
vocabulary handling and sequence length that the models were trained with.
"""
import re
import html
import unicodedata
from collections import Counter
import numpy as np

def clean_raw_text(text):
    # Stage 1: remove noise but keep the wording (no lowercasing yet)
    text = html.unescape(text)                                   # &amp; -> &
    text = re.sub(r"<[^>]+>", " ", text)                         # HTML tags such as <br />
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)           # web links
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")  # cafe, not caf-with-accent
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)                 # hidden control characters
    text = re.sub(r"\s+", " ", text).strip()                     # extra spaces
    return text

NEGATION_WORDS = ["not", "no", "never", "nothing", "nor", "hardly",
                  "dont", "cant", "wont", "didnt", "doesnt", "isnt", "wasnt",
                  "couldnt", "wouldnt", "shouldnt", "aint"]

def preprocess_text(text):
    # Stage 2: normalise the cleaned text for the model
    text = text.lower()                                # lowercase
    text = text.replace("'", "")                       # don't -> dont (negation stays in the word)
    text = re.sub(r"([!?])", r" \1 ", text)            # keep ! and ? as separate tokens (they carry emotion)
    text = re.sub(r"[^a-z0-9!?\s]", " ", text)         # drop all other punctuation/symbols, keep digits (e.g. 10/10)
    text = re.sub(r"\s+", " ", text).strip()
    return text

PAD_TOKEN, OOV_TOKEN = "<PAD>", "<OOV>"      # id 0 = padding, id 1 = unknown word

def tokenize(text):
    # Text is already cleaned, so splitting on spaces gives the words
    return text.split()

def build_vocab(texts, vocab_size):
    # Count words and keep the most frequent ones. Returns the word -> id dictionary.
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    most_common = [w for w, _ in counter.most_common(vocab_size - 2)]   # 2 slots are for PAD and OOV
    id_to_word = [PAD_TOKEN, OOV_TOKEN] + most_common
    return {w: i for i, w in enumerate(id_to_word)}

def encode_text(text, word2idx):
    # Replace every word by its id; unknown words get the OOV id
    oov_id = word2idx[OOV_TOKEN]
    return [word2idx.get(w, oov_id) for w in tokenize(text)]

def pad_truncate(sequences, max_len):
    # Make every sequence exactly max_len long: cut long ones, pad short ones with 0 at the end
    out = np.zeros((len(sequences), max_len), dtype="int32")
    for i, seq in enumerate(sequences):
        seq = seq[:max_len]
        out[i, :len(seq)] = seq
    return out
