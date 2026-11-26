import unittest

import numpy as np

from src.text_pipeline import (
    OOV_TOKEN,
    PAD_TOKEN,
    build_vocab,
    clean_raw_text,
    encode_text,
    pad_truncate,
    preprocess_text,
)


class TextPipelineTests(unittest.TestCase):
    def test_cleaning_decodes_entities_and_removes_html_and_urls(self):
        cleaned = clean_raw_text(
            "Great &amp; fun<br />visit https://example.com/movie"
        )
        self.assertEqual(cleaned, "Great & fun visit")

    def test_preprocessing_keeps_negation_and_normalizes_case(self):
        processed = preprocess_text(clean_raw_text("I don't think it is NOT good!"))
        self.assertEqual(processed, "i dont think it is not good !")

    def test_vocabulary_maps_unknown_words_to_oov(self):
        vocabulary = build_vocab(["great movie", "great acting"], vocab_size=5)
        encoded = encode_text("great unseenword", vocabulary)
        self.assertEqual(vocabulary[PAD_TOKEN], 0)
        self.assertEqual(vocabulary[OOV_TOKEN], 1)
        self.assertEqual(encoded, [vocabulary["great"], vocabulary[OOV_TOKEN]])

    def test_sequences_are_post_padded_and_truncated_to_length(self):
        sequences = pad_truncate([[3, 4], [5, 6, 7, 8]], max_len=3)
        np.testing.assert_array_equal(
            sequences,
            np.asarray([[3, 4, 0], [5, 6, 7]], dtype="int32"),
        )
        self.assertEqual(sequences.dtype, np.dtype("int32"))


if __name__ == "__main__":
    unittest.main()
