import unittest
from pathlib import Path

from src.inference import (
    MODEL_NAMES,
    describe_prediction,
    encode_review,
    load_config_and_vocab,
    load_model,
    model_file,
    validate_review,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "outputs" / "artifacts"
MODELS_DIR = ROOT / "outputs" / "models"


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.vocabulary = load_config_and_vocab(ARTIFACTS)

    def test_review_validation_rejects_empty_nonreview_and_overlong_text(self):
        self.assertFalse(validate_review("")[0])
        self.assertFalse(validate_review(None)[0])
        self.assertFalse(validate_review(123)[0])
        self.assertFalse(validate_review("😊 !!! 123")[0])
        self.assertFalse(validate_review("word " * 4001)[0])
        self.assertTrue(validate_review("A good movie with a clear story")[0])

    def test_encoding_uses_saved_vocabulary_and_configured_sequence_shape(self):
        encoded, info = encode_review(
            "A wonderful movie with great acting.",
            self.vocabulary,
            self.config["MAX_LEN"],
        )
        self.assertEqual(encoded.shape, (1, self.config["MAX_LEN"]))
        self.assertEqual(str(encoded.dtype), "int32")
        self.assertEqual(info["cleaned_text"], "a wonderful movie with great acting")

    def test_encoding_reports_unknown_words_and_truncation(self):
        unknown_text = "zzqunlikelytoken zzqanotherunknown zzqthirdunknown"
        _, unknown_info = encode_review(
            unknown_text, self.vocabulary, self.config["MAX_LEN"]
        )
        _, long_info = encode_review(
            "great " * (self.config["MAX_LEN"] + 1),
            self.vocabulary,
            self.config["MAX_LEN"],
        )
        self.assertEqual(unknown_info["unknown_share"], 1.0)
        self.assertTrue(long_info["truncated"])

    def test_model_paths_match_notebook_saving_convention(self):
        expected_names = {
            "Simple RNN": "Simple_RNN.keras",
            "LSTM": "LSTM.keras",
            "GRU": "GRU.keras",
            "Bidirectional LSTM": "Bidirectional_LSTM.keras",
        }
        for name in MODEL_NAMES:
            self.assertEqual(model_file(name, MODELS_DIR).name, expected_names[name])

    def test_missing_model_fails_before_tensorflow_import(self):
        missing_path = MODELS_DIR / "not_a_trained_model.keras"
        with self.assertRaises(FileNotFoundError):
            load_model(missing_path)

    def test_sigmoid_score_decoding(self):
        self.assertEqual(describe_prediction(0.7), ("Positive", 0.7))
        self.assertEqual(describe_prediction(0.2), ("Negative", 0.8))

    @unittest.skipUnless(
        all(model_file(name, MODELS_DIR).is_file() for name in MODEL_NAMES),
        "Requires all four trained model files.",
    )
    def test_trained_models_load_and_predict(self):
        text, _ = encode_review(
            "A good film with strong performances.",
            self.vocabulary,
            self.config["MAX_LEN"],
        )
        from src.inference import predict_probability

        for name in MODEL_NAMES:
            model = load_model(model_file(name, MODELS_DIR))
            score = predict_probability(model, text)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
