"""tools/set_language_policy.py: per-language thresholds without touching weights."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy_runtime  # noqa: E402
from language_detector import (  # noqa: E402
    LanguageDetector,
    _confidence_cutoff,
    _margin_floor,
)
from tools.set_language_policy import main, parse_thresholds, update  # noqa: E402


def tiny_model(path: Path, calibration: dict) -> None:
    """Two-bucket model: enough to load, cheap to write."""
    meta = {
        "languages": ["en", "pl"],
        "members": [
            {
                "config": {
                    "buckets": 8,
                    "embedding_dim": 4,
                    "ngram_max": 1,
                    "word_features": False,
                    "hidden_dim": 0,
                    "preprocessing": "none",
                }
            }
        ],
        "calibration": calibration,
    }
    arrays = [
        {
            "embedding.weight": np.zeros((8, 4), dtype=np.float32),
            "classifier.weight": np.zeros((2, 4), dtype=np.float32),
            "classifier.bias": np.zeros(2, dtype=np.float32),
        }
    ]
    numpy_runtime.save_npz(path, meta, arrays)


class SetLanguagePolicyTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.source = self.root / "model.npz"
        tiny_model(
            self.source,
            {"temperature": 1.0, "min_confidence": 0.9, "min_margin_by_length": {"short": 0.9, "long": 0.9}},
        )

    def test_adds_per_language_keys_and_keeps_weights(self):
        out = self.root / "out.npz"
        calibration = update(self.source, out, {"en": 0.5}, {"en": 0.3}, "en coverage")
        self.assertEqual(calibration["min_confidence_by_language"], {"en": 0.5})
        self.assertEqual(calibration["min_margin_by_language"], {"en": 0.3})
        self.assertEqual(calibration["min_confidence"], 0.9)
        with np.load(self.source) as before, np.load(out) as after:
            for name in before.files:
                if name == numpy_runtime.META_KEY:
                    continue
                np.testing.assert_array_equal(before[name], after[name])
            self.assertNotEqual(bytes(before[numpy_runtime.META_KEY]), bytes(after[numpy_runtime.META_KEY]))

    def test_refuses_to_overwrite_input_or_existing_output(self):
        with self.assertRaises(ValueError):
            update(self.source, self.source, {"en": 0.5}, {}, None)
        out = self.root / "out.npz"
        out.write_bytes(b"x")
        with self.assertRaises(ValueError):
            update(self.source, out, {"en": 0.5}, {}, None)

    def test_unknown_language_and_bad_values_are_refused(self):
        with self.assertRaises(ValueError):
            parse_thresholds('{"xx": 0.5}', "min_confidence_by_language", {"en"})
        with self.assertRaises(ValueError):
            parse_thresholds('{"en": 1.5}', "min_confidence_by_language", {"en"})
        with self.assertRaises(ValueError):
            parse_thresholds('{"en": true}', "min_confidence_by_language", {"en"})
        with self.assertRaises(ValueError):
            parse_thresholds("not json", "min_confidence_by_language", {"en"})
        with self.assertRaises(ValueError):
            parse_thresholds("{}", "min_confidence_by_language", {"en"})

    def test_uncalibrated_model_is_refused(self):
        bare = self.root / "bare.npz"
        tiny_model(bare, {})
        with self.assertRaises(ValueError):
            update(bare, self.root / "out.npz", {"en": 0.5}, {}, None)

    def test_cli_reports_errors_without_writing(self):
        out = self.root / "cli.npz"
        code = main(["--input", str(self.source), "--output", str(out), "--min-confidence-by-language", '{"xx": 0.5}'])
        self.assertEqual(code, 1)
        self.assertFalse(out.exists())


class PerLanguageDecisionTest(unittest.TestCase):
    """decide() honours a per-language floor and cutoff over the length values."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def build(self, calibration):
        path = Path(self.dir.name) / "m.npz"
        tiny_model(path, calibration)
        return LanguageDetector(path)

    def test_per_language_margin_overrides_length_floor(self):
        # Flat model: both classes get probability 0.5, so margin is 0.
        strict = self.build({"temperature": 1.0, "min_margin_by_length": {"short": 0.5}})
        self.assertTrue(strict.decide("hello").uncertain)
        relaxed = self.build(
            {"temperature": 1.0, "min_margin_by_length": {"short": 0.5}, "min_margin_by_language": {"en": 0.0}}
        )
        self.assertFalse(relaxed.decide("hello").uncertain)

    def test_per_language_confidence_cutoff(self):
        strict = self.build({"temperature": 1.0, "min_confidence": 0.9})
        self.assertTrue(strict.decide("hello").uncertain)
        relaxed = self.build({"temperature": 1.0, "min_confidence": 0.9, "min_confidence_by_language": {"en": 0.1}})
        self.assertFalse(relaxed.decide("hello").uncertain)

    def test_other_languages_keep_the_global_policy(self):
        # Flat model: every text scores 0.5/0.5, so argmax is always index 0.
        detector = self.build({"temperature": 1.0, "min_confidence": 0.9, "min_confidence_by_language": {"pl": 0.1}})
        decision = detector.decide("hello")
        self.assertEqual(decision.best_language, "en")
        self.assertTrue(decision.uncertain)

    def test_update_refuses_unknown_language_without_cli(self):
        src = Path(self.dir.name) / "src.npz"
        tiny_model(src, {"temperature": 1.0, "min_confidence": 0.9})
        with self.assertRaises(ValueError):
            update(src, Path(self.dir.name) / "out.npz", {"xx": 0.5}, {}, None)


class PolicyResolutionTest(unittest.TestCase):
    """Most-specific-wins order for both cutoffs and floors."""

    def test_confidence_global_language_group(self):
        calibration = {
            "min_confidence": 0.9,
            "min_confidence_by_language": {"en": 0.5},
            "min_confidence_by_language_and_length": {"en": {"short": 0.7}},
        }
        self.assertEqual(_confidence_cutoff(calibration, "pl", "short"), 0.9)
        self.assertEqual(_confidence_cutoff(calibration, "en", "long"), 0.5)
        self.assertEqual(_confidence_cutoff(calibration, "en", "short"), 0.7)

    def test_margin_length_language_group(self):
        calibration = {
            "min_margin_by_length": {"short": 0.9},
            "min_margin_by_language": {"en": 0.3},
            "min_margin_by_language_and_length": {"en": {"short": 0.1}},
        }
        self.assertEqual(_margin_floor(calibration, "pl", "short"), 0.9)
        self.assertEqual(_margin_floor(calibration, "en", "long"), 0.3)
        self.assertEqual(_margin_floor(calibration, "en", "short"), 0.1)


if __name__ == "__main__":
    unittest.main()
