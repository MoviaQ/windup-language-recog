"""U1: refusal reasons of the und gate and their aggregate report.

The reasons come from the same decision predict_details makes, so the
report cannot drift from the runtime rule. No corpus is needed.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import diagnose_und  # noqa: E402
from language_detector import LanguageDetector  # noqa: E402
from test_acceptance_mirror import build_tiny_model  # noqa: E402

TEXTS = ["hello", "Proszę o pomoc z kontem", "Bonjour tout le monde ici", "xyz abc"]


class DecisionReasonsTest(unittest.TestCase):
    def detector(self, calibration: dict) -> LanguageDetector:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model.npz"
        build_tiny_model(path, calibration)
        return LanguageDetector(path)

    def assert_matches_details(self, detector: LanguageDetector) -> None:
        for text in TEXTS:
            decision = detector.decide(text)
            self.assertEqual(decision.details, detector.predict_details(text))
            self.assertEqual(decision.details["uncertain"], bool(decision.reasons))

    def test_no_calibration_accepts_with_no_reasons(self):
        detector = self.detector({})
        self.assertEqual(detector.decide("hello").reasons, ())
        self.assert_matches_details(detector)

    def test_low_confidence(self):
        detector = self.detector({"temperature": 1.0, "min_confidence": 1.000001})
        self.assertEqual(detector.decide("hello").reasons, ("low_confidence",))
        self.assert_matches_details(detector)

    def test_confidence_equal_to_threshold_is_accepted(self):
        probe = self.detector({"temperature": 1.0})
        confidence = probe.predict_details("hello")["confidence"]
        detector = self.detector({"temperature": 1.0, "min_confidence": confidence})
        self.assertEqual(detector.decide("hello").reasons, ())

    def test_low_margin_alone_and_with_low_confidence(self):
        floors = {"short": 1.0, "long": 1.0}
        detector = self.detector({"temperature": 1.0, "min_confidence": 0.0, "min_margin_by_length": floors})
        self.assertEqual(detector.decide("hello").reasons, ("low_margin",))
        detector = self.detector(
            {"temperature": 1.0, "min_confidence": 1.000001, "min_margin_by_length": floors}
        )
        self.assertEqual(detector.decide("hello").reasons, ("low_confidence", "low_margin"))
        self.assert_matches_details(detector)

    def test_margin_equal_to_floor_is_accepted(self):
        probe = self.detector({"temperature": 1.0})
        margin = probe.predict_details("hello")["margin"]
        detector = self.detector({"temperature": 1.0, "min_margin_by_length": {"short": margin}})
        self.assertEqual(detector.decide("hello").reasons, ())

    def test_lexical_reasons(self):
        detector = self.detector({"temperature": 1.0, "ambiguous_single_words": ["hello"]})
        self.assertEqual(detector.decide("hello").reasons, ("ambiguous_word",))
        best = detector.predict_details("hello")["best_language"]
        other = next(code for code in detector.languages if code != best)
        detector = self.detector({"temperature": 1.0, "single_word_language": {"hello": other}})
        self.assertEqual(detector.decide("hello").reasons, ("lexical_conflict",))
        self.assert_matches_details(detector)

    def test_length_group_is_reported_even_without_length_policy(self):
        detector = self.detector({"temperature": 1.0, "min_confidence": 0.0})
        self.assertEqual(detector.decide("hello").length_group, "short")
        self.assertEqual(detector.decide("Bonjour tout le monde ici").length_group, "long")


def row(gold, best, confidence, reasons, length_group="short"):
    return {"gold": gold, "best": best, "confidence": confidence,
            "reasons": tuple(reasons), "length_group": length_group}


class SummaryTest(unittest.TestCase):
    def test_counts_by_reason_bucket_language_and_length(self):
        rows = [
            row("en", "en", 0.99, ()),
            row("en", "en", 0.93, ("low_margin",)),
            row("en", "en", 0.92, ("low_confidence",)),
            row("en", "es", 0.85, ("low_confidence", "low_margin")),
            row("es", "es", 0.96, ("low_margin",), "long"),
        ]
        summary = diagnose_und.summarize(rows, letterless=2)
        self.assertEqual(summary["texts"], 5)
        self.assertEqual(summary["letterless"], 2)
        self.assertEqual(summary["refused"], 4)
        self.assertEqual(summary["accepted"], 1)
        self.assertEqual(summary["refused_by_reasons"],
                         {"low_margin": 2, "low_confidence": 1, "low_confidence+low_margin": 1})
        self.assertEqual(summary["refused_with_confidence_at_least"], {"0.80": 4, "0.90": 3, "0.95": 1})
        # Refusals whose raw top-1 was right: the coverage the gate gives up.
        self.assertEqual(summary["refused_raw_correct"], 3)
        self.assertEqual(summary["by_gold_language"]["en"],
                         {"texts": 4, "refused": 3, "refused_raw_correct": 2})
        self.assertEqual(summary["by_length_group"]["long"],
                         {"texts": 1, "refused": 1, "refused_raw_correct": 1})

    def test_summary_carries_no_text(self):
        rows = [row("en", "en", 0.5, ("low_confidence",))]
        rows[0]["text"] = "secret sentence"
        self.assertNotIn("secret", json.dumps(diagnose_und.summarize(rows, letterless=0)))

    def test_policy_lists_absent_gates_explicitly(self):
        policy = diagnose_und.policy_summary({"temperature": 0.9, "min_confidence": 0.93,
                                              "min_margin_by_length": {"short": 0.91, "long": 0.92}})
        self.assertEqual(policy["min_confidence"], 0.93)
        self.assertEqual(policy["min_margin_by_length"], {"short": 0.91, "long": 0.92})
        self.assertEqual(policy["min_confidence_by_language"], "not present")
        self.assertEqual(policy["ambiguous_single_words"], "not present")


if __name__ == "__main__":
    unittest.main()
