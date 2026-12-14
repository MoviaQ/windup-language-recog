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
import evaluate_commonlid  # noqa: E402
from language_detector import Decision, LanguageDetector, NoLettersError  # noqa: E402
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
    decision = Decision(best_language=best, confidence=confidence, margin=0.0,
                        reasons=tuple(reasons), length_group=length_group, calibrated=True)
    return diagnose_und.Row(gold, decision)


class SummaryTest(unittest.TestCase):
    def test_counts_by_reason_bucket_language_and_length(self):
        rows = [
            row("en", "en", 0.99, ()),
            row("en", "en", 0.93, ("low_margin",)),
            row("en", "en", 0.92, ("low_confidence",)),
            row("en", "es", 0.85, ("low_confidence", "low_margin")),
            row("es", "es", 0.96, ("low_margin",), "long"),
            diagnose_und.Row("en", None),
            diagnose_und.Row("pl", None),
        ]
        summary = diagnose_und.summarize(rows)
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

    def test_policy_lists_absent_gates_as_null(self):
        policy = diagnose_und.policy_summary({"temperature": 0.9, "min_confidence": 0.93,
                                              "min_margin_by_length": {"short": 0.91, "long": 0.92}})
        self.assertEqual(policy["min_confidence"], 0.93)
        self.assertEqual(policy["min_margin_by_length"], {"short": 0.91, "long": 0.92})
        self.assertIn("min_confidence_by_language", policy)
        self.assertIsNone(policy["min_confidence_by_language"])
        self.assertIsNone(policy["ambiguous_single_words"])


class DiagnoseTest(unittest.TestCase):
    """The glue: decisions in input order, letterless kept as a count, slices summarized."""

    def test_report_from_tiny_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            build_tiny_model(path, {"temperature": 1.0, "min_confidence": 1.000001})
            texts = ["hello there", "123 !!!", "Bonjour tout le monde ici", "secret sentence"]
            golds = ["aa", "bb", "cc", "aa"]
            report = diagnose_und.diagnose(path, texts, golds, workers=1,
                                           slices={"first": [0, 1], "rest": [2, 3]})
        self.assertEqual((report["texts"], report["letterless"], report["refused"]), (3, 1, 3))
        self.assertEqual(report["refused_by_reasons"], {"low_confidence": 3})
        self.assertEqual(report["by_gold_language"]["aa"]["texts"], 2)
        self.assertEqual((report["by_slice"]["first"]["texts"], report["by_slice"]["first"]["letterless"]), (1, 1))
        self.assertEqual(report["by_slice"]["rest"]["texts"], 2)
        self.assertNotIn("secret", json.dumps(report))

    def test_only_letterless_text_is_turned_into_none(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "model.npz"
        build_tiny_model(path, {})
        detector = LanguageDetector(path)
        with self.assertRaises(NoLettersError):
            detector.decide("123 !!!")
        detector.encoding_options = {**detector.encoding_options, "preprocessing": "bogus"}
        with self.assertRaises(ValueError) as caught:
            detector.decide("hello")
        self.assertNotIsInstance(caught.exception, NoLettersError)


class CommonLIDRowsTest(unittest.TestCase):
    def test_malformed_lines_are_counted_and_empty_input_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            with self.assertRaises(ValueError):
                evaluate_commonlid.load_rows(data, {"eng": "en"})
            (data / "eng-commonlid.jsonl").write_text(
                '{"tag": "eng", "text": "Hello there"}\n{broken\n'
                '{"tag": "xxx", "text": "Other"}\n{"tag": "eng", "text": "123"}\n',
                encoding="utf-8",
            )
            loaded = evaluate_commonlid.load_rows(data, {"eng": "en"})
        self.assertEqual(loaded.rows, [("Hello there", "en")])
        self.assertEqual((loaded.malformed, loaded.letterless, loaded.skipped_tags["xxx"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
