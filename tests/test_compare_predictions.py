"""Offline checks for the paired A/B comparison tool."""

import tempfile
import unittest
from pathlib import Path

from tools.compare_predictions import compare, load_predictions


class LoadTests(unittest.TestCase):
    def test_reads_jsonl_by_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.jsonl"
            path.write_text(
                '{"id": "a:1:full", "gold": "en", "ours": "en"}\n{"id": "a:1:p20", "gold": "en", "ours": "de"}\n',
                encoding="utf-8",
            )
            rows = load_predictions(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows["a:1:p20"]["ours"], "de")

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.jsonl"
            path.write_text(
                '{"id": "a:1:full", "gold": "en", "ours": "en"}\n{"id": "a:1:full", "gold": "en", "ours": "de"}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_predictions(path)


class CompareTests(unittest.TestCase):
    def test_reports_a_loss_as_negative_difference(self):
        golds = ["en", "en", "de", "de"]
        other = ["en", "en", "de", "de"]
        ours = ["en", "de", "de", "de"]
        result = compare(
            golds,
            ours,
            other,
            groups=["s1", "s1", "s2", "s2"],
            slices={"full": [0, 1, 2, 3]},
            resamples=200,
        )
        entry = result["full"]
        self.assertAlmostEqual(entry["accuracy_difference"], -0.25)
        self.assertEqual(entry["other_only_correct"], 1)
        self.assertEqual(entry["ours_only_correct"], 0)
        self.assertEqual(entry["texts"], 4)

    def test_reports_a_gain_as_positive_difference(self):
        golds = ["en", "de"]
        other = ["en", "en"]
        ours = ["en", "de"]
        result = compare(
            golds,
            ours,
            other,
            groups=["s1", "s2"],
            slices={"full": [0, 1]},
            resamples=200,
        )
        self.assertAlmostEqual(result["full"]["accuracy_difference"], 0.5)
        self.assertEqual(result["full"]["ours_only_correct"], 1)

    def test_slices_are_independent(self):
        golds = ["en", "de"]
        other = ["en", "en"]
        ours = ["de", "de"]
        result = compare(
            golds,
            ours,
            other,
            groups=["s1", "s2"],
            slices={"full": [0, 1], "first": [0]},
            resamples=200,
        )
        self.assertAlmostEqual(result["full"]["accuracy_difference"], 0.0)
        self.assertAlmostEqual(result["first"]["accuracy_difference"], -1.0)


if __name__ == "__main__":
    unittest.main()
