"""Offline checks for the report subsetting tool."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools.subset_macro_f1 import load_group, main, subset_macro_f1

ROOT = Path(__file__).resolve().parents[1]

REPORT = {
    "systems": {
        "ours": {
            "full": {
                "per_language": {
                    "de": {"success": 0, "support": 10, "precision": 1.0, "recall": 1.0, "f1": 1.0},
                    "en": {"success": 0, "support": 10, "precision": 1.0, "recall": 0.5, "f1": 2 / 3},
                    "zu": {"success": 0, "support": 10, "precision": 1.0, "recall": 0.0, "f1": 0.0},
                }
            }
        }
    }
}


class SubsetTests(unittest.TestCase):
    def test_group_is_averaged_over_its_labels(self):
        result = subset_macro_f1(REPORT, "ours", "full", ["de", "zu"])
        self.assertEqual(result["labels"], 2)
        self.assertAlmostEqual(result["macro_f1"], 0.5)
        self.assertEqual(result["missing"], [])

    def test_all_uses_every_scored_label(self):
        result = subset_macro_f1(REPORT, "ours", "full", None)
        self.assertEqual(result["labels"], 3)
        self.assertAlmostEqual(result["macro_f1"], (1.0 + 2 / 3 + 0.0) / 3)

    def test_unscored_labels_are_reported_not_dropped(self):
        result = subset_macro_f1(REPORT, "ours", "full", ["de", "xx"])
        self.assertEqual(result["missing"], ["xx"])
        self.assertEqual(result["labels"], 1)

    def test_empty_group_is_refused(self):
        with self.assertRaises(ValueError):
            subset_macro_f1(REPORT, "ours", "full", ["xx"])

    def test_group_spec_parsing(self):
        self.assertEqual(load_group("all"), ("all", None))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.json"
            path.write_text(json.dumps(["de", "en"]), encoding="utf-8")
            self.assertEqual(load_group(f"old={path}"), ("old", ["de", "en"]))
        with self.assertRaises(ValueError):
            load_group("bogus")

    def test_cli_prints_a_row_per_group_and_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            report_path.write_text(json.dumps(REPORT), encoding="utf-8")
            labels_path = Path(tmp) / "labels.json"
            labels_path.write_text(json.dumps(["de", "en"]), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                code = main(["--report", str(report_path), "--group", f"old={labels_path}",
                             "--slice", "full"])
        self.assertEqual(code, 0)
        self.assertIn("| ours | old | 2 | 20 | 83.33 |", output.getvalue())


if __name__ == "__main__":
    unittest.main()
