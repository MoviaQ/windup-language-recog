"""Offline checks for the per-label comparison tool."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tools.compare_labels import label_differences, main

REPORT = {
    "systems": {
        "ours": {
            "full": {
                "per_language": {
                    "de": {"support": 10, "f1": 1.0},
                    "en": {"support": 10, "f1": 0.8},
                    "zu": {"support": 5, "f1": 0.2},
                }
            }
        },
        "other": {
            "full": {
                "per_language": {
                    "de": {"support": 10, "f1": 0.9},
                    "en": {"support": 10, "f1": 0.9},
                    "zu": {"support": 5, "f1": 0.6},
                }
            }
        },
    }
}


class DifferenceTests(unittest.TestCase):
    def test_rows_are_sorted_and_limited_to_shared_labels(self):
        rows = label_differences(REPORT, "ours", "other", "full")
        self.assertEqual([row["label"] for row in rows], ["zu", "en", "de"])
        self.assertAlmostEqual(rows[0]["difference"], -0.4)
        self.assertAlmostEqual(rows[-1]["difference"], 0.1)

    def test_report_without_shared_labels_is_refused(self):
        empty = {"systems": {"a": {"full": {"per_language": {}}}, "b": {"full": {"per_language": {}}}}}
        with self.assertRaises(ValueError):
            label_differences(empty, "a", "b", "full")

    def test_cli_prints_both_sides_and_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            report_path.write_text(json.dumps(REPORT), encoding="utf-8")
            csv_path = Path(tmp) / "diff.csv"
            output = io.StringIO()
            with redirect_stdout(output):
                code = main(["--report", str(report_path), "--other", "other", "--top", "1", "--output", str(csv_path)])
            self.assertEqual(code, 0)
            self.assertIn("macro F1 gap:", output.getvalue())
            text = csv_path.read_text(encoding="utf-8")
            self.assertEqual(text.count("\n"), 4)  # header plus three labels


if __name__ == "__main__":
    unittest.main()
