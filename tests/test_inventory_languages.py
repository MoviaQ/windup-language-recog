"""Offline checks for the M0 data inventory (no network)."""

import tempfile
import unittest
from pathlib import Path

from tools.inventory_languages import (
    build_rows,
    choose_primary,
    covered_codes,
    flores_codes,
)


class FloresTests(unittest.TestCase):
    def test_groups_script_variants_by_language(self):
        with tempfile.TemporaryDirectory() as directory:
            dev = Path(directory) / "dev"
            dev.mkdir()
            for name in ("ace_Latn.dev", "ace_Arab.dev", "eng_Latn.dev"):
                (dev / name).write_text("x\n", encoding="utf-8")
            grouped = flores_codes(Path(directory))
            self.assertEqual(grouped["ace"], ["ace_Arab", "ace_Latn"])
            self.assertEqual(grouped["eng"], ["eng_Latn"])

    def test_covered_codes_include_existing_labels(self):
        covered = covered_codes()
        self.assertIn("eng", covered)
        self.assertIn("hrv", covered)


class PrimaryTests(unittest.TestCase):
    def test_prefers_latin_when_available(self):
        self.assertEqual(choose_primary(["ace_Arab", "ace_Latn"]), "ace_Latn")

    def test_falls_back_to_sorted_first(self):
        self.assertEqual(choose_primary(["ckb_Arab", "ckb_Cyrl"]), "ckb_Cyrl")


class RowTests(unittest.TestCase):
    def test_counts_sources_and_sorts(self):
        flores = {"ace": ["ace_Latn"], "xyz": ["xyz_Latn"], "abc": ["abc_Latn"]}
        openlid = {"ace": {"files": ["data/ace_Latn.parquet"], "bytes": 100}}
        madlad = {"ace": {"files": ["a"], "bytes": 200}, "abc": {"files": [], "bytes": 0}}
        wikipedia = {"ace": "ace", "abc": "abc"}
        tatoeba = {"ace": 50, "abc": None}
        rows = build_rows(
            flores,
            skip=set(),
            openlid=openlid,
            madlad=madlad,
            wikipedia=wikipedia,
            tatoeba=tatoeba,
        )
        by_code = {row["code"]: row for row in rows}
        self.assertEqual(by_code["ace"]["non_flores_sources"], 4)
        self.assertEqual(by_code["abc"]["non_flores_sources"], 1)
        self.assertEqual(by_code["xyz"]["non_flores_sources"], 0)
        self.assertEqual(rows[0]["code"], "ace")

    def test_skip_removes_codes(self):
        rows = build_rows(
            {"ace": ["ace_Latn"], "eng": ["eng_Latn"]},
            skip={"ace"},
            openlid={},
            madlad={},
            wikipedia={},
            tatoeba={},
        )
        self.assertEqual([row["code"] for row in rows], ["eng"])


if __name__ == "__main__":
    unittest.main()
