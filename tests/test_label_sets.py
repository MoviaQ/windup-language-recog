"""Consistency checks for the label sets and their external maps.

These files are edited by hand across releases, so a mismatch (a code added
to data/languages.json but missing from the FLORES map, or a label set that
silently drops a code) must fail here rather than at evaluation time.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import evaluate_flores  # noqa: E402


def load(name: str):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


class LabelSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = set(load("languages.json"))
        cls.l185 = set(load("languages-185.json"))
        cls.l188 = set(load("languages-188.json"))
        cls.glotlid = load("glotlid_labels.json")

    def test_flores_map_covers_every_code(self):
        missing = sorted(self.base - set(evaluate_flores.FLORES_FOR_CODE))
        self.assertEqual(missing, [], "codes without a FLORES-200 file")

    def test_flores_map_has_no_extra_codes(self):
        extra = sorted(set(evaluate_flores.FLORES_FOR_CODE) - self.base)
        self.assertEqual(extra, [], "FLORES map contains codes outside languages.json")

    def test_extra_variants_point_at_known_codes(self):
        for flores, code in evaluate_flores.EXTRA_VARIANTS.items():
            self.assertIn(code, self.base, f"{flores} maps to unknown code {code}")

    def test_language_sets_are_nested(self):
        self.assertTrue(self.base <= self.l185, "100-code set is not a subset of 185")
        self.assertTrue(self.l185 <= self.l188, "185-code set is not a subset of 188")

    def test_every_code_has_a_teacher_label_or_is_declared_unreachable(self):
        labels = self.glotlid["labels"]
        unreachable = set(self.glotlid.get("unreachable_labels", {}))
        missing = sorted(
            code for code in self.base
            if code not in labels and code not in unreachable
        )
        self.assertEqual(missing, [], "codes without GlotLID labels")

    def test_glotlid_labels_are_nonempty_lists(self):
        for code, values in self.glotlid["labels"].items():
            self.assertIsInstance(values, list, code)
            self.assertTrue(values, f"{code} has an empty label list")
            for label in values:
                self.assertIn("_", label, f"{label} is not ISO 639-3 + script")

    def test_flores185_map_is_well_formed(self):
        document = load("flores185_map.json")
        self.assertIn("files", document)
        self.assertIsInstance(document["files"], dict)


if __name__ == "__main__":
    unittest.main()
