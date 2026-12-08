"""Unit tests for the extra-corpus builder helpers (E2.3 data)."""

import json
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from build_extra_corpus import (  # noqa: E402
    code_from_script,
    is_leak,
    load_language_list,
)


class CodeMappingTest(unittest.TestCase):
    def test_label_map_resolves_three_letter_codes(self):
        inverse = {"kab_Latn": "kab", "kab": "kab", "bos_Latn": "bs", "bos": "bs"}
        self.assertEqual(code_from_script("kab_Latn", inverse), "kab")
        self.assertEqual(code_from_script("kab", inverse), "kab")
        self.assertEqual(code_from_script("bos_Latn", inverse), "bs")
        self.assertIsNone(code_from_script("xyz_Latn", inverse))


class LanguageListTest(unittest.TestCase):
    def test_accepts_dict_and_list(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "languages.json"
            path.write_text(json.dumps({"pl": "Polish", "en": "English"}), encoding="utf-8")
            self.assertEqual(load_language_list(path), ["pl", "en"])
            path.write_text(json.dumps(["pl", "en"]), encoding="utf-8")
            self.assertEqual(load_language_list(path), ["pl", "en"])


class LeakFilterTest(unittest.TestCase):
    def test_exact_and_shingle_matches(self):
        flores = {"hello world this is text", "sh:hello world this is text"}
        self.assertTrue(is_leak("hello world this is text", flores))
        self.assertTrue(is_leak("hello world this is text extra", flores))
        self.assertFalse(is_leak("completely different words here", flores))


if __name__ == "__main__":
    unittest.main()
