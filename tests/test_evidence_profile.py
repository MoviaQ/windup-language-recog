"""Tests for the cached character classification used by evidence_profile."""

import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from language_detector import evidence_profile, is_cjk_char, is_latin_char  # noqa: E402


class CharacterClassTest(unittest.TestCase):
    def test_latin(self):
        self.assertTrue(is_latin_char("a"))
        self.assertTrue(is_latin_char("Ł"))
        self.assertFalse(is_latin_char("日"))

    def test_cjk_kana_hangul(self):
        for char in ("日", "あ", "ア", "한"):
            self.assertTrue(is_cjk_char(char), char)
        self.assertFalse(is_cjk_char("a"))

    def test_evidence_profile_length_groups(self):
        self.assertEqual(evidence_profile("hello world this is long")[0], "long")
        self.assertEqual(evidence_profile("hello")[0], "short")
        self.assertEqual(evidence_profile("こんにちは")[0], "short")
        self.assertEqual(evidence_profile("日本語のテキストです")[0], "long")


if __name__ == "__main__":
    unittest.main()
