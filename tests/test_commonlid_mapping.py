"""Tests for the CommonLID label mapping (macrolanguage aliases)."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import evaluate_commonlid  # noqa: E402


class CommonLidAliasTest(unittest.TestCase):
    def test_aliases_are_well_formed(self):
        for tag, code in evaluate_commonlid.MACROLANGUAGE_ALIASES.items():
            self.assertEqual(len(tag), 3, tag)
            self.assertEqual(tag, tag.lower(), tag)
            self.assertEqual(len(code), 2, code)

    def test_aliases_resolve_to_shipped_codes(self):
        languages = set(json.loads((ROOT / "data" / "languages.json").read_text(encoding="utf-8")))
        for tag, code in evaluate_commonlid.MACROLANGUAGE_ALIASES.items():
            if code in languages:
                continue
            # The 185/188 label sets may include codes absent from the 100 set.
            self.fail(f"alias {tag}->{code} points at a code in no shipped set")


if __name__ == "__main__":
    unittest.main()
