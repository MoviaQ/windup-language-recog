"""Offline checks for the 188-label generator (no network, no FLORES data)."""

import json
import unittest
from pathlib import Path

from tools.build_label_set import build_label_set, choose_label, language_name


class LabelChoiceTests(unittest.TestCase):
    def test_uses_iso_639_1_when_free(self):
        self.assertEqual(choose_label("zul", set()), "zu")
        self.assertEqual(choose_label("epo", set()), "eo")

    def test_falls_back_to_three_letters_on_collision(self):
        self.assertEqual(choose_label("zul", {"zu"}), "zul")

    def test_three_letters_when_no_two_letter_code(self):
        self.assertEqual(choose_label("ace", set()), "ace")

    def test_name_override_for_codes_without_pycountry_name(self):
        self.assertEqual(language_name("ajp"), "South Levantine Arabic")


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.existing = {"en": {"name": "English"}}
        self.flores = {"en": "eng_Latn"}
        self.inventory = [
            {
                "code": "zul",
                "primary_flores": "zul_Latn",
                "madlad_code": "zu",
                "wiki_code": "zu",
                "tatoeba_bytes": "10",
                "openlid_files": "data/zul_Latn.parquet",
            },
            {
                "code": "ace",
                "primary_flores": "ace_Latn",
                "madlad_code": "ace",
                "wiki_code": "ace",
                "tatoeba_bytes": "0",
                "openlid_files": "data/ace_Latn.parquet",
            },
        ]

    def test_appends_new_labels_after_existing_in_sorted_order(self):
        languages, document = build_label_set(self.existing, self.inventory, self.flores)
        self.assertEqual(list(languages), ["en", "ace", "zu"])
        self.assertEqual(document["labels"]["zu"], "zul_Latn")
        self.assertEqual(document["flores"]["ace_Latn"], "ace")
        self.assertEqual(document["files"]["ace"], ["ace_Latn"])
        self.assertEqual(document["sources"]["zu"]["madlad"], "zu")
        self.assertEqual(document["sources"]["zu"]["openlid"], ["data/zul_Latn.parquet"])

    def test_wikipedia_edition_alias_when_inventory_has_no_code(self):
        inventory = [
            {
                "code": "yue",
                "primary_flores": "yue_Hant",
                "madlad_code": "",
                "wiki_code": "",
                "tatoeba_bytes": "0",
                "openlid_files": "",
            },
        ]
        _, document = build_label_set(self.existing, inventory, self.flores)
        self.assertEqual(document["sources"]["yue"]["wikipedia"], "zh-yue")

    def test_existing_mapping_is_preserved(self):
        _, document = build_label_set(self.existing, self.inventory, self.flores)
        self.assertEqual(document["labels"]["en"], "eng_Latn")

    def test_duplicate_flores_file_is_refused(self):
        inventory = [
            {"code": "ace", "primary_flores": "eng_Latn", "sources": "openlid"},
        ]
        with self.assertRaises(ValueError):
            build_label_set(self.existing, inventory, self.flores)

    def test_label_collision_is_refused(self):
        # "ace" has no ISO 639-1 code, so it would reuse the existing 3-letter label.
        with self.assertRaises(ValueError):
            build_label_set(
                {"ace": {"name": "Achinese"}},
                [
                    {
                        "code": "ace",
                        "primary_flores": "ace_Latn",
                        "madlad_code": "",
                        "wiki_code": "",
                        "tatoeba_bytes": "0",
                        "openlid_files": "",
                    }
                ],
                {"ace": "ace_Latn"},
            )


if __name__ == "__main__":
    unittest.main()


class ShippedLabelSetTests(unittest.TestCase):
    def test_185_files_merge_the_three_dialects_into_ar(self):
        root = Path(__file__).resolve().parents[1]
        languages = json.loads((root / "data" / "languages-185.json").read_text(encoding="utf-8"))
        document = json.loads((root / "data" / "flores185_map.json").read_text(encoding="utf-8"))
        self.assertEqual(len(languages), 185)
        self.assertEqual(set(languages), set(document["labels"]))
        for code in ("acm", "ajp", "apc"):
            self.assertNotIn(code, languages)
            self.assertNotIn(code, document["labels"])
        self.assertEqual(document["files"]["ar"], ["arb_Arab", "acm_Arab", "ajp_Arab", "apc_Arab"])
