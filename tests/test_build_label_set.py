"""Offline checks for the 186-label generator (no network, no FLORES data)."""

import unittest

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
            {"code": "zul", "primary_flores": "zul_Latn", "sources": "openlid|madlad"},
            {"code": "ace", "primary_flores": "ace_Latn", "sources": "openlid"},
        ]

    def test_appends_new_labels_after_existing_in_sorted_order(self):
        languages, document = build_label_set(
            self.existing, self.inventory, self.flores
        )
        self.assertEqual(list(languages), ["en", "ace", "zu"])
        self.assertEqual(document["labels"]["zu"], "zul_Latn")
        self.assertEqual(document["flores"]["ace_Latn"], "ace")
        self.assertEqual(document["sources"]["zu"], ["openlid", "madlad"])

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
                [{"code": "ace", "primary_flores": "ace_Latn", "sources": "openlid"}],
                {"ace": "ace_Latn"},
            )


if __name__ == "__main__":
    unittest.main()
