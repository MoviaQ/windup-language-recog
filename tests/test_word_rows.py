"""Offline checks for the isolated-word augmentation (experiment E1.0)."""

import unittest

from dataset_utils import add_word_rows


class WordRowTests(unittest.TestCase):
    def test_zero_share_changes_nothing(self):
        texts, targets = ["hello world"], [1]
        new_texts, new_targets = add_word_rows(
            texts, targets, share=0.0, min_chars=3, seed=0
        )
        self.assertEqual(new_texts, ["hello world"])
        self.assertEqual(new_targets, [1])

    def test_full_share_adds_one_word_per_eligible_row(self):
        texts = ["hello world", "x", "123", "Dzień dobry"]
        targets = [0, 1, 2, 3]
        new_texts, new_targets = add_word_rows(
            texts, targets, share=1.0, min_chars=3, seed=0
        )
        self.assertEqual(len(new_texts), 6)
        self.assertEqual(new_targets, [0, 1, 2, 3, 0, 3])
        self.assertIn(new_texts[4], {"hello", "world"})
        self.assertIn(new_texts[5], {"Dzień", "dobry"})

    def test_augmented_rows_respect_the_length_floor(self):
        texts = ["ab abc abcd", "abcde fghij"]
        new_texts, _ = add_word_rows(
            texts, [0, 0], share=1.0, min_chars=4, seed=1
        )
        self.assertTrue(all(len(text) >= 4 for text in new_texts[2:]))

    def test_same_seed_gives_the_same_rows(self):
        texts = [f"sentence number {index} with words" for index in range(200)]
        targets = [index % 3 for index in range(200)]
        first = add_word_rows(texts, targets, share=0.5, min_chars=3, seed=7)
        second = add_word_rows(texts, targets, share=0.5, min_chars=3, seed=7)
        self.assertEqual(first, second)

    def test_labels_are_preserved_and_inputs_untouched(self):
        texts = ["alpha beta", "gamma delta"]
        targets = [5, 9]
        new_texts, new_targets = add_word_rows(
            texts, targets, share=1.0, min_chars=3, seed=0
        )
        self.assertEqual(texts, ["alpha beta", "gamma delta"])
        self.assertEqual(targets, [5, 9])
        self.assertEqual(new_targets[:2], [5, 9])
        self.assertEqual(new_targets[2:], [5, 9])

    def test_share_is_bounded(self):
        with self.assertRaises(ValueError):
            add_word_rows(["hello"], [0], share=1.5, min_chars=3, seed=0)
        with self.assertRaises(ValueError):
            add_word_rows(["hello"], [0], share=-0.1, min_chars=3, seed=0)

    def test_length_floor_must_be_positive(self):
        with self.assertRaises(ValueError):
            add_word_rows(["hello"], [0], share=0.5, min_chars=0, seed=0)

    def test_non_alphabetic_numerals_are_not_words(self):
        # Ethiopic numbers match the word regex but fail str.isalpha(),
        # which used to crash training after the augmentation was added.
        texts = ["፲፱፻፳፱ ሰላም ዓለም", "abc123 def"]
        new_texts, new_targets = add_word_rows(
            texts, [0, 1], share=1.0, min_chars=3, seed=0
        )
        self.assertEqual(len(new_texts), 4)
        self.assertIn(new_texts[2], {"ሰላም", "ዓለም"})
        self.assertIn(new_texts[3], {"abc", "def"})
        self.assertTrue(all(any(c.isalpha() for c in t) for t in new_texts[2:]))

    def test_mojibake_removed_by_ticket_v2_is_not_a_word(self):
        # ftfy turns ÀüÀï into symbols, so encode() would reject it; the
        # augmentation must drop it instead of crashing the training run.
        kept, _ = add_word_rows(
            ["ÀüÀï"], [0], share=1.0, min_chars=3, seed=0,
            preprocessing="ticket_v2",
        )
        self.assertEqual(kept, ["ÀüÀï"])
        with_ticket, _ = add_word_rows(
            ["ÀüÀï hello"], [0], share=1.0, min_chars=3, seed=0,
            preprocessing="ticket_v2",
        )
        self.assertIn(with_ticket[-1], {"hello"})


if __name__ == "__main__":
    unittest.main()
