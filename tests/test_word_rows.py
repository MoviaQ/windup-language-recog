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

    def test_min_dominance_drops_minority_and_ambiguous_cross_label_words(self):
        # "system" appears 9x in class 0 and 1x in class 1 (dominance 0.90 vs 0.10, case-insensitively).
        # "online" appears 5x in class 0 and 5x in class 1 (dominance 0.50 in both).
        texts = ["System"] * 9 + ["system"] + ["online"] * 5 + ["Online"] * 5
        targets = [0] * 9 + [1] + [0] * 5 + [1] * 5
        kept_texts, kept_targets = add_word_rows(
            texts,
            targets,
            share=1.0,
            min_chars=3,
            seed=0,
            min_dominance=0.85,
        )
        added_pairs = list(zip(kept_texts[len(texts) :], kept_targets[len(targets) :]))
        self.assertEqual(len(added_pairs), 9)
        self.assertTrue(all(word.casefold() == "system" and label == 0 for word, label in added_pairs))

    def test_strict_dominance_drops_all_colliding_words(self):
        texts = ["alpha"] * 4 + ["alpha"] + ["unique"] * 2
        targets = [0] * 4 + [1] + [1] * 2
        kept_texts, kept_targets = add_word_rows(
            texts,
            targets,
            share=1.0,
            min_chars=3,
            seed=0,
            min_dominance=1.0,
        )
        added = list(zip(kept_texts[len(texts) :], kept_targets[len(targets) :]))
        self.assertEqual(added, [("unique", 1), ("unique", 1)])

    def test_max_freq_caps_frequent_words_after_dominance_check(self):
        # "the" is 90% in class 0 (90 vs 10). Capping class 0 to ~10 must NOT happen
        # before dominance is measured, otherwise class 0 dominance would fall to 50%.
        texts = ["the"] * 90 + ["the"] * 10 + ["rareword"] * 5
        targets = [0] * 90 + [1] * 10 + [0] * 5
        kept_texts, kept_targets = add_word_rows(
            texts,
            targets,
            share=1.0,
            min_chars=3,
            seed=42,
            min_dominance=0.85,
            max_freq=10,
        )
        added_pairs = list(zip(kept_texts[len(texts) :], kept_targets[len(targets) :]))
        the_rows = [(w, t) for w, t in added_pairs if w == "the"]
        rare_rows = [(w, t) for w, t in added_pairs if w == "rareword"]
        self.assertEqual(len(rare_rows), 5)
        self.assertTrue(all(t == 0 for _, t in the_rows))
        self.assertGreater(len(the_rows), 0)
        self.assertLess(len(the_rows), 30)

    def test_filter_bounds_are_validated(self):
        for kwargs in (
            {"share": float("nan")},
            {"share": 1.0, "min_dominance": -0.1},
            {"share": 1.0, "min_dominance": 1.1},
            {"share": 1.0, "min_dominance": float("nan")},
            {"share": 1.0, "max_freq": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                add_word_rows(["hello"], [0], min_chars=3, seed=0, **kwargs)


if __name__ == "__main__":
    unittest.main()
