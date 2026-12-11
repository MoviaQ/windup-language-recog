"""TDD tests for the single deterministic confidence-fit algorithm (stdlib only)."""
import unittest


def _row(best, group, confidence, true, blocks=None, predicted="und"):
    base = {"lexical_ambiguous": False, "lexical_conflict": False,
            "disagreement": False, "margin_floor": False, "confidence": False}
    if blocks:
        base.update(blocks)
    return {"best": best, "code_group": group, "confidence": confidence,
            "true_language": true, "blocks": dict(base), "predicted": predicted}


class FitCellTests(unittest.TestCase):
    def test_wrong_true_language_outside_target_vetoes(self):
        from diagnostics.fit_confidence import fit_cell
        rows = [
            _row("en", "long", 0.80, "en", {"confidence": True}),
            _row("en", "long", 0.85, "nl", {"confidence": True}),
        ]
        # The only correct row is NOT strictly above the wrong row: no recovery.
        self.assertIsNone(fit_cell(rows, 0.90))
        rows2 = [
            _row("en", "long", 0.75, "en", {"confidence": True}),
            _row("en", "long", 0.80, "en", {"confidence": True}),
            _row("en", "long", 0.70, "pl", {"confidence": True}),
        ]
        self.assertEqual(fit_cell(rows2, 0.90), 0.75)

    def test_tie_with_wrong_row_not_recoverable(self):
        from diagnostics.fit_confidence import fit_cell
        rows = [
            _row("es", "short", 0.80, "es", {"confidence": True}),
            _row("es", "short", 0.90, "es", {"confidence": True}),
            _row("es", "short", 0.80, "nl", {"confidence": True}),
        ]
        # 0.80 correct ties the wrong row; only 0.90 is strictly above.
        self.assertEqual(fit_cell(rows, 0.95), 0.90)

    def test_no_correct_candidates_keeps_threshold(self):
        from diagnostics.fit_confidence import fit_cell
        rows = [_row("bg", "long", 0.50, "ru", {"confidence": True})]
        self.assertIsNone(fit_cell(rows, 0.92))
        self.assertIsNone(fit_cell([], 0.92))

    def test_rows_blocked_by_other_gates_excluded(self):
        from diagnostics.fit_confidence import fit_cell
        rows = [
            # Margin-blocked wrong row at high confidence must NOT veto.
            _row("en", "long", 0.99, "nl", {"margin_floor": True}),
            # Margin-blocked correct row must NOT count as recovery.
            _row("en", "long", 0.99, "en", {"margin_floor": True}),
            _row("en", "long", 0.70, "en", {"confidence": True}),
        ]
        self.assertEqual(fit_cell(rows, 0.90), 0.70)

    def test_accepted_rows_ignored_and_never_tightened(self):
        from diagnostics.fit_confidence import fit_cell
        rows = [
            _row("en", "long", 0.99, "en", {}, predicted="en"),
            _row("en", "long", 0.60, "en", {"confidence": True}),
        ]
        fitted = fit_cell(rows, 0.90)
        self.assertEqual(fitted, 0.60)
        self.assertLess(fitted, 0.90)


class FitThresholdsTests(unittest.TestCase):
    def test_cell_scoping_and_previous_source(self):
        from diagnostics.fit_confidence import fit_thresholds
        cal = {"min_confidence": 0.93,
               "min_confidence_by_language": {"en": 0.70},
               "min_confidence_by_language_and_length": {"en": {"long": 0.80}}}
        records = [
            _row("en", "long", 0.75, "en", {"confidence": True}),
            _row("en", "short", 0.65, "en", {"confidence": True}),
            _row("pl", "long", 0.10, "pl", {"confidence": True}),
        ]
        out = fit_thresholds(records, ("en", "es", "bg"), cal)
        self.assertEqual(out[("en", "long")]["fitted"], 0.75)
        self.assertEqual(out[("en", "long")]["previous"], {"value": 0.80, "source": "language+length"})
        self.assertEqual(out[("en", "short")]["fitted"], 0.65)
        self.assertEqual(out[("en", "short")]["previous"], {"value": 0.70, "source": "language"})
        self.assertNotIn(("pl", "long"), out)
        self.assertNotIn(("es", "long"), out)

    def test_apply_selection_touches_only_listed_cells(self):
        from diagnostics.fit_confidence import apply_selection
        cal = {"min_confidence": 0.93,
               "min_confidence_by_language": {"en": 0.70},
               "min_confidence_by_language_and_length": {"en": {"long": 0.80}}}
        sel = {"cells": {"en|long": {"fitted": 0.75}}}
        new_cal, changes = apply_selection(cal, sel)
        self.assertEqual(cal["min_confidence_by_language_and_length"]["en"]["long"], 0.80)
        self.assertEqual(new_cal["min_confidence_by_language_and_length"]["en"]["long"], 0.75)
        self.assertEqual(new_cal["min_confidence"], 0.93)
        self.assertEqual(new_cal["min_confidence_by_language"], {"en": 0.70})
        self.assertIn("en|long", changes)


if __name__ == "__main__":
    unittest.main()
