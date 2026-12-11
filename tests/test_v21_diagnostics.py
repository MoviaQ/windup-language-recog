"""Red TDD tests for the small v21 acceptance diagnostics (stdlib only)."""
import unittest


class V21DiagnosticsTests(unittest.TestCase):
    def test_threshold_resolution_priority(self):
        from diagnostics.v21_diagnostics import resolve_effective_threshold
        cal = {
            "min_confidence": 0.9,
            "min_confidence_by_language": {"en": 0.7},
            "min_confidence_by_language_and_length": {"en": {"short": 0.5}},
        }
        v, s = resolve_effective_threshold(cal, "en", "short")
        self.assertEqual((v, s), (0.5, "language+length"))
        v, s = resolve_effective_threshold(cal, "en", "long")
        self.assertEqual((v, s), (0.7, "language"))
        v, s = resolve_effective_threshold(cal, "pl", "short")
        self.assertEqual((v, s), (0.9, "global"))
        v, s = resolve_effective_threshold({}, "pl", "short")
        self.assertEqual((v, s), (None, "none"))

    def test_all_blocks_recorded_not_just_first(self):
        from diagnostics.v21_diagnostics import diagnose_from_details
        cal = {"min_confidence": 0.9, "min_margin_by_length": {"short": 0.5}}
        d = diagnose_from_details(
            best="en", confidence=0.1, margin=0.1, length_group="short",
            calibration=cal, agreement=False, ambiguous=True, lexical_conflict=True,
        )
        self.assertTrue(d["blocked_any"])
        # Every unmet condition must be visible, not only the code order winner.
        self.assertTrue(all(d["blocks"][k] for k in (
            "lexical_ambiguous", "lexical_conflict", "disagreement",
            "margin_floor", "confidence")))
        self.assertEqual(d["primary_block"], "lexical_ambiguous")
        ok = diagnose_from_details(
            best="en", confidence=0.99, margin=0.9, length_group="short",
            calibration=cal, agreement=True, ambiguous=False, lexical_conflict=False,
        )
        self.assertFalse(ok["blocked_any"])
        self.assertIsNone(ok["primary_block"])

    def test_summary_counts(self):
        from diagnostics.v21_diagnostics import summarize_records
        recs = [
            {"true_language": "en", "predicted": "en", "best": "en",
             "length_bucket": "3-5", "code_group": "short"},
            {"true_language": "en", "predicted": "und", "best": "en",
             "length_bucket": "6-10", "code_group": "long"},
            {"true_language": "pl", "predicted": "en", "best": "en",
             "length_bucket": "3-5", "code_group": "short"},
        ]
        s = summarize_records(recs)
        self.assertEqual((s["n"], s["answered"], s["correct"], s["wrong"], s["withheld"]), (3, 2, 1, 1, 1))
        self.assertAlmostEqual(s["coverage"], 2 / 3)
        self.assertAlmostEqual(s["accepted_accuracy"], 1 / 2)
        self.assertAlmostEqual(s["correct_answer_rate"], 1 / 3)
        self.assertEqual(s["per_language"]["en"]["n"], 2)
        self.assertEqual(s["per_length_bucket"]["3-5"]["n"], 2)

    def test_collector_matches_predict_details(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        from language_detector import LanguageDetector
        from diagnostics.v21_diagnostics import collect_records
        from pathlib import Path
        det = LanguageDetector(Path(__file__).resolve().parents[1] / "model.pt")
        rows = [{"text": "Proszę o pomoc z dostępem do konta.", "language": "pl"}]
        from diagnostics.v21_diagnostics import EVIDENCE_LOCAL_DEMO
        recs = collect_records(det, rows, evidence_class=EVIDENCE_LOCAL_DEMO)
        det2 = det.predict_details(rows[0]["text"])
        self.assertEqual(recs[0]["predicted"], det2["language"])
        self.assertEqual(recs[0]["best"], det2["best_language"])
        self.assertEqual(recs[0]["blocked_any"], det2["uncertain"])
        # Length group must be the plain code string ('short'/'long'), not the
        # (group, word) tuple from evidence_profile.
        self.assertIn(recs[0].get("code_group"), ("short", "long"))


class ReviewFixTests(unittest.TestCase):
    """Review fixes: explicit filter/dedup, no text in records, ablations, pairs."""

    def test_word_count_is_split_based_assumption(self):
        from diagnostics.v21_diagnostics import count_words
        # Documented assumption until the original export counting is known:
        # str.split on the RAW text (punctuation stays attached to tokens).
        self.assertEqual(count_words("  hello,   world  "), 2)
        self.assertEqual(count_words(""), 0)
        self.assertEqual(count_words(None), 0)

    def test_min_words_filter_reports_dropped(self):
        from diagnostics.v21_diagnostics import filter_min_words
        rows = [
            {"text": "one two three", "language": "en"},
            {"text": "hi there", "language": "en"},
            {"text": "a b c d", "language": "pl"},
        ]
        kept, dropped = filter_min_words(rows, min_words=3)
        self.assertEqual([r["text"] for r in kept], ["one two three", "a b c d"])
        self.assertEqual(len(dropped), 1)
        self.assertEqual(kept[0]["word_count"], 3)

    def test_dedup_by_normalized_key_keeps_first(self):
        from diagnostics.v21_diagnostics import deduplicate_rows
        rows = [
            {"text": "Hello world", "language": "en", "row_id": 0},
            {"text": "hello  WORLD", "language": "en", "row_id": 1},
            {"text": "Cześć świecie", "language": "pl", "row_id": 2},
        ]
        unique, dupes = deduplicate_rows(rows)
        self.assertEqual([r["row_id"] for r in unique], [0, 2])
        self.assertEqual([d["row_id"] for d in dupes], [1])

    def test_records_carry_source_ids_hashes_no_text_by_default(self):
        from diagnostics.v21_diagnostics import collect_records, EVIDENCE_LOCAL_DEMO
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        from language_detector import LanguageDetector
        from pathlib import Path
        det = LanguageDetector(Path(__file__).resolve().parents[1] / "model.pt")
        rows = [{"text": "Proszę o pomoc z dostępem do konta.", "language": "pl"}]
        rec = collect_records(det, rows, source="local-demo",
                              evidence_class=EVIDENCE_LOCAL_DEMO)[0]
        self.assertEqual(rec["source"], "local-demo")
        self.assertEqual(rec["row_id"], 0)
        self.assertNotIn("text", rec)
        # Privacy: NO normalized text_key may be persisted; only its hash.
        self.assertNotIn("text_key", rec)
        self.assertEqual(len(rec["text_sha256"]), 64)
        self.assertEqual(len(rec["normalized_key_sha256"]), 64)
        # No raw or normalized content anywhere in the persisted values.
        blob = " ".join(str(v) for k, v in rec.items() if k != "error")
        self.assertNotIn("Proszę", blob)
        self.assertNotIn("prosze", blob.lower().replace("ę", "e"))
        # evidence_class names the EVIDENCE SOURCE, not the code_group.
        self.assertEqual(rec["evidence_class"], EVIDENCE_LOCAL_DEMO)
        self.assertIn(rec["code_group"], ("short", "long"))
        rec2 = collect_records(det, rows, evidence_class=EVIDENCE_LOCAL_DEMO,
                               include_text=True)[0]
        self.assertIn("text", rec2)

    def test_ablation_disables_single_gate(self):
        from diagnostics.v21_diagnostics import apply_ablation, variant_records, summarize_records
        base = [
            {"true_language": "en", "predicted": "und", "best": "en",
             "length_bucket": "6-10",
             "blocks": {"lexical_ambiguous": False, "lexical_conflict": False,
                        "disagreement": False, "margin_floor": True, "confidence": True}},
            {"true_language": "pl", "predicted": "und", "best": "en",
             "length_bucket": "6-10",
             "blocks": {"lexical_ambiguous": False, "lexical_conflict": False,
                        "disagreement": True, "margin_floor": False, "confidence": False}},
        ]
        # Disabling only confidence: first row still blocked by margin,
        # second row still blocked by disagreement -> both stay "und".
        var = variant_records(base, disabled={"confidence"})
        self.assertEqual([v["predicted"] for v in var], ["und", "und"])
        self.assertEqual([v["predicted_v21"] for v in var], ["und", "und"])
        # Disabling only disagreement: second row answers (wrong: best en vs true pl).
        var2 = variant_records(base, disabled={"disagreement"})
        self.assertEqual(var2[1]["predicted"], "en")
        s = summarize_records(var2)
        self.assertEqual((s["answered"], s["correct"], s["wrong"]), (1, 0, 1))
        self.assertTrue(apply_ablation(base[0]["blocks"], {"margin_floor", "confidence"}))

    def test_block_pair_counts(self):
        from diagnostics.v21_diagnostics import block_pair_counts
        recs = [
            {"blocks": {"a": True, "b": True, "c": False}},
            {"blocks": {"a": True, "b": False, "c": False}},
            {"blocks": {"a": True, "b": True, "c": True}},
        ]
        pairs = block_pair_counts(recs)
        self.assertEqual(pairs[("a", "b")], 2)
        self.assertEqual(pairs[("a", "c")], 1)
        self.assertEqual(pairs[("b", "c")], 1)
        self.assertNotIn(("a", "d"), pairs)


class PrivacyAndCorrectnessTests(unittest.TestCase):
    """Confirmed review problems: text_key leak; dupe prediction copying."""

    def test_record_ids_hash_normalized_key(self):
        import hashlib
        from dataset_utils import text_key
        from diagnostics.v21_diagnostics import _record_ids
        text = "Hello  WORLD"
        ids = _record_ids(text, {"row_id": 7}, 0, "s")
        self.assertNotIn("text_key", ids)
        expected = hashlib.sha256(text_key(text).encode("utf-8")).hexdigest()
        self.assertEqual(ids["normalized_key_sha256"], expected)
        self.assertNotIn(text, " ".join(str(v) for v in ids.values()))

    def test_require_columns_rejects_missing(self):
        from diagnostics.v21_diagnostics import require_columns
        with self.assertRaises(ValueError):
            require_columns(["labels"], ["labels", "text"], "f.csv")
        self.assertEqual(require_columns(["labels", "text"], ["labels", "text"], "f.csv"),
                         ["labels", "text"])

    def test_ensure_usable_rows_rejects_empty(self):
        from diagnostics.v21_diagnostics import ensure_usable_rows
        with self.assertRaises(ValueError):
            ensure_usable_rows([], "f.csv")
        self.assertEqual(ensure_usable_rows([{"a": 1}], "f.csv"), [{"a": 1}])

    def test_load_labeled_rows_validates(self):
        import csv
        import tempfile
        from pathlib import Path
        from diagnostics.v21_diagnostics import load_labeled_rows
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            bad.write_text("labels\nru\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_labeled_rows(bad, lang_col="labels", text_col="text",
                                   source_label="s", name="bad.csv")
            good = Path(tmp) / "good.csv"
            with good.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["labels", "text"])
                writer.writeheader()
                writer.writerow({"labels": "en", "text": "one two three"})
                writer.writerow({"labels": "und", "text": "eins zwei drei"})
                writer.writerow({"labels": "en", "text": "  "})
            rows, info = load_labeled_rows(good, lang_col="labels", text_col="text",
                                           source_label="s", name="good.csv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(info["excluded_und"], 1)
            self.assertEqual(info["excluded_empty"], 1)
            self.assertEqual(rows[0]["row_id"], 0)

    def test_select_firsts_groups_by_hash_not_text(self):
        from diagnostics.v21_diagnostics import select_firsts
        recs = [
            {"row_id": 0, "normalized_key_sha256": "h1", "predicted": "en"},
            {"row_id": 1, "normalized_key_sha256": "h1", "predicted": "pl"},
            {"row_id": 2, "normalized_key_sha256": "", "predicted": "en"},
            {"row_id": 3, "normalized_key_sha256": "", "predicted": "en"},
        ]
        firsts, dupes = select_firsts(recs)
        # Empty hash never dedupes (mirrors deduplicate_rows empty-key rule).
        self.assertEqual([r["row_id"] for r in firsts], [0, 2, 3])
        self.assertEqual([r["row_id"] for r in dupes], [1])

    def test_divergence_error_carries_no_text(self):
        from diagnostics import v21_diagnostics as mod
        det = _DivergingDetector()
        with self.assertRaises(AssertionError) as ctx:
            mod.collect_records(det, [{"text": "Secret content here", "language": "en",
                                       "file": "f", "row_id": 3}],
                                source="s", evidence_class="e")
        self.assertNotIn("Secret", str(ctx.exception))

    def test_relax_confidence_only_touches_en_es_bg(self):
        from diagnostics.build_candidate import relax_confidence, CANDIDATE_LANGS
        cal = {"min_confidence": 0.9,
               "min_confidence_by_language": {"en": 0.7, "pl": 0.6},
               "min_confidence_by_language_and_length": {
                   "en": {"short": 0.5}, "bg": {"long": 0.8}, "pl": {"long": 0.6}},
               "min_margin_by_length": {"short": 0.5}}
        out, changes = relax_confidence(cal, CANDIDATE_LANGS)
        self.assertEqual(cal["min_confidence_by_language"]["en"], 0.7)  # input untouched
        self.assertEqual(out["min_confidence"], 0.9)  # global untouched
        for lang in ("en", "es", "bg"):
            self.assertEqual(out["min_confidence_by_language"][lang], 0.0)
            for group, value in out["min_confidence_by_language_and_length"].get(lang, {}).items():
                self.assertEqual(value, 0.0)
        # No new contextual entries are invented for codes missing there.
        self.assertNotIn("es", out["min_confidence_by_language_and_length"])
        self.assertEqual(out["min_confidence_by_language"]["pl"], 0.6)
        self.assertEqual(out["min_confidence_by_language_and_length"]["pl"], {"long": 0.6})
        self.assertEqual(out["min_margin_by_length"], {"short": 0.5})
        self.assertTrue(changes)


class _DivergingDetector:
    """Stub whose details disagree with the recomputed policy on purpose."""

    calibration = {"min_confidence": 0.99}
    _ambiguous_single_words = set()
    _single_word_language = {}
    model = object()  # no ensemble members -> agreement path uses predict()

    def predict(self, text):
        return "en"

    def predict_details(self, text):
        # Claims certain at confidence 0.5 while the policy floor is 0.99.
        return {"language": "en", "best_language": "en",
                "confidence": 0.5, "margin": 0.9, "uncertain": False,
                "calibrated": True}


if __name__ == "__main__":
    unittest.main()
