"""Offline checks for the label-noise audit: no fastText, no models, no corpus."""

import json
import csv
import tempfile
import unittest
from pathlib import Path

from tools.audit_label_noise import (
    AGREE,
    DISAGREE_AMBIGUOUS,
    DISAGREE_SUPPORTED,
    DISAGREE_UNSUPPORTED,
    UNCERTAIN,
    Sample,
    StratifiedReservoir,
    audit,
    check_teacher_labels,
    classify,
    invert_mapping,
    iter_corpus,
    load_languages,
    load_mapping,
    main,
    marginalise,
    parse_ambiguous_pairs,
    stable_digest,
    summarise,
    write_disagreements,
)

ROOT = Path(__file__).resolve().parents[1]


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.languages = load_languages(ROOT / "data/languages.json")
        self.mapping = load_mapping(ROOT / "data/glotlid_labels.json", self.languages)

    def test_mapping_covers_the_188_label_set(self):
        languages = load_languages(ROOT / "data/languages-188.json")
        mapping = load_mapping(ROOT / "data/glotlid_labels.json", languages)
        document = json.loads((ROOT / "data/glotlid_labels.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(mapping), sorted(set(languages) - {"acm", "ajp", "apc", "awa", "ak"}))
        self.assertFalse(set(document["labels"]) - set(languages))
        self.assertEqual(
            set(document.get("unreachable_labels", {})),
            {"acm", "ajp", "apc", "awa", "ak"},
        )
        self.assertFalse(set(document["unreachable_labels"]) & set(document["labels"]))

    def test_mapping_covers_exactly_the_supported_languages(self):
        self.assertEqual(list(self.mapping), self.languages)
        self.assertEqual(len(self.mapping), 100)

    def test_no_teacher_label_is_shared_between_codes(self):
        inverse = invert_mapping(self.mapping)
        self.assertEqual(len(inverse), sum(len(labels) for labels in self.mapping.values()))

    def test_chinese_maps_to_mandarin_and_bopomofo(self):
        self.assertEqual(set(self.mapping["zh"]), {"cmn_Hani", "zho_Bopo"})

    def test_one_code_can_hold_several_labels(self):
        self.assertIn("bos_Latn", self.mapping["bs"])
        self.assertIn("hrv_Latn", self.mapping["hr"])

    def test_macrolanguages_include_their_varieties(self):
        # Oromo and Armenian are macrolanguages in our label set; GlotLID
        # splits both, and a missing variety reads as corpus noise.
        self.assertEqual(set(self.mapping["om"]), {"gaz_Latn", "hae_Latn"})
        self.assertEqual(set(self.mapping["hy"]), {"hye_Armn", "hyw_Armn"})


class MarginaliseTests(unittest.TestCase):
    def test_variants_are_summed_into_one_code(self):
        inverse = {"zho_Hans": "zh", "zho_Hant": "zh", "eng_Latn": "en"}
        scores = marginalise(["zho_Hans", "zho_Hant", "eng_Latn"], [0.5, 0.45, 0.05], inverse)
        self.assertAlmostEqual(scores["zh"], 0.95)
        self.assertAlmostEqual(scores["en"], 0.05)

    def test_unmapped_labels_are_ignored(self):
        inverse = {"eng_Latn": "en"}
        scores = marginalise(["nno_Latn", "eng_Latn"], [0.9, 0.1], inverse)
        self.assertEqual(scores, {"en": 0.1})


class ClassifyTests(unittest.TestCase):
    inverse = {"deu_Latn": "de", "eng_Latn": "en", "sun_Latn": "su", "nob_Latn": "nb"}

    def test_confident_agreement(self):
        verdict = classify("de", ["deu_Latn", "eng_Latn"], [0.95, 0.04], self.inverse)
        self.assertEqual(verdict.bucket, AGREE)
        self.assertEqual(verdict.code, "de")

    def test_confident_other_supported_language(self):
        verdict = classify("su", ["eng_Latn", "sun_Latn"], [0.97, 0.01], self.inverse)
        self.assertEqual(verdict.bucket, DISAGREE_SUPPORTED)
        self.assertEqual(verdict.code, "en")

    def test_confident_language_outside_our_set(self):
        verdict = classify("nb", ["nno_Latn", "nob_Latn"], [0.96, 0.02], self.inverse)
        self.assertEqual(verdict.bucket, DISAGREE_UNSUPPORTED)
        self.assertIsNone(verdict.code)

    def test_weak_preference_is_not_evidence(self):
        verdict = classify("nb", ["nno_Latn", "nob_Latn"], [0.5, 0.4], self.inverse)
        self.assertEqual(verdict.bucket, UNCERTAIN)

    def test_empty_teacher_output_is_uncertain(self):
        verdict = classify("en", [], [], self.inverse)
        self.assertEqual(verdict.bucket, UNCERTAIN)

    def test_threshold_is_respected(self):
        weak = classify("de", ["deu_Latn"], [0.8], self.inverse, threshold=0.9)
        strong = classify("de", ["deu_Latn"], [0.8], self.inverse, threshold=0.5)
        self.assertEqual(weak.bucket, UNCERTAIN)
        self.assertEqual(strong.bucket, AGREE)

    def test_declared_ambiguous_pair_is_not_label_noise(self):
        inverse = {"msa_Latn": "ms", "ind_Latn": "id"}
        verdict = classify(
            "ms",
            ["ind_Latn", "msa_Latn"],
            [0.97, 0.02],
            inverse,
            ambiguous={frozenset({"ms", "id"})},
        )
        self.assertEqual(verdict.bucket, DISAGREE_AMBIGUOUS)

    def test_ambiguous_pair_matches_either_direction(self):
        inverse = {"msa_Latn": "ms", "ind_Latn": "id"}
        verdict = classify(
            "id",
            ["msa_Latn", "ind_Latn"],
            [0.96, 0.03],
            inverse,
            ambiguous={frozenset({"ms", "id"})},
        )
        self.assertEqual(verdict.bucket, DISAGREE_AMBIGUOUS)

    def test_undeclared_pair_stays_supported_disagreement(self):
        inverse = {"msa_Latn": "ms", "ind_Latn": "id"}
        verdict = classify("ms", ["ind_Latn"], [0.97], inverse)
        self.assertEqual(verdict.bucket, DISAGREE_SUPPORTED)


class AmbiguousPairTests(unittest.TestCase):
    languages = ["ms", "id", "bs", "hr"]

    def test_parses_unordered_pairs(self):
        pairs = parse_ambiguous_pairs("ms:id, bs:hr", self.languages)
        self.assertEqual(pairs, {frozenset({"ms", "id"}), frozenset({"bs", "hr"})})

    def test_empty_value_is_allowed(self):
        self.assertEqual(parse_ambiguous_pairs("", self.languages), set())

    def test_rejects_malformed_pairs(self):
        for value in ("ms", "ms:ms", "ms:id:hr"):
            with self.assertRaises(ValueError):
                parse_ambiguous_pairs(value, self.languages)

    def test_rejects_unknown_codes(self):
        with self.assertRaises(ValueError):
            parse_ambiguous_pairs("ms:xx", self.languages)


class ReservoirTests(unittest.TestCase):
    def test_keeps_the_smallest_digests_deterministically(self):
        texts = [f"text {index}" for index in range(200)]
        expected = sorted(texts, key=stable_digest)[:7]
        first = StratifiedReservoir(7)
        second = StratifiedReservoir(7)
        for text in texts:
            first.add("en", text)
            second.add("en", text)
        self.assertEqual([s.text for s in first.samples()], expected)
        self.assertEqual([s.text for s in first.samples()], [s.text for s in second.samples()])

    def test_separates_languages(self):
        reservoir = StratifiedReservoir(2)
        for index in range(10):
            reservoir.add("en", f"english {index}")
            reservoir.add("de", f"deutsch {index}")
        languages = {sample.language for sample in reservoir.samples()}
        self.assertEqual(languages, {"en", "de"})
        self.assertEqual(len(reservoir.samples()), 4)

    def test_rejects_zero(self):
        with self.assertRaises(ValueError):
            StratifiedReservoir(0)


class AuditTests(unittest.TestCase):
    teacher_output = {
        "Hallo Welt": (["deu_Latn", "eng_Latn"], [0.95, 0.03]),
        "hello world": (["eng_Latn", "sun_Latn"], [0.97, 0.01]),
        "Hei paa deg": (["nno_Latn", "nob_Latn"], [0.96, 0.02]),
        "mhm": (["nob_Latn", "nno_Latn"], [0.40, 0.35]),
    }

    def score(self, text):
        return self.teacher_output[text]

    def samples(self):
        return [
            Sample("de", "Hallo Welt", stable_digest("Hallo Welt")),
            Sample("su", "hello world", stable_digest("hello world")),
            Sample("nb", "Hei paa deg", stable_digest("Hei paa deg")),
            Sample("nb", "mhm", stable_digest("mhm")),
        ]

    def test_counts_every_bucket(self):
        result = audit(
            self.samples(),
            self.score,
            {"deu_Latn": "de", "eng_Latn": "en", "sun_Latn": "su", "nob_Latn": "nb"},
            threshold=0.9,
        )
        totals = summarise(result.per_language)
        self.assertEqual(totals["de"]["agree"], 1)
        self.assertEqual(totals["su"]["disagree_supported"], 1)
        self.assertEqual(totals["nb"]["disagree_unsupported"], 1)
        self.assertEqual(totals["nb"]["uncertain"], 1)
        self.assertEqual(len(result.disagreements), 2)
        self.assertEqual(result.confusions[("su", "en", DISAGREE_SUPPORTED)], 1)
        self.assertEqual(result.confusions[("nb", "nno_Latn", DISAGREE_UNSUPPORTED)], 1)
        self.assertEqual(result.by_length["<=20"]["rows"], 4)

    def test_our_model_flags_agreement_with_the_teacher(self):
        result = audit(
            self.samples(),
            self.score,
            {"deu_Latn": "de", "eng_Latn": "en", "sun_Latn": "su", "nob_Latn": "nb"},
            threshold=0.9,
            our_model=lambda text: ("en", 0.9),
        )
        totals = summarise(result.per_language)
        self.assertEqual(totals["su"]["our_disagrees_with_label"], 1)
        self.assertEqual(totals["su"]["both_disagree_with_label"], 1)


class TeacherLabelTests(unittest.TestCase):
    mapping = {"de": ("deu_Latn",), "zh": ("cmn_Hani", "zho_Bopo")}

    def test_missing_labels_fail_loudly(self):
        with self.assertRaises(ValueError):
            check_teacher_labels(self.mapping, ["deu_Latn"], allow_unknown=False)

    def test_unknown_labels_can_be_allowed(self):
        unknown = check_teacher_labels(self.mapping, ["deu_Latn"], allow_unknown=True)
        self.assertEqual(unknown, ["cmn_Hani", "zho_Bopo"])


class CorpusTests(unittest.TestCase):
    def test_skips_languages_outside_the_supported_set(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            path.write_text(
                "text,language\nhello,en\nhei,nn\n123,en\n",
                encoding="utf-8",
            )
            rows, skipped = iter_corpus([path], {"en"})
            self.assertEqual(list(rows), [{"language": "en", "text": "hello"}])
            self.assertEqual(skipped["nn"], 1)
            self.assertEqual(skipped["<no letters>"], 1)

    def test_rejects_csv_without_required_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            path.write_text("text\nhello\n", encoding="utf-8")
            rows, _ = iter_corpus([path], {"en"})
            with self.assertRaises(ValueError):
                list(rows)


class DisagreementWriteTests(unittest.TestCase):
    def test_caps_and_orders_by_confidence(self):
        rows = [
            {
                "language": "su",
                "bucket": DISAGREE_SUPPORTED,
                "teacher_label": "eng_Latn",
                "teacher_probability": 0.91,
                "teacher_code": "en",
                "teacher_mass": 0.91,
                "our_label": "",
                "our_confidence": "",
                "text": "a",
            },
            {
                "language": "su",
                "bucket": DISAGREE_SUPPORTED,
                "teacher_label": "eng_Latn",
                "teacher_probability": 0.99,
                "teacher_code": "en",
                "teacher_mass": 0.99,
                "our_label": "",
                "our_confidence": "",
                "text": "b",
            },
            {
                "language": "nb",
                "bucket": DISAGREE_UNSUPPORTED,
                "teacher_label": "nno_Latn",
                "teacher_probability": 0.95,
                "teacher_code": "",
                "teacher_mass": 0.0,
                "our_label": "",
                "our_confidence": "",
                "text": "c",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disagreements.csv"
            written = write_disagreements(path, rows, limit=2)
            self.assertEqual(written, 2)
            with path.open(encoding="utf-8") as stream:
                parsed = list(csv.DictReader(stream))
            self.assertEqual(len(parsed), 2)
            # Grouped by language, then highest teacher probability first.
            self.assertEqual([row["text"] for row in parsed], ["c", "b"])


class ReportShapeTests(unittest.TestCase):
    def test_summary_rates_are_populated(self):
        report = summarise({"de": __import__("collections").Counter({"rows": 4, AGREE: 3, DISAGREE_SUPPORTED: 1})})
        self.assertEqual(report["de"]["rows"], 4)
        self.assertAlmostEqual(report["de"]["agree_rate"], 0.75)
        self.assertAlmostEqual(report["de"]["suspicious_rate"], 0.25)


class MainTests(unittest.TestCase):
    """End-to-end CLI plumbing with a stubbed teacher (no fastText needed)."""

    def test_writes_report_and_skips_unsupported_languages(self):
        from unittest.mock import patch

        mapping = load_mapping(ROOT / "data/glotlid_labels.json", load_languages())
        teacher_labels = sorted({label for labels in mapping.values() for label in labels})
        outputs = {
            "hello world": (["eng_Latn", "sun_Latn"], [0.97, 0.01]),
            "Hallo Welt": (["deu_Latn", "eng_Latn"], [0.95, 0.03]),
        }

        def fake_teacher(text):
            return outputs.get(text, (["eng_Latn"], [0.99]))

        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "train.csv"
            corpus.write_text(
                "text,language\nhello world,su\nHallo Welt,de\nhei,nn\n123,en\n",
                encoding="utf-8",
            )
            out = Path(directory) / "report"
            with patch("tools.audit_label_noise.load_teacher", return_value=(fake_teacher, teacher_labels)):
                status = main(
                    [
                        "--csv",
                        str(corpus),
                        "--teacher",
                        str(Path(directory) / "fake.bin"),
                        "--out",
                        str(out),
                        "--per-language",
                        "5",
                    ]
                )
            self.assertEqual(status, 0)
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["totals"]["rows"], 2)
            self.assertEqual(report["sampling"]["skipped_language"]["nn"], 1)
            self.assertEqual(report["totals"][DISAGREE_SUPPORTED], 1)
            self.assertTrue((out / "disagreements.csv").exists())


if __name__ == "__main__":
    unittest.main()
