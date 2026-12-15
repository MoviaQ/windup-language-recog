"""Offline tests for prepare_multidomain_data.py (no network)."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import prepare_multidomain_data as prep
from dataset_utils import text_key

LABELS = sorted(json.loads((Path(__file__).resolve().parents[1] / "data/languages.json").read_text()))

FLORES_LINE = (
    "On Monday, scientists from the Stanford University School of Medicine announced "
    "the invention of a new diagnostic tool that can sort cells by type."
)


def make_flores(directory: Path, lines: list[str], files: int = 3) -> Path:
    for split in ("dev", "devtest"):
        (directory / split).mkdir(parents=True)
        for index in range(files):
            content = lines if index == 0 else [f"filler sentence number {index} in {split}"]
            (directory / split / f"x{index}_Latn.{split}").write_text("\n".join(content) + "\n", encoding="utf-8")
    return directory


JA_LINE = "東京の研究者たちは月曜日に、細胞を種類ごとに分類できる新しい診断ツールの発明を発表しました。"


class ScriptFilterTest(unittest.TestCase):
    def test_expected_scripts_pass(self):
        self.assertIsNone(prep.script_check("Ово је реченица на српском.", "sr"))
        self.assertIsNone(prep.script_check("Ovo je rečenica na srpskom.", "sr"))
        self.assertIsNone(prep.script_check("Bu oʻzbekcha gap.", "uz"))
        self.assertIsNone(prep.script_check("Бу ўзбекча гап.", "uz"))
        self.assertIsNone(prep.script_check("Ez dixwazim biçim malê.", "ku"))
        self.assertIsNone(prep.script_check("ئەمە ڕستەیەکی کوردییە.", "ku"))
        self.assertIsNone(prep.script_check("這是繁體中文。", "zh"))
        self.assertIsNone(prep.script_check("这是简体中文。", "zh"))
        self.assertIsNone(prep.script_check("これは日本語の文です。", "ja"))
        self.assertIsNone(prep.script_check("यह हिन्दी वाक्य है।", "hi"))

    def test_wrong_script_dropped(self):
        self.assertEqual(prep.script_check("This is plain English text.", "ru"), "script")
        self.assertEqual(prep.script_check("Ово је реченица.", "hr"), "script")  # hr is Latin only
        self.assertEqual(prep.script_check("Это русский текст.", "bs"), "script")
        self.assertEqual(prep.script_check("这是中文。", "ja"), "script")  # no kana
        self.assertEqual(prep.script_check("12345 !!!", "en"), "no_letters")

    def test_half_threshold(self):
        # 6 Cyrillic letters vs 4 Latin letters: passes for ru, fails for en.
        self.assertIsNone(prep.script_check("привет abcd", "ru"))
        self.assertEqual(prep.script_check("привет abcd", "en"), "script")

    def test_every_label_has_a_known_script(self):
        for label in LABELS + list(prep.NEGATIVE_LABELS):
            for name in prep.expected_scripts(label):
                self.assertIn(name, prep.SCRIPT_RE)


class LabelMappingTest(unittest.TestCase):
    def test_owner_decisions(self):
        self.assertEqual(prep.resolve_label("ckb", LABELS)[0], "ku")
        self.assertEqual(prep.resolve_label("ckb_Arab", LABELS)[0], "ku")
        self.assertEqual(prep.resolve_label("kmr_Latn", LABELS)[0], "ku")
        self.assertEqual(prep.resolve_label("fil", LABELS)[0], "tl")
        self.assertEqual(prep.resolve_label("srp_Latn", LABELS)[0], "sr")
        self.assertEqual(prep.resolve_label("uzn_Cyrl", LABELS)[0], "uz")
        self.assertEqual(prep.resolve_label("cmn_Hant", LABELS)[0], "zh")
        self.assertEqual(prep.resolve_label("no", LABELS)[0], "nb")
        for raw in ("bs", "hr", "sr"):
            self.assertEqual(prep.resolve_label(raw, LABELS)[0], raw)

    def test_dropped_and_negative(self):
        for raw in ("azb", "azb_Arab", "sh", "yue"):
            label, reason = prep.resolve_label(raw, LABELS)
            self.assertIsNone(label)
            self.assertTrue(reason)
        self.assertEqual(prep.resolve_label("nno", LABELS)[0], "nn")
        self.assertNotIn("nn", LABELS)  # negatives never become a training label
        self.assertIsNone(prep.resolve_label("xyz", LABELS)[0])

    def test_yue_is_a_label_when_the_set_has_it(self):
        # yue was dropped while Cantonese fed zh; in the 188 set it is its own label.
        self.assertEqual(prep.resolve_label("yue", LABELS + ["yue"])[0], "yue")
        self.assertIsNone(prep.resolve_label("yue", LABELS)[0])
        self.assertIsNone(prep.resolve_label("lzh", LABELS + ["yue"])[0])

    def test_source_tables_only_use_known_labels(self):
        known = set(LABELS) | set(prep.NEGATIVE_LABELS)
        for table in (prep.OPENLID_FILES, prep.TATOEBA_CODES, prep.MADLAD_CODES, prep.WIKI_CODES, prep.FINEWEB2_SLICES):
            self.assertLessEqual(set(table), known)
        self.assertEqual(set(prep.OPENLID_FILES), set(LABELS))
        self.assertNotIn("sh", sum(prep.WIKI_CODES.values(), []))
        self.assertFalse(set(prep.OPENLID_ALLOWED_TAGS) & set(prep.OPENLID_EXCLUDED_TAGS))
        for tag in (
            "xlsum",
            "leipzig",
            "leipzigwiki",
            "til",
            "afriqa",
            "lti",
            "tep",
            "madar",
            "wiki",
            "bhojpuri",
            "manipuri",
            "pilar",
            "koumankanmtdyufr",
        ):
            self.assertIn(tag, prep.OPENLID_EXCLUDED_TAGS)
        self.assertIn("mt560", prep.OPENLID_ALLOWED_TAGS)
        # Owner decision 2026-12-06: HKCanCor and Vuk'uzenzele are CC BY 4.0.
        self.assertEqual(prep.OPENLID_ALLOWED_TAGS["hkcancor"][0], "CC BY 4.0")
        self.assertEqual(prep.OPENLID_ALLOWED_TAGS["Vukuzenzele"][0], "CC BY 4.0")


class OrthographicVariantTest(unittest.TestCase):
    def test_dyu_switches_to_the_ivorian_spelling(self):
        self.assertEqual(prep.orthographic_variant("dyu", "Mɔgɔ bɛ so"), "Môgô bè so")
        self.assertIsNone(prep.orthographic_variant("dyu", "plain latin"))
        self.assertIsNone(prep.orthographic_variant("bm", "Mɔgɔ"))


class ContaminationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.flores = make_flores(Path(self.directory.name), [FLORES_LINE, JA_LINE])
        self.index = prep.ShingleIndex(prep.flores_lines(self.flores, expected_per_split=3))

    def tearDown(self):
        self.directory.cleanup()

    def test_positive_control_exact(self):
        self.assertEqual(self.index.check(text_key(FLORES_LINE)), "exact")
        # Case, punctuation and digits do not hide a match.
        self.assertEqual(self.index.check(text_key(FLORES_LINE.upper().replace(",", ""))), "exact")

    def test_partial_overlap_dropped(self):
        variant = FLORES_LINE.replace("by type.", "by type, a spokesperson said.")
        self.assertEqual(self.index.check(text_key(variant)), "shingle")

    def test_unspaced_char_shingles(self):
        variant = JA_LINE.replace("発表しました。", "発表したと報じられた。")
        self.assertEqual(self.index.check(text_key(variant)), "shingle")
        # Below 30 normalized characters only the exact check applies.
        self.assertIsNone(self.index.check(text_key(JA_LINE[:20])))

    def test_unrelated_kept(self):
        self.assertIsNone(self.index.check(text_key("The weather in the mountains was cold and windy all week long.")))
        self.assertIsNone(self.index.check(text_key("Short line")))

    def test_minority_overlap_kept(self):
        # Under half of the 8-word shingles come from FLORES.
        words = FLORES_LINE.split()[:9]
        text = " ".join(
            words + "and then the committee met again on a rainy afternoon to discuss other matters".split()
        )
        self.assertIsNone(self.index.check(text_key(text)))

    def test_refuses_incomplete_flores(self):
        with self.assertRaises(ValueError):
            list(prep.flores_lines(self.flores))  # expects 204 files per split


class CropTest(unittest.TestCase):
    def test_word_crops(self):
        rng = random.Random(1)
        text = " ".join(f"w{i}" for i in range(30))
        for _ in range(200):
            crop = prep.make_crop(text, "en", rng)
            words = crop.split()
            self.assertTrue(4 <= len(words) <= 16)
            self.assertIn(crop, text)

    def test_crop_is_strictly_shorter(self):
        rng = random.Random(2)
        text = "one two three four five"
        for _ in range(50):
            self.assertEqual(len(prep.make_crop(text, "en", rng).split()), 4)
        self.assertIsNone(prep.make_crop("one two three four", "en", rng))

    def test_unspaced_crops(self):
        rng = random.Random(3)
        text = "我们今天在北京召开了一次非常重要的会议讨论了很多关于经济发展和环境保护的问题大家都积极发言" * 2
        for _ in range(200):
            crop = prep.make_crop(text, "zh", rng)
            self.assertTrue(16 <= len(crop) <= 60)
            self.assertIn(crop, text)
        self.assertIsNone(prep.make_crop("太短了的句子", "zh", rng))


class DedupTest(unittest.TestCase):
    def test_cross_label_rule(self):
        a, b, c = (prep.key_hash(text_key(t)) for t in ("Dobar dan svima", "Hvala lijepa", "God dag alle"))
        hashes = np.array([a, b, a, c, c], dtype=np.int64)
        owners = np.array([0, 0, 1, 2, 2], dtype=np.int64)  # a: hr+sr, c: twice in one label
        conflicts = prep.cross_label_conflicts(hashes, owners)
        self.assertEqual(conflicts.tolist(), [a])

    def test_keys_ignore_case_accents_digits(self):
        self.assertEqual(prep.key_hash(text_key("Čaj 2024!")), prep.key_hash(text_key("caj")))

    def test_near_signatures(self):
        base = "the quarterly report of the regional council was published today in full"
        other = base + " with an appendix"
        self.assertTrue(set(prep.near_signatures(text_key(base))) & set(prep.near_signatures(text_key(other))))
        self.assertEqual(prep.near_signatures("short key"), ())

    def test_allocate_redistributes(self):
        mix = {"web": 0.4, "wiki": 0.3, "short": 0.15, "other": 0.15}
        alloc = prep.allocate(mix, {"web": 1000, "wiki": 1000, "short": 10, "other": 1000}, 100)
        self.assertEqual(sum(alloc.values()), 100)
        self.assertEqual(alloc["short"], 10)
        alloc = prep.allocate(mix, {"web": 5, "wiki": 0, "short": 0, "other": 0}, 100)
        self.assertEqual(alloc["web"], 5)


class FilterTest(unittest.TestCase):
    def setUp(self):
        self.check = prep.Filter(min_chars=10, max_chars=300, min_words=3)

    def test_normalization_and_reasons(self):
        text, key = self.check("  Café au   lait est bon.  ", "fr", need_words=True)
        self.assertEqual(text, "Café au lait est bon.")
        self.assertEqual(self.check("short", "en", False), "too_short")
        self.assertEqual(self.check("see https://example.com for more", "en", False), "url_or_email")
        self.assertEqual(self.check("12345 67890 12345 a", "en", False), "too_few_letters")
        self.assertEqual(self.check("Heading only", "en", need_words=True), "too_few_words")

    def test_markup_and_uncleanable_rows(self):
        # Rows observed in the first data/prepared_v2 build.
        self.assertEqual(self.check("| population_total = 1200", "yo", False), "markup")
        self.assertEqual(self.check("{{Infobox settlement | name = Graz}}", "en", False), "markup")
        self.assertEqual(self.check('<span class="audioIcon">Kraków</span> miasto', "pl", False), "markup")
        self.assertEqual(self.check("Jd5 Je5 Kf3 Kg4", "sk", False), "no_letters_after_cleanup")
        # Ordinary prose with "=" or angle-quoted titles is kept.
        self.assertIsInstance(self.check("Dado que w = 1, se sale del bucle.", "es", False), tuple)
        self.assertIsInstance(self.check("Film <Rewind> ma premierę jutro wieczorem", "pl", False), tuple)

    def test_segments(self):
        parts = prep.split_segments("Prva rečenica. Druga rečenica! 第一句。第二句。", 300)
        self.assertEqual(parts, ["Prva rečenica.", "Druga rečenica!", "第一句。", "第二句。"])
        long = " ".join(["word"] * 200)
        self.assertTrue(all(len(p) <= 300 for p in prep.split_segments(long, 300)))


class OnDiskOutputTest(unittest.TestCase):
    def test_selection_round_trip(self):
        out = {
            "train": [
                ("sentence", "web", "src/a", "Zdanie numer jeden.", -5),
                ("crop", "crop/web", "src/a", "Zdanie", 2**62),
            ],
            "valid": [("sentence", "wiki", "src/b", "Ein Satz mit\u00a0Leerzeichen.", 7)],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sel" / "pl.tsv"
            prep.write_selection(path, out)
            self.assertEqual(dict(prep.read_selection(path)), out)
            path.write_text("train\tsentence\tweb\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                prep.read_selection(path)

    def test_shuffled_writer_is_seeded_permutation(self):
        rows = [(f"l{i % 3}", "sentence", "web", f"s{i}", f"text {i}") for i in range(5000)]

        def build(directory: Path, seed: str) -> list[str]:
            writer = prep.ShuffledWriter(directory / "shuffle", seed)
            for row in rows:
                writer.add(*row)
            self.assertEqual(writer.finish(directory / "out.csv", directory / "out.tsv"), len(rows))
            self.assertEqual(list((directory / "shuffle").iterdir()), [])
            data = (directory / "out.csv").read_text(encoding="utf-8").splitlines()
            side = (directory / "out.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(data[0], "text,language")
            self.assertEqual(side[0], "language\tkind\tdomain\tsource")
            # The sidecar row describes the data row at the same position.
            for line, meta in zip(data[1:], side[1:]):
                text, language = line.rsplit(",", 1)
                index = int(text.split()[1])
                self.assertEqual(language, rows[index][0])
                self.assertEqual(meta.split("\t")[3], rows[index][3])
            return data[1:]

        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
            tempfile.TemporaryDirectory() as third,
        ):
            a = build(Path(first), "0:train")
            b = build(Path(second), "0:train")
            c = build(Path(third), "1:train")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(sorted(a), sorted(f"text {i},l{i % 3}" for i in range(len(rows))))
        self.assertNotEqual(a, [f"text {i},l{i % 3}" for i in range(len(rows))])

    def test_hashed_stream_close_after_failed_request(self):
        original = prep._request
        prep._request = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("giving up"))
        try:
            with self.assertRaises(RuntimeError):
                prep.HashedStream("https://example.invalid/x")
            stream = prep.HashedStream.__new__(prep.HashedStream)
            stream.response = None
            stream.close()  # must not raise AttributeError
        finally:
            prep._request = original


class ResumeTest(unittest.TestCase):
    def run_main(self, raw: Path, *extra: str):
        return prep.main(
            [
                "--raw-dir",
                str(raw),
                "--flores-dir",
                str(raw / "no-flores"),
                "--languages",
                "pl",
                "--skip-public",
                *extra,
            ]
        )

    def test_resume_refuses_without_or_with_different_run(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            with self.assertRaises(SystemExit):
                self.run_main(raw, "--resume")
            # A fresh run stores its options before collecting (it then stops at the missing FLORES).
            with self.assertRaisesRegex(ValueError, "expected 204 FLORES files"):
                self.run_main(raw, "--cap", "100")
            stored = json.loads((raw / "work" / "config.json").read_text())
            self.assertEqual(stored["cap"], 100)
            self.assertNotIn("workers", stored)
            with self.assertRaises(SystemExit):
                self.run_main(raw, "--cap", "200", "--resume")
            # Matching options pass the check; workers may differ.
            with self.assertRaisesRegex(ValueError, "expected 204 FLORES files"):
                self.run_main(raw, "--cap", "100", "--workers", "1", "--resume")


class SourceTagTest(unittest.TestCase):
    def test_tagged_documents_name_their_licence_tag(self):
        document = prep.TaggedDocument(["Zdanie po polsku."], "mt560")
        self.assertEqual(list(document), ["Zdanie po polsku."])
        self.assertEqual(prep.document_source("openlid", document), "openlid:mt560")
        self.assertEqual(prep.document_source("madlad:pl", ["plain document"]), "madlad:pl")


class RangeFileRetryTests(unittest.TestCase):
    """A stalled HTTP range read must be retried, not kill the corpus build."""

    class Response:
        def __init__(self, data: bytes):
            self.data = data

        def read(self):
            return self.data

        def geturl(self):
            return "https://example.invalid/file"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def test_timeout_is_retried(self):
        calls = []

        def request(url, start=0, end=None, timeout=180):
            calls.append((start, end))
            if len(calls) == 1:
                raise TimeoutError("read timed out")
            return self.Response(b"abcd")

        source = prep.RangeFile("https://example.invalid/file", 4)
        buffer = bytearray(4)
        with mock.patch.object(prep, "_request", request), mock.patch.object(prep.time, "sleep", lambda _seconds: None):
            self.assertEqual(source.readinto(buffer), 4)
        self.assertEqual(bytes(buffer), b"abcd")
        self.assertEqual(len(calls), 2)

    def test_persistent_timeout_fails_the_range(self):
        def request(url, start=0, end=None, timeout=180):
            raise TimeoutError("read timed out")

        source = prep.RangeFile("https://example.invalid/file", 4)
        with mock.patch.object(prep, "_request", request), mock.patch.object(prep.time, "sleep", lambda _seconds: None):
            with self.assertRaisesRegex(RuntimeError, "range read failed"):
                source.readinto(bytearray(4))


if __name__ == "__main__":
    unittest.main()


class _NoMatch:
    """Stands in for the FLORES / held-out shingle indexes."""

    def check(self, key: str) -> str:
        return "none"


class SmallPoolSelectionTest(unittest.TestCase):
    """A pool smaller than the target must still yield training rows."""

    def setUp(self):
        self.saved = dict(prep.CONTEXT)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "cand").mkdir()
        (self.root / "sel").mkdir()
        self.rows = [f"short\ttatoeba:xyz\tnieduża próbka zdania numer {i}" for i in range(9)]
        (self.root / "cand" / "zz.tsv").write_text("\n".join(self.rows) + "\n", encoding="utf-8")
        prep.CONTEXT.update(
            cap=100,
            valid=50,
            negatives_cap=0,
            crop_share=0.15,
            seed=42,
            mix={"web": 0.5, "wiki": 0.3, "short": 0.12, "other": 0.08},
            min_chars=2,
            max_chars=2000,
            min_words=1,
            scripts={},
            conflicts=np.array([], dtype=np.int64),
            work=self.root,
            flores=_NoMatch(),
            heldout=_NoMatch(),
        )

    def tearDown(self):
        prep.CONTEXT.clear()
        prep.CONTEXT.update(self.saved)
        self.tmp.cleanup()

    def test_validation_does_not_consume_the_pool(self):
        prep.select_language("zz")
        selected = prep.read_selection(self.root / "sel" / "zz.tsv")
        self.assertGreater(len(selected["train"]), 0)
        self.assertGreaterEqual(len(selected["valid"]), 1)
        self.assertEqual(len(selected["train"]) + len(selected["valid"]), 9)


class OpenLidCatalogTest(unittest.TestCase):
    """The OpenLID file list comes from one tree listing, not per-path queries."""

    def setUp(self):
        self.saved = prep._OPENLID_CATALOG
        prep._OPENLID_CATALOG = None

    def tearDown(self):
        prep._OPENLID_CATALOG = self.saved

    def test_listing_is_fetched_once_and_indexed_by_path(self):
        entries = [
            {"type": "file", "path": "data/tpi_Latn.parquet", "size": 10, "lfs": {"oid": "a"}},
            {"type": "directory", "path": "data/nested"},
        ]
        with mock.patch.object(prep, "hf_tree", return_value=entries) as tree:
            first = prep.openlid_catalog()
            second = prep.openlid_catalog()
        self.assertEqual(tree.call_count, 1)
        self.assertEqual(sorted(first), ["data/tpi_Latn.parquet"])
        self.assertIs(first, second)

    def test_empty_listing_raises_instead_of_dropping_everything(self):
        with mock.patch.object(prep, "hf_tree", return_value=[]):
            with self.assertRaises(RuntimeError):
                prep.openlid_catalog()


class OpenLidPathTest(unittest.TestCase):
    """The map stores repository paths; the 100-label table stores stems."""

    def test_both_forms_resolve_to_the_same_catalog_path(self):
        self.assertEqual(prep.openlid_path("taq_Latn"), "data/taq_Latn.parquet")
        self.assertEqual(prep.openlid_path("data/taq_Latn.parquet"), "data/taq_Latn.parquet")
        self.assertEqual(prep.openlid_path("taq_Latn.parquet"), "data/taq_Latn.parquet")
