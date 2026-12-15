"""tools/augment_commonvoice.py: appends CommonVoice sentences to a corpus."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.augment_commonvoice import CV_DIR, main, sentence_rows  # noqa: E402

HEADER = "sentence_id\tsentence\tsentence_domain\tsource\tis_used\tclips_count\n"


class SentenceRowsTest(unittest.TestCase):
    def test_extracts_only_the_sentence_column(self):
        rows = [
            HEADER.rstrip("\n"),
            "a\tPierwsze zdanie testowe.\t\twiki\t0\t1",
            "b\t\t\t\t0\t0",  # empty sentence is skipped
            "c\tDrugie zdanie testowe.\t\tother\t1\t0",
        ]
        self.assertEqual(sentence_rows(rows), ["Pierwsze zdanie testowe.", "Drugie zdanie testowe."])

    def test_refuses_a_file_without_the_column(self):
        with self.assertRaises(ValueError):
            sentence_rows(["a\tb"])
        with self.assertRaises(ValueError):
            sentence_rows([])

    def test_commonvoice_directory_mapping(self):
        self.assertEqual(CV_DIR["zh"], "zh-CN")
        self.assertEqual(CV_DIR["sv"], "sv-SE")
        self.assertIsNone(CV_DIR["nb"], "Bokmal has no CommonVoice directory; nynorsk is a different label")


class AugmentEndToEndTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.base = root / "base"
        self.base.mkdir()
        with (self.base / "train.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "language"])
            writer.writerow(["Zdanie już obecne w korpusie.", "pl"])
            writer.writerow(["An existing English sentence.", "en"])
        with (self.base / "valid.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "language"])
            writer.writerow(["Walidacyjne zdanie.", "pl"])
        (self.base / "manifest.json").write_text(json.dumps({"languages": ["en", "pl"], "train_rows": 2}))
        self.local = root / "cv"
        (self.local / "pl").mkdir(parents=True)
        with (self.local / "pl" / "validated_sentences.tsv").open("w", encoding="utf-8", newline="") as handle:
            handle.write(HEADER)
            handle.write("1\tZupełnie nowe zdanie po polsku.\t\tother\t0\t0\n")
            handle.write("2\tZdanie już obecne w korpusie.\t\tother\t0\t0\n")  # duplicate
            handle.write("3\tab\t\tother\t0\t0\n")  # too short
            handle.write(
                "4\tTo zdanie jest zdecydowanie za długie, ponieważ ma bardzo wiele znaków i słów, "
                "które nie wnoszą nic do korpusu treningowego, a jedynie zwiększają jego rozmiar "
                "ponad przyjęty limit dwustu czterdziestu znaków na wiersz.\t\tother\t0\t0\n"
            )
        self.out = root / "out"
        self.flores = root / "flores.csv"
        with self.flores.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "language"])
            writer.writerow(["Some FLORES sentence that must never be trained on.", "en"])

    def test_appends_only_new_rows_and_keeps_validation(self):
        code = main(
            [
                "--base-dir",
                str(self.base),
                "--out",
                str(self.out),
                "--local-dir",
                str(self.local),
                "--languages",
                "pl",
                "--cap-per-language",
                "10",
                "--max-chars",
                "120",
                "--flores-csv",
                str(self.flores),
            ]
        )
        self.assertEqual(code, 0)
        with (self.out / "train.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3, rows)
        self.assertIn({"text": "Zupełnie nowe zdanie po polsku.", "language": "pl"}, rows)
        self.assertEqual(sum(1 for row in rows if row["text"] == "Zdanie już obecne w korpusie."), 1)
        self.assertEqual((self.out / "valid.csv").read_bytes(), (self.base / "valid.csv").read_bytes())
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["augmented"]["languages"], {"pl": 1})
        self.assertEqual(manifest["train_rows"], 3)
        self.assertGreaterEqual(manifest["augmented"]["dropped"]["duplicate"], 1)
        self.assertGreaterEqual(manifest["augmented"]["dropped"]["too_short"], 1)
        self.assertGreaterEqual(manifest["augmented"]["dropped"]["too_long"], 1)

    def test_cap_is_respected(self):
        code = main(
            [
                "--base-dir",
                str(self.base),
                "--out",
                str(self.out),
                "--local-dir",
                str(self.local),
                "--languages",
                "pl",
                "--cap-per-language",
                "1",
                "--max-chars",
                "120",
                "--flores-csv",
                str(self.flores),
            ]
        )
        self.assertEqual(code, 0)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["augmented"]["languages"], {"pl": 1})

    def test_unknown_language_is_refused(self):
        with self.assertRaises(SystemExit):
            main(
                [
                    "--base-dir",
                    str(self.base),
                    "--out",
                    str(self.out),
                    "--local-dir",
                    str(self.local),
                    "--languages",
                    "xx",
                    "--flores-csv",
                    str(self.flores),
                ]
            )

    def test_out_equal_to_base_is_refused(self):
        """Copying into the base directory would truncate the corpus it is reading."""
        with self.assertRaises(SystemExit):
            main(
                [
                    "--base-dir",
                    str(self.base),
                    "--out",
                    str(self.base),
                    "--local-dir",
                    str(self.local),
                    "--languages",
                    "pl",
                    "--flores-csv",
                    str(self.flores),
                ]
            )
        with (self.base / "train.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)

    def test_missing_transcript_stops_the_build(self):
        """A language with no transcript must not silently vanish from the corpus."""
        with self.assertRaises(SystemExit):
            main(
                [
                    "--base-dir",
                    str(self.base),
                    "--out",
                    str(self.out),
                    "--local-dir",
                    str(self.local),
                    "--languages",
                    "pl",
                    "en",
                    "--max-chars",
                    "120",
                    "--flores-csv",
                    str(self.flores),
                ]
            )
        self.assertFalse((self.out / "train.csv").exists(), "nothing should be written")
        code = main(
            [
                "--base-dir",
                str(self.base),
                "--out",
                str(self.out),
                "--local-dir",
                str(self.local),
                "--languages",
                "pl",
                "en",
                "--allow-missing",
                "--max-chars",
                "120",
                "--flores-csv",
                str(self.flores),
            ]
        )
        self.assertEqual(code, 0)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["augmented"]["languages"], {"pl": 1, "en": 0})

    def test_nothing_added_is_refused(self):
        """A run that only finds duplicates must not write a copy of the base corpus."""
        broken = Path(self.dir.name) / "cv_dupes"
        (broken / "pl").mkdir(parents=True)
        with (broken / "pl" / "validated_sentences.tsv").open("w", encoding="utf-8", newline="") as handle:
            handle.write(HEADER)
            handle.write("1\tZdanie już obecne w korpusie.\t\tother\t0\t0\n")
        with self.assertRaises(SystemExit):
            main(
                [
                    "--base-dir",
                    str(self.base),
                    "--out",
                    str(self.out),
                    "--local-dir",
                    str(broken),
                    "--languages",
                    "pl",
                    "--flores-csv",
                    str(self.flores),
                ]
            )

    def test_flores_dir_requires_both_splits(self):
        """A guard that silently covers only dev would let devtest rows into training."""
        only_dev = Path(self.dir.name) / "flores_partial"
        (only_dev / "dev").mkdir(parents=True)
        (only_dev / "dev" / "eng_Latn.dev").write_text("Some dev sentence.\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            main(
                [
                    "--base-dir",
                    str(self.base),
                    "--out",
                    str(self.out),
                    "--local-dir",
                    str(self.local),
                    "--languages",
                    "pl",
                    "--flores-dir",
                    str(only_dev),
                ]
            )
        self.assertFalse((self.out / "train.csv").exists())

    def test_cross_label_duplicate_is_skipped(self):
        """The base builder keeps one label per text key; the tool must not break that."""
        local = Path(self.dir.name) / "cv_cross"
        (local / "en").mkdir(parents=True)
        with (local / "en" / "validated_sentences.tsv").open("w", encoding="utf-8", newline="") as handle:
            handle.write(HEADER)
            # Already in the base corpus under `pl`, so adding it as `en` would teach
            # the same sentence as two languages.
            handle.write("1\tZdanie już obecne w korpusie.\t\tother\t0\t0\n")
            handle.write("2\tA genuinely new English sentence.\t\tother\t0\t0\n")
        code = main(
            [
                "--base-dir",
                str(self.base),
                "--out",
                str(self.out),
                "--local-dir",
                str(local),
                "--languages",
                "en",
                "--cap-per-language",
                "10",
                "--flores-csv",
                str(self.flores),
            ]
        )
        self.assertEqual(code, 0)
        with (self.out / "train.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertIn({"text": "A genuinely new English sentence.", "language": "en"}, rows)
        self.assertEqual(sum(1 for row in rows if row["text"] == "Zdanie już obecne w korpusie."), 1)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["augmented"]["languages"], {"en": 1})
        self.assertGreaterEqual(manifest["augmented"]["dropped"]["duplicate"], 1)

    def test_previous_augmentation_and_row_count_are_kept(self):
        """train_rows counts real rows, and an earlier augmentation is not overwritten."""
        previous = {"source": "OpenLID-v3", "languages": {"pl": 5}}
        (self.base / "manifest.json").write_text(json.dumps({"languages": ["en", "pl"], "augmented": previous}))
        code = main(
            [
                "--base-dir",
                str(self.base),
                "--out",
                str(self.out),
                "--local-dir",
                str(self.local),
                "--languages",
                "pl",
                "--cap-per-language",
                "10",
                "--max-chars",
                "120",
                "--flores-csv",
                str(self.flores),
            ]
        )
        self.assertEqual(code, 0)
        manifest = json.loads((self.out / "manifest.json").read_text())
        with (self.out / "train.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(manifest["train_rows"], len(rows), "train_rows must match the file")
        self.assertEqual(manifest["augmented_history"], [previous])
        self.assertEqual(manifest["augmented"]["source"].split()[0], "CommonVoice")
        self.assertIn("per_language_note", manifest)

    def test_failed_listing_raises_instead_of_shrinking_the_corpus(self):
        """A network error must not be counted as 'this language has no data'."""
        from unittest import mock
        import urllib.error
        from tools import augment_commonvoice as module

        with mock.patch.object(
            module.urllib.request, "urlopen", side_effect=urllib.error.HTTPError("u", 500, "boom", None, None)
        ):
            with self.assertRaises(urllib.error.HTTPError):
                module.available_files("repo", "pl")
        with mock.patch.object(
            module.urllib.request, "urlopen", side_effect=urllib.error.HTTPError("u", 404, "gone", None, None)
        ):
            self.assertEqual(module.available_files("repo", "pl"), [])


if __name__ == "__main__":
    unittest.main()
