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
        rows = [HEADER.rstrip("\n"),
                "a\tPierwsze zdanie testowe.\t\twiki\t0\t1",
                "b\t\t\t\t0\t0",                      # empty sentence is skipped
                "c\tDrugie zdanie testowe.\t\tother\t1\t0"]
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
        (self.base / "manifest.json").write_text(json.dumps(
            {"languages": ["en", "pl"], "train_rows": 2}))
        self.local = root / "cv"
        (self.local / "pl").mkdir(parents=True)
        with (self.local / "pl" / "validated_sentences.tsv").open("w", encoding="utf-8", newline="") as handle:
            handle.write(HEADER)
            handle.write("1\tZupełnie nowe zdanie po polsku.\t\tother\t0\t0\n")
            handle.write("2\tZdanie już obecne w korpusie.\t\tother\t0\t0\n")          # duplicate
            handle.write("3\tab\t\tother\t0\t0\n")                                     # too short
            handle.write("4\tTo zdanie jest zdecydowanie za długie, ponieważ ma bardzo wiele znaków i słów, "
                         "które nie wnoszą nic do korpusu treningowego, a jedynie zwiększają jego rozmiar "
                         "ponad przyjęty limit dwustu czterdziestu znaków na wiersz.\t\tother\t0\t0\n")
        self.out = root / "out"
        self.flores = root / "flores.csv"
        with self.flores.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "language"])
            writer.writerow(["Some FLORES sentence that must never be trained on.", "en"])

    def test_appends_only_new_rows_and_keeps_validation(self):
        code = main(["--base-dir", str(self.base), "--out", str(self.out),
                     "--local-dir", str(self.local), "--languages", "pl",
                     "--cap-per-language", "10", "--max-chars", "120",
                     "--flores-csv", str(self.flores)])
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
        code = main(["--base-dir", str(self.base), "--out", str(self.out),
                     "--local-dir", str(self.local), "--languages", "pl",
                     "--cap-per-language", "1", "--max-chars", "120",
                     "--flores-csv", str(self.flores)])
        self.assertEqual(code, 0)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["augmented"]["languages"], {"pl": 1})

    def test_unknown_language_is_refused(self):
        with self.assertRaises(SystemExit):
            main(["--base-dir", str(self.base), "--out", str(self.out),
                  "--local-dir", str(self.local), "--languages", "xx",
                  "--flores-csv", str(self.flores)])


if __name__ == "__main__":
    unittest.main()
