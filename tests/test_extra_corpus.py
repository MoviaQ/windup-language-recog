"""Unit tests for the extra-corpus builder helpers (E2.3 data)."""

import json
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from build_extra_corpus import (  # noqa: E402
    code_from_script,
    is_leak,
    load_language_list,
)


class CodeMappingTest(unittest.TestCase):
    def test_label_map_resolves_three_letter_codes(self):
        inverse = {"kab_Latn": "kab", "kab": "kab", "bos_Latn": "bs", "bos": "bs"}
        self.assertEqual(code_from_script("kab_Latn", inverse), "kab")
        self.assertEqual(code_from_script("kab", inverse), "kab")
        self.assertEqual(code_from_script("bos_Latn", inverse), "bs")
        self.assertIsNone(code_from_script("xyz_Latn", inverse))


class LanguageListTest(unittest.TestCase):
    def test_accepts_dict_and_list(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "languages.json"
            path.write_text(json.dumps({"pl": "Polish", "en": "English"}), encoding="utf-8")
            self.assertEqual(load_language_list(path), ["pl", "en"])
            path.write_text(json.dumps(["pl", "en"]), encoding="utf-8")
            self.assertEqual(load_language_list(path), ["pl", "en"])


class LeakFilterTest(unittest.TestCase):
    def test_exact_and_shingle_matches(self):
        flores = {"hello world this is text", "sh:hello world this is text"}
        self.assertTrue(is_leak("hello world this is text", flores))
        self.assertTrue(is_leak("hello world this is text extra", flores))
        self.assertFalse(is_leak("completely different words here", flores))


class BuilderSmolTest(unittest.TestCase):
    """End-to-end build from SMOL sentence pairs only (no parquet needed)."""

    def test_builds_capped_corpus_with_manifest(self):
        import csv
        import json
        from build_extra_corpus import main as build_main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty = root / "openlid"
            empty.mkdir()
            smol = root / "smol" / "smolsent"
            smol.mkdir(parents=True)
            lines = []
            for index in range(40):
                code = "pl" if index % 2 == 0 else "de"
                # text_key drops digits, so the unique part must be letters.
                token = chr(97 + index // 26) + chr(97 + index % 26)
                lines.append(
                    json.dumps(
                        {
                            "sl": "en",
                            "tl": code,
                            "src": f"Source sentence {token}.",
                            "trg": "Zdanie {} po {}.".format(token, "polsku" if code == "pl" else "niemiecku"),
                        },
                        ensure_ascii=False,
                    )
                )
            (smol / "pl_de.jsonl").write_text("\n".join(lines), encoding="utf-8")
            flores = root / "flores.csv"
            flores.write_text("text,language\n", encoding="utf-8")
            output = root / "out"
            exit_code = build_main(
                [
                    "--openlid-dir",
                    str(empty),
                    "--smol-dir",
                    str(root / "smol"),
                    "--out",
                    str(output),
                    "--languages",
                    str(ROOT / "data" / "languages.json"),
                    "--flores-csv",
                    str(flores),
                    "--cap",
                    "10",
                    "--valid-per-language",
                    "2",
                    "--min-chars",
                    "3",
                ]
            )
            self.assertEqual(exit_code, 0)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            total = manifest["train_rows"] + manifest["valid_rows"]
            # The builder keeps a stable 50% hash sample, so allow a wide band.
            self.assertGreaterEqual(total, 8)
            self.assertLessEqual(total, 40)
            self.assertIn("smol", manifest["sources"])
            with (output / "train.csv").open(encoding="utf-8") as stream:
                reader = list(csv.DictReader(stream))
            self.assertTrue(reader)
            self.assertEqual(set(reader[0]), {"text", "language"})


if __name__ == "__main__":
    unittest.main()
