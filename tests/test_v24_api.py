"""Torch-free API, CLI and packaging tests for v24 Stage 5 (V24.5)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import language_detector
from language_detector import LanguageDetector

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model.npz"


@unittest.skipUnless(MODEL.exists(), "model.npz is absent")
class Stage5ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = LanguageDetector(MODEL)

    def test_und_reason_and_reasons_exposed_in_predict_details(self):
        accepted = self.detector.predict_details("Proszę o pomoc z dostępem do konta.")
        self.assertEqual(accepted["language"], "pl")
        self.assertIsNone(accepted["und_reason"])
        self.assertEqual(accepted["reasons"], [])

        refused = self.detector.predict_details("a")
        self.assertEqual(refused["language"], "und")
        self.assertTrue(refused["uncertain"])
        self.assertIsNotNone(refused["und_reason"])
        self.assertIn(refused["und_reason"], refused["reasons"])

    def test_predict_many_preserves_length_and_returns_und_on_letterless(self):
        inputs = [
            "Proszę o pomoc z dostępem do konta.",
            "",
            "12345 !!!",
            "Ich kann mich nicht mehr anmelden.",
            "   ",
            "Proszę o pomoc z dostępem do konta.",
        ]
        outputs = self.detector.predict_many(inputs, batch_size=2)
        self.assertEqual(len(outputs), len(inputs))
        self.assertEqual(outputs, ["pl", "und", "und", "de", "und", "pl"])
        with self.assertRaises(TypeError):
            self.detector.predict_many(["hello", None])  # type: ignore[list-item]

    def test_top_k_sorted_and_bounded_to_one(self):
        details = self.detector.predict_details("Proszę o pomoc z dostępem do konta.", top_k=3)
        self.assertIn("top_k", details)
        top_k = details["top_k"]
        self.assertEqual(len(top_k), 3)
        self.assertEqual(top_k[0]["language"], "pl")
        probs = [item["confidence"] for item in top_k]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(probs), 1.0 + 1e-6)
        with self.assertRaises(ValueError):
            self.detector.predict_details("Hello", top_k=0)
        with self.assertRaises(ValueError):
            self.detector.predict_details("Hello", top_k=True)  # type: ignore[arg-type]

    def test_allowed_languages_accepts_in_set_and_refuses_foreign_text(self):
        allowed = ["en", "pl"]
        pl = self.detector.predict_details(
            "Proszę o pomoc z dostępem do konta.",
            allowed_languages=allowed,
            top_k=2,
        )
        self.assertEqual(pl["language"], "pl")
        self.assertEqual({item["language"] for item in pl["top_k"]}, {"en", "pl"})
        self.assertAlmostEqual(sum(item["confidence"] for item in pl["top_k"]), 1.0, places=5)

        foreign = self.detector.predict_details(
            "アカウントにログインできません。助けてください。",
            allowed_languages=allowed,
        )
        self.assertEqual(foreign["language"], "und")
        self.assertEqual(foreign["und_reason"], "language_not_allowed")
        self.assertIn("language_not_allowed", foreign["reasons"])

        for bad in ([], ["xx"], "en"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.detector.predict_details("Hello", allowed_languages=bad)

    def test_cache_keys_do_not_store_raw_text(self):
        detector = LanguageDetector(MODEL)
        secret = "Super secret ticket body about login"
        detector.predict(secret)
        self.assertTrue(all(isinstance(key, bytes) for key in detector._cache))
        self.assertNotIn(secret, detector._cache)

    def test_cli_json_and_jsonl_streaming(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            language_detector.main(
                [
                    "predict",
                    "Proszę o pomoc z dostępem do konta.",
                    "--model",
                    str(MODEL),
                    "--json",
                    "--top-k",
                    "2",
                ]
            )
        single = json.loads(buf.getvalue())
        self.assertEqual(single["language"], "pl")
        self.assertEqual(len(single["top_k"]), 2)
        self.assertIsNone(single["und_reason"])

        stdin_data = "Proszę o pomoc z dostępem do konta.\n\n12345\nIch kann mich nicht mehr anmelden.\n"
        out = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(stdin_data)), contextlib.redirect_stdout(out):
            language_detector.main(
                [
                    "predict",
                    "-",
                    "--model",
                    str(MODEL),
                    "--jsonl",
                    "--allowed-languages",
                    "pl,de",
                ]
            )
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["language"], "pl")
        self.assertEqual((rows[1]["language"], rows[1]["und_reason"]), ("und", "empty_text"))
        self.assertEqual((rows[2]["language"], rows[2]["und_reason"]), ("und", "no_letters"))
        self.assertEqual(rows[3]["language"], "de")

        with tempfile.TemporaryDirectory() as directory:
            in_file = Path(directory) / "lines.txt"
            in_file.write_text("Proszę o pomoc z dostępem do konta.\n", encoding="utf-8")
            file_out = io.StringIO()
            with contextlib.redirect_stdout(file_out):
                language_detector.main(["predict", "--input", str(in_file), "--model", str(MODEL), "--jsonl"])
            self.assertEqual(json.loads(file_out.getvalue())["language"], "pl")


if __name__ == "__main__":
    unittest.main()
