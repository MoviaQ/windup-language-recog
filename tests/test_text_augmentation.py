"""Tests for on-the-fly streaming text augmentation (v24 Stage 2)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import random
import tempfile
import unicodedata
import unittest
from pathlib import Path

from text_augmentation import (
    AugmentationConfig,
    augment_text,
    prepare_training_texts,
    short_span,
    strip_punctuation_and_digits,
)

try:
    import torch
except ImportError:
    torch = None
else:
    import train_model
    from language_detector import LanguageDetector
    from train_model import EncodedDataset, StreamingDataset


class TextAugmentationUnitTests(unittest.TestCase):
    def test_config_validation_and_enabled_flag(self):
        self.assertFalse(AugmentationConfig().enabled)
        self.assertTrue(AugmentationConfig(short_span_prob=0.15).enabled)
        self.assertTrue(AugmentationConfig(noise_norm_prob=0.15).enabled)
        for kwargs in (
            {"short_span_prob": -0.1},
            {"short_span_prob": 1.1},
            {"short_span_prob": float("nan")},
            {"short_span_min_chars": 0},
            {"short_span_min_chars": 20, "short_span_max_chars": 10},
            {"short_span_mode": "suffix"},
            {"noise_norm_prob": -0.1},
            {"noise_norm_prob": float("inf")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AugmentationConfig(**kwargs)

    def test_short_span_prefix_and_random_respect_bounds_and_word_boundaries(self):
        sentence = "I am a very long sentence, please check your account settings today."
        for seed in range(20):
            prefix = short_span(sentence, random.Random(seed), min_chars=10, max_chars=25, mode="prefix")
            self.assertTrue(sentence.startswith(prefix))
            self.assertGreaterEqual(len(prefix), 10)
            self.assertLessEqual(len(prefix), 25)

        spans = {
            short_span(sentence, random.Random(seed), min_chars=10, max_chars=25, mode="random")
            for seed in range(30)
        }
        self.assertGreater(len(spans), 3)
        for span in spans:
            self.assertIn(span, sentence)
            self.assertGreaterEqual(len(span), 10)
            self.assertLessEqual(len(span), 25)
            self.assertTrue(any(c.isalpha() for c in span))

    def test_short_span_handles_long_punctuation_unspaced_and_combining_marks(self):
        punct_heavy = "!" * 80 + " hello world this is a long sentence"
        for mode in ("prefix", "random"):
            for seed in range(15):
                out = short_span(punct_heavy, random.Random(seed), min_chars=5, max_chars=10, mode=mode)
                self.assertGreaterEqual(len(out), 5)
                self.assertLessEqual(len(out), 10)
                self.assertTrue(any(c.isalpha() for c in out))

        cjk = "今日はとても良い天気ですね明日も晴れるといいなと思います"
        span = short_span(cjk, random.Random(3), min_chars=5, max_chars=12, mode="random")
        self.assertIn(span, cjk)
        self.assertGreaterEqual(len(span), 5)
        self.assertLessEqual(len(span), 12)

        thai = "สวัสดีครับวันนี้อากาศดีมากเลยครับอยากไปเที่ยวทะเล"
        for seed in range(25):
            out = short_span(thai, random.Random(seed), min_chars=6, max_chars=14, mode="random")
            self.assertLessEqual(len(out), 14)
            self.assertTrue(any(c.isalpha() for c in out))
            self.assertNotEqual(unicodedata.category(out[0])[0], "M")

        self.assertEqual(short_span("hi", random.Random(0), min_chars=5, max_chars=20), "hi")

    def test_strip_punctuation_and_digits_preserves_marks_and_inner_apostrophes(self):
        self.assertEqual(
            strip_punctuation_and_digits("Error #404: can't sign-in, 'quoted' l'homme!"),
            "Error can't sign in quoted l'homme",
        )
        # Combining marks (Devanagari matras/virama, Thai vowel/tone marks, Arabic harakat) survive.
        self.assertEqual(strip_punctuation_and_digits("नमस्ते, दुनिया! 123"), "नमस्ते दुनिया")
        self.assertEqual(strip_punctuation_and_digits("สวัสดีครับ! 2026"), "สวัสดีครับ")
        self.assertEqual(strip_punctuation_and_digits("مَرْحَبًا بِكُمْ! 99"), "مَرْحَبًا بِكُمْ")
        self.assertEqual(strip_punctuation_and_digits("12345!!!"), "12345!!!")

    def test_augment_text_and_prepare_training_texts(self):
        text = "Hello, world! 2026 is here."
        self.assertEqual(augment_text(text, random.Random(0), AugmentationConfig()), text)
        cfg = AugmentationConfig(
            short_span_prob=1.0,
            short_span_min_chars=6,
            short_span_max_chars=18,
            noise_norm_prob=1.0,
        )
        first = augment_text(text, random.Random(42), cfg)
        second = augment_text(text, random.Random(42), cfg)
        self.assertEqual(first, second)
        self.assertTrue(all(unicodedata.category(c)[0] in ("L", "M") or c in " '’" for c in first))

        prepared, remaining = prepare_training_texts(
            ["https://example.com Hello, world!", "hello"],
            preprocessing="ticket_v2",
            eligible=[True, False],
            augmentation=cfg,
            seed=7,
        )
        self.assertEqual(remaining, "none")
        self.assertEqual(prepared[1], "hello")
        self.assertNotIn("https", prepared[0])
        with self.assertRaises(ValueError):
            prepare_training_texts(["a"], preprocessing="none", eligible=[], augmentation=cfg, seed=0)


@unittest.skipIf(torch is None, "streaming augmentation tests require PyTorch")
class StreamingAugmentationTests(unittest.TestCase):
    CONFIG = {
        "buckets": 256,
        "ngrams": [1, 2, 3],
        "word_features": True,
        "preprocessing": "ticket_v2",
        "embedding_dim": 8,
        "hidden_dim": 16,
        "arch": "mlp",
    }

    def _write_corpus(self, root: Path) -> Path:
        languages = ["de", "en", "pl"]
        (root / "manifest.json").write_text(json.dumps({"languages": languages}), encoding="utf-8")
        rows = [
            ("https://example.com/a Guten Morgen, wie geht es Ihnen heute bei der Arbeit? 12345", "de"),
            ("Ich brauche Hilfe mit meinem Konto, Passwort-Fehler 500!", "de"),
            ("Das System meldet leider keinen Zugriff auf das Dokument.", "de"),
            ("Bitte setzen Sie meinen Zugang heute noch zurück.", "de"),
            ("https://example.com/b Good morning everyone, I need help signing into my account! 999", "en"),
            ("The password reset link in email #42 does not work at all.", "en"),
            ("Please check the current status of my support request today.", "en"),
            ("Unable to open the shared dashboard after the update.", "en"),
            ("https://example.com/c Dzień dobry, potrzebuję pilnej pomocy z moim kontem! 777", "pl"),
            ("Nie mogę się zalogować do aplikacji po wczorajszej zmianie.", "pl"),
            ("Hasło przestało działać po aktualizacji systemu na telefonie.", "pl"),
            ("Proszę sprawdzić status mojego ostatniego zgłoszenia technicznego.", "pl"),
        ]
        for split in ("train.csv", "valid.csv"):
            with (root / split).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text", "language"])
                writer.writerows(rows)
        return root / "train.csv"

    def test_streaming_resamples_across_epochs_and_reproduces_within_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            train_csv = self._write_corpus(Path(directory))
            aug = AugmentationConfig(
                short_span_prob=1.0,
                short_span_min_chars=8,
                short_span_max_chars=24,
                noise_norm_prob=0.5,
            )
            dataset = StreamingDataset(
                [train_csv],
                ["de", "en", "pl"],
                self.CONFIG,
                384,
                workers=1,
                word_row_share=1.0,
                word_row_min_chars=4,
                word_row_seed=7,
                augmentation=aug,
                augmentation_seed=7,
            )
            self.assertEqual(dataset.base_count, 12)
            self.assertGreater(dataset.word_rows_added, 0)
            order = torch.arange(len(dataset)).split(6)
            epoch1_a = list(dataset.iter_batches(order, epoch=1))
            epoch1_b = list(dataset.iter_batches(order, epoch=1))
            epoch2 = list(dataset.iter_batches(order, epoch=2))
            for (_, a), (_, b) in zip(epoch1_a, epoch1_b):
                self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
            self.assertFalse(torch.equal(epoch1_a[0][1][0], epoch2[0][1][0]))
            self.assertTrue(torch.equal(epoch1_a[-1][1][0], epoch2[-1][1][0]))

    def test_encoded_dataset_cache_changes_for_word_row_filters_and_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            train_csv = self._write_corpus(Path(directory))
            langs = ["de", "en", "pl"]
            ds_seed1 = EncodedDataset(
                [train_csv], langs, self.CONFIG, 384, word_row_share=1.0, word_row_seed=1
            )
            ds_seed2 = EncodedDataset(
                [train_csv], langs, self.CONFIG, 384, word_row_share=1.0, word_row_seed=2
            )
            ds_dom = EncodedDataset(
                [train_csv], langs, self.CONFIG, 384, word_row_share=1.0, word_row_seed=1, word_row_min_dominance=0.9
            )
            ds_cap = EncodedDataset(
                [train_csv], langs, self.CONFIG, 384, word_row_share=1.0, word_row_seed=1, word_row_max_freq=1
            )
            paths = {ds.ids.filename for ds in (ds_seed1, ds_seed2, ds_dom, ds_cap)}
            self.assertEqual(len(paths), 4)

    def test_train_model_stage2_cli_end_to_end_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            data_dir.mkdir()
            self._write_corpus(data_dir)
            model_path = root / "model.pt"
            report_dir = root / "reports"
            with contextlib.redirect_stdout(io.StringIO()):
                train_model.main(
                    [
                        "--data-dir",
                        str(data_dir),
                        "--model",
                        str(model_path),
                        "--report-dir",
                        str(report_dir),
                        "--arch",
                        "mlp",
                        "--buckets",
                        "256",
                        "--embedding-dim",
                        "8",
                        "--hidden-dim",
                        "16",
                        "--preprocessing",
                        "ticket_v2",
                        "--epochs",
                        "2",
                        "--patience",
                        "2",
                        "--batch-size",
                        "4",
                        "--lr",
                        "0.02",
                        "--stream-workers",
                        "1",
                        "--word-row-share",
                        "1.0",
                        "--word-row-min-dominance",
                        "0.8",
                        "--word-row-max-freq",
                        "2",
                        "--short-span-prob",
                        "0.5",
                        "--short-span-min-chars",
                        "6",
                        "--short-span-max-chars",
                        "25",
                        "--noise-norm-prob",
                        "0.5",
                        "--seed",
                        "42",
                    ]
                )
            detector = LanguageDetector(model_path)
            self.assertIn(detector.predict("Hello, please help!"), {"de", "en", "pl"})

        bad_arg_lists = [
            ["--short-span-prob", "0.15"],
            ["--noise-norm-prob", "0.15"],
            ["--stream-workers", "1", "--short-span-prob", "1.5"],
            ["--stream-workers", "1", "--short-span-min-chars", "30", "--short-span-max-chars", "10"],
            ["--stream-workers", "1", "--noise-norm-prob", "nan"],
            ["--word-row-min-dominance", "0.85"],
            ["--word-row-max-freq", "100"],
            ["--word-row-share", "1.0", "--word-row-min-dominance", "1.5"],
            ["--word-row-share", "1.0", "--word-row-max-freq", "-1"],
        ]
        for argv in bad_arg_lists:
            with (
                self.subTest(argv=argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as ctx,
            ):
                train_model.main(argv)
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
