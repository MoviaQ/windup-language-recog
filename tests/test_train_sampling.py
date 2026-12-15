import contextlib
import csv
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None
else:
    import train_model
    from train_model import (
        EncodedDataset,
        StreamingDataset,
        TemperatureSampler,
        encoding_config,
        temperature_row_probabilities,
    )


@unittest.skipIf(
    torch is None,
    "train_model needs requirements-training.txt (PyTorch)",
)
class TemperatureSamplingTests(unittest.TestCase):
    def test_language_shares_follow_alpha(self):
        # 900 rows of class 0, 100 rows of class 1.
        targets = torch.tensor([0] * 900 + [1] * 100)
        probabilities = temperature_row_probabilities(targets, [900, 100], 0.5)
        self.assertAlmostEqual(probabilities.sum().item(), 1.0, places=6)
        share_0 = probabilities[targets == 0].sum().item()
        self.assertAlmostEqual(share_0, 30 / (30 + 10), places=6)

    def test_alpha_zero_gives_equal_language_shares(self):
        targets = torch.tensor([0] * 900 + [1] * 100)
        probabilities = temperature_row_probabilities(targets, [900, 100], 0.0)
        self.assertAlmostEqual(probabilities.sum().item(), 1.0, places=5)
        self.assertAlmostEqual(probabilities[targets == 0].sum().item(), 0.5, places=5)
        self.assertAlmostEqual(probabilities[targets == 1].sum().item(), 0.5, places=5)

    def test_alpha_one_keeps_natural_distribution(self):
        targets = torch.tensor([0] * 3 + [1])
        probabilities = temperature_row_probabilities(targets, [3, 1], 1.0)
        self.assertTrue(torch.allclose(probabilities, torch.full((4,), 0.25)))

    def test_missing_class_mismatched_counts_and_bad_alpha_are_refused(self):
        with self.assertRaises(ValueError):
            temperature_row_probabilities(torch.tensor([0]), [1, 0], 0.3)
        with self.assertRaises(ValueError):
            TemperatureSampler(torch.tensor([0]), [1, 0], 0.3)
        with self.assertRaises(ValueError):
            TemperatureSampler(torch.tensor([0, 1]), [2, 1], 0.5)
        with self.assertRaises(ValueError):
            TemperatureSampler(torch.tensor([0, 2]), [1, 1], 0.5)
        with self.assertRaises(ValueError):
            TemperatureSampler(torch.tensor([0, 1]), [-1, 1], 0.5)
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                temperature_row_probabilities(torch.tensor([0, 1]), [1, 1], bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TemperatureSampler(torch.tensor([0, 1]), [1, 1], bad)

    def test_temperature_sampler_matches_row_probabilities_and_is_reproducible(self):
        targets = torch.tensor([0] * 900 + [1] * 100)
        for alpha in (0.0, 0.3, 0.5, 1.0):
            with self.subTest(alpha=alpha):
                expected_share_0 = temperature_row_probabilities(targets, [900, 100], alpha)[targets == 0].sum().item()
                sampler = TemperatureSampler(targets, [900, 100], alpha=alpha)
                torch.manual_seed(17)
                drawn = sampler.draw(8000)
                torch.manual_seed(17)
                drawn_again = sampler.draw(8000)
                self.assertTrue(torch.equal(drawn, drawn_again))
                self.assertEqual(len(drawn), 8000)
                share_0 = (targets[drawn] == 0).float().mean().item()
                self.assertAlmostEqual(share_0, expected_share_0, delta=0.025)
        with self.assertRaises(ValueError):
            TemperatureSampler(targets, [900, 100], alpha=0.0).draw(0)

    def test_cli_balanced_sampling_with_epoch_rows_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "manifest.json").write_text(json.dumps({"languages": ["en", "pl"]}), encoding="utf-8")
            rows = [("Good morning, please help me sign in.", "en")] * 12 + [
                ("Dzień dobry, potrzebuję pomocy z kontem.", "pl")
            ] * 4
            for split in ("train.csv", "valid.csv"):
                with (data_dir / split).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["text", "language"])
                    writer.writerows(rows)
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
                        "--buckets",
                        "128",
                        "--embedding-dim",
                        "8",
                        "--epochs",
                        "2",
                        "--patience",
                        "2",
                        "--batch-size",
                        "4",
                        "--lr",
                        "0.02",
                        "--lr-schedule",
                        "cosine",
                        "--uniform-loss",
                        "--sampling-alpha",
                        "0.0",
                        "--epoch-rows",
                        "8",
                        "--scl-weight",
                        "0.1",
                        "--seed",
                        "42",
                    ]
                )
            report = json.loads((report_dir / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(report["training_samples"], 16)
            self.assertEqual(report["epoch_rows"], 8)
            self.assertEqual(len(report["history"]), 2)
            self.assertAlmostEqual(report["history"][-1]["lr"], 0.001, places=6)
            # Loss averages over epoch_rows (8), not pool size (16): initial 2-class CE is ~ln(2)=0.693.
            self.assertGreater(report["history"][0]["train_loss"], 0.45)
            self.assertGreater(report["history"][0]["scl_loss"], 0.0)

        for argv in (
            ["--sampling-alpha", "0.0"],
            ["--uniform-loss", "--sampling-alpha", "-0.1"],
            ["--uniform-loss", "--sampling-alpha", "nan"],
            ["--epoch-rows", "100"],
            ["--uniform-loss", "--sampling-alpha", "0.0", "--epoch-rows", "0"],
        ):
            with (
                self.subTest(argv=argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as ctx,
            ):
                train_model.main(argv)
            self.assertEqual(ctx.exception.code, 2)


@unittest.skipIf(
    torch is None,
    "train_model needs requirements-training.txt (PyTorch)",
)
class StreamingDatasetTests(unittest.TestCase):
    CONFIG = {
        "buckets": 4096,
        "ngrams": [1, 2, 3],
        "word_features": True,
        "preprocessing": "ticket_v2",
        "embedding_dim": 16,
        "arch": "mlp",
    }

    def test_streaming_batches_equal_cached_batches(self):
        rows = [
            ("Dzień dobry, jak się masz?", "pl"),
            ("Good morning, how are you?", "en"),
            ("Guten Morgen, wie geht es?", "de"),
            ("Ahoj, jak se máš dnes?", "cs"),
        ] * 5
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text", "language"])
                writer.writerows(rows)
            languages = ["cs", "de", "en", "pl"]
            cached = EncodedDataset([path], languages, self.CONFIG, 384)
            streamed = StreamingDataset([path], languages, self.CONFIG, 384, workers=2)
            self.assertTrue(torch.equal(cached.targets, streamed.targets))
            self.assertEqual(cached.counts, streamed.counts)
            order = torch.randperm(len(cached), generator=torch.Generator().manual_seed(0)).split(6)
            expected, got = list(cached.iter_batches(order)), list(streamed.iter_batches(order))
            self.assertEqual(len(expected), len(got))
            for (i1, a), (i2, b) in zip(expected, got):
                self.assertTrue(torch.equal(i1, i2))
                self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def test_streaming_prefetch_is_bounded(self):
        rows = [(f"Zdanie numer {i} jest po polsku.", "pl") for i in range(400)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text", "language"])
                writer.writerows(rows)
            streamed = StreamingDataset([path], ["pl"], self.CONFIG, 384, workers=2)
            seen = []
            for indices, _ in streamed.iter_batches(torch.arange(len(streamed)).split(4), prefetch=3):
                time.sleep(0.002)  # consumer slower than the encoders
                seen.append(indices)
            self.assertEqual(torch.cat(seen).tolist(), list(range(len(rows))))
            self.assertEqual(streamed.max_in_flight, 3)
            with self.assertRaises(ValueError):
                next(streamed.iter_batches(torch.arange(4).split(2), prefetch=-1))

    def test_cache_key_ignores_model_size(self):
        bigger = dict(self.CONFIG, embedding_dim=64, hidden_dim=256, arch="linear")
        self.assertEqual(encoding_config(self.CONFIG), encoding_config(bigger))
        self.assertNotEqual(encoding_config(self.CONFIG), encoding_config(dict(self.CONFIG, buckets=8192)))


if __name__ == "__main__":
    unittest.main()
