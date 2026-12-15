"""Tests for optimizer, LR scheduling and weight averaging (v24 Stage 1)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch

    import train_model
    from language_detector import LanguageDetector, build_model
    from training_schedule import (
        average_state_dicts,
        build_optimizer,
        build_scheduler,
        cosine_lr_multiplier,
        plateau_patience,
    )
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "training schedule tests require PyTorch")
class OptimizerTests(unittest.TestCase):
    def test_zero_weight_decay_uses_adam(self):
        model = build_model(4, buckets=64, embedding_dim=8, hidden_dim=16, arch="mlp")
        optimizer = build_optimizer(model, lr=0.003, weight_decay=0.0)
        self.assertIsInstance(optimizer, torch.optim.Adam)
        self.assertNotIsInstance(optimizer, torch.optim.AdamW)

    def test_positive_weight_decay_uses_adamw_on_dense_weights_only(self):
        for arch, expected_decay_count in (("linear", 1), ("mlp", 2)):
            with self.subTest(arch=arch):
                model = build_model(4, buckets=64, embedding_dim=8, hidden_dim=16, arch=arch)
                optimizer = build_optimizer(model, lr=0.003, weight_decay=0.02)
                self.assertIsInstance(optimizer, torch.optim.AdamW)
                by_decay = {group["weight_decay"]: group["params"] for group in optimizer.param_groups}
                self.assertEqual(set(by_decay.keys()), {0.02, 0.0})
                self.assertEqual(len(by_decay[0.02]), expected_decay_count)
                decay_ids = {id(param) for param in by_decay[0.02]}
                self.assertNotIn(id(model.embedding.weight), decay_ids)
                for name, param in model.named_parameters():
                    if name.endswith(".bias") or name.startswith("embedding."):
                        self.assertNotIn(id(param), decay_ids)
                    else:
                        self.assertIn(id(param), decay_ids)

    def test_invalid_optimizer_arguments_rejected(self):
        model = build_model(4, buckets=64, embedding_dim=8, arch="linear")
        with self.assertRaises(ValueError):
            build_optimizer(model, lr=0.0)
        with self.assertRaises(ValueError):
            build_optimizer(model, lr=0.003, weight_decay=-0.01)


@unittest.skipIf(torch is None, "training schedule tests require PyTorch")
class SchedulerTests(unittest.TestCase):
    def test_plateau_patience_decays_before_early_stop(self):
        self.assertEqual(plateau_patience(1), 0)
        self.assertEqual(plateau_patience(2), 0)
        self.assertEqual(plateau_patience(3), 1)
        self.assertEqual(plateau_patience(4), 2)
        self.assertEqual(plateau_patience(5), 2)
        with self.assertRaises(ValueError):
            plateau_patience(0)

    def test_plateau_with_patience_two_actually_halves_lr(self):
        model = build_model(4, buckets=64, embedding_dim=8, arch="linear")
        optimizer = build_optimizer(model, lr=0.004)
        schedule = build_scheduler(
            optimizer,
            schedule="plateau",
            epochs=6,
            steps_per_epoch=4,
            early_stop_patience=2,
        )
        schedule.step_epoch(0.80)
        self.assertAlmostEqual(schedule.lr, 0.004)
        # First non-improving epoch must halve LR so the next epoch trains at 0.002.
        schedule.step_epoch(0.79)
        self.assertAlmostEqual(schedule.lr, 0.002)

    def test_cosine_multiplier_warmup_and_decay(self):
        values = [cosine_lr_multiplier(step, 10, warmup_steps=2, min_lr_ratio=0.1) for step in range(10)]
        self.assertAlmostEqual(values[0], 0.5)
        self.assertAlmostEqual(values[1], 1.0)
        self.assertAlmostEqual(values[-1], 0.1)
        for prev, curr in zip(values[1:], values[2:]):
            self.assertGreaterEqual(prev, curr)

    def test_cosine_multiplier_no_warmup_and_edge_cases(self):
        values = [cosine_lr_multiplier(step, 5, warmup_steps=0, min_lr_ratio=0.05) for step in range(5)]
        self.assertAlmostEqual(values[0], 1.0)
        self.assertAlmostEqual(values[-1], 0.05)
        self.assertAlmostEqual(cosine_lr_multiplier(0, 1, warmup_steps=0, min_lr_ratio=0.1), 1.0)
        self.assertAlmostEqual(cosine_lr_multiplier(0, 1, warmup_steps=1, min_lr_ratio=0.1), 1.0)
        self.assertAlmostEqual(cosine_lr_multiplier(99, 5, warmup_steps=0, min_lr_ratio=0.05), 0.05)

    def test_cosine_scheduler_steps_per_batch(self):
        model = build_model(4, buckets=64, embedding_dim=8, arch="linear")
        optimizer = build_optimizer(model, lr=0.01)
        schedule = build_scheduler(
            optimizer,
            schedule="cosine",
            epochs=2,
            steps_per_epoch=4,
            early_stop_patience=2,
            warmup_epochs=0.5,
            min_lr_ratio=0.1,
        )
        # Warmup spans 2 steps: step 0 uses 0.5 * lr, step 1 uses 1.0 * lr.
        self.assertAlmostEqual(schedule.lr, 0.005)
        lrs = [schedule.lr]
        for _ in range(8):
            optimizer.zero_grad()
            loss = model.classifier.weight.sum()
            loss.backward()
            optimizer.step()
            schedule.step_batch()
            lrs.append(schedule.lr)
        self.assertAlmostEqual(lrs[1], 0.01)
        self.assertAlmostEqual(lrs[-1], 0.001)
        # Epoch step is a no-op under cosine.
        schedule.step_epoch(0.5)
        self.assertAlmostEqual(schedule.lr, 0.001)


@unittest.skipIf(torch is None, "training schedule tests require PyTorch")
class AverageStateDictsTests(unittest.TestCase):
    def test_exact_mean_without_mutating_inputs(self):
        a = {"w": torch.tensor([[1.0, 3.0]], dtype=torch.float32), "b": torch.tensor([2.0])}
        b = {"w": torch.tensor([[3.0, 7.0]], dtype=torch.float32), "b": torch.tensor([6.0])}
        c = {"w": torch.tensor([[5.0, 11.0]], dtype=torch.float32), "b": torch.tensor([10.0])}
        avg = average_state_dicts([a, b, c])
        self.assertTrue(torch.allclose(avg["w"], torch.tensor([[3.0, 7.0]])))
        self.assertTrue(torch.allclose(avg["b"], torch.tensor([6.0])))
        self.assertTrue(torch.equal(a["w"], torch.tensor([[1.0, 3.0]])))

    def test_validation_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            average_state_dicts([])
        with self.assertRaises(ValueError):
            average_state_dicts([{"a": torch.zeros(2)}, {"b": torch.zeros(2)}])
        with self.assertRaises(ValueError):
            average_state_dicts([{"a": torch.zeros(2)}, {"a": torch.zeros(3)}])
        with self.assertRaises(ValueError):
            average_state_dicts([{"a": torch.zeros(2, dtype=torch.int8)}])


@unittest.skipIf(torch is None, "training schedule tests require PyTorch")
class TrainModelStage1IntegrationTests(unittest.TestCase):
    def _write_mini_corpus(self, root: Path) -> None:
        languages = ["de", "en", "pl"]
        (root / "manifest.json").write_text(json.dumps({"languages": languages}), encoding="utf-8")
        rows = [
            ("Guten Morgen, wie geht es Ihnen heute?", "de"),
            ("Ich brauche Hilfe mit meinem Konto.", "de"),
            ("Das Passwort funktioniert leider nicht.", "de"),
            ("Bitte setzen Sie meinen Zugang zurück.", "de"),
            ("Good morning, how are you doing today?", "en"),
            ("I need help signing into my account.", "en"),
            ("The password reset link does not work.", "en"),
            ("Please check the status of my request.", "en"),
            ("Dzień dobry, potrzebuję pomocy z kontem.", "pl"),
            ("Nie mogę się zalogować do aplikacji.", "pl"),
            ("Hasło przestało działać po aktualizacji.", "pl"),
            ("Proszę sprawdzić moje ostatnie zgłoszenie.", "pl"),
        ]
        for split in ("train.csv", "valid.csv"):
            with (root / split).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text", "language"])
                writer.writerows(rows)

    def test_cosine_adamw_swa_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            data_dir.mkdir()
            self._write_mini_corpus(data_dir)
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
                        "--epochs",
                        "4",
                        "--patience",
                        "4",
                        "--batch-size",
                        "4",
                        "--lr",
                        "0.02",
                        "--lr-schedule",
                        "cosine",
                        "--warmup-epochs",
                        "1",
                        "--min-lr-ratio",
                        "0.1",
                        "--weight-decay",
                        "0.01",
                        "--swa-epochs",
                        "2",
                        "--seed",
                        "42",
                    ]
                )
            report = json.loads((report_dir / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["history"]), 4)
            self.assertLess(report["history"][-1]["lr"], report["history"][0]["lr"])
            self.assertAlmostEqual(report["history"][-1]["lr"], 0.002, places=6)
            self.assertIn("swa", report)
            self.assertEqual(report["swa"]["epochs"], [3, 4])
            detector = LanguageDetector(model_path)
            self.assertIn(detector.predict("Dzień dobry, potrzebuję pomocy."), {"de", "en", "pl"})

    def test_cli_validation_rejects_incompatible_stage1_flags(self):
        bad_arg_lists = [
            ["--lr-schedule", "plateau", "--warmup-epochs", "0.5"],
            ["--lr-schedule", "plateau", "--min-lr-ratio", "0.1"],
            ["--lr-schedule", "cosine", "--warmup-epochs", "5", "--epochs", "4"],
            ["--lr-schedule", "cosine", "--min-lr-ratio", "1.5"],
            ["--weight-decay", "-0.01"],
            ["--swa-epochs", "1", "--epochs", "4"],
            ["--swa-epochs", "5", "--epochs", "4"],
        ]
        for argv in bad_arg_lists:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                train_model.main(argv)
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
