"""Skeleton tests for E1.2 distillation (train_model helpers + loss).

Covers: weight 0 behaves exactly like today's CrossEntropyLoss, weight 1
with a one-hot teacher matching the student gives ~0 loss, a different
teacher gives a different (larger) loss, and rows without a teacher fall
back to plain CE. Uses a small model from torch_models.build_model.
"""

import csv
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from torch import nn

    from torch_models import build_model
    from train_model import (
        dense_teacher_probs,
        distillation_loss,
        gather_teacher_batch,
        load_teacher_csv,
        parse_teacher_topk,
    )
except ImportError as error:  # torch is a training-only dependency
    build_model = None
    IMPORT_ERROR = error


@unittest.skipIf(build_model is None, "distillation needs requirements-training.txt")
class DistillationLossTests(unittest.TestCase):
    CLASSES = 3

    def test_weight_zero_equals_plain_cross_entropy(self):
        logits = torch.tensor(
            [[2.0, 0.5, -1.0], [0.1, 0.2, 0.3], [-0.5, 1.5, 0.0]]
        )
        targets = torch.tensor([0, 2, 1])
        for criterion in (
            nn.CrossEntropyLoss(),
            nn.CrossEntropyLoss(weight=torch.tensor([2.0, 1.0, 0.5])),
        ):
            expected = criterion(logits, targets)
            got = distillation_loss(
                logits,
                targets,
                None,
                None,
                criterion=criterion,
                distill_weight=0.0,
                distill_temp=1.0,
            )
            self.assertAlmostEqual(got.item(), expected.item(), places=6)

    def test_weight_one_matching_onehot_teacher_is_near_zero(self):
        # Confident student; teacher one-hot on the same class.
        logits = torch.tensor([[10.0, -10.0, -10.0], [-10.0, 10.0, -10.0]])
        targets = torch.tensor([0, 1])  # hard labels agree here too
        teacher, mask = gather_teacher_batch(
            [[(0, 5.0)], [(1, 5.0)]],
            torch.tensor([0, 1]),
            self.CLASSES,
            1.0,
        )
        loss = distillation_loss(
            logits,
            targets,
            teacher,
            mask,
            criterion=nn.CrossEntropyLoss(),
            distill_weight=1.0,
            distill_temp=1.0,
        )
        self.assertLess(loss.item(), 1e-3)

    def test_different_teacher_gives_different_loss(self):
        logits = torch.tensor([[10.0, -10.0, -10.0]])
        targets = torch.tensor([0])
        criterion = nn.CrossEntropyLoss()
        matching, mask = gather_teacher_batch(
            [[(0, 5.0)]], torch.tensor([0]), self.CLASSES, 1.0
        )
        other, _ = gather_teacher_batch(
            [[(1, 5.0)]], torch.tensor([0]), self.CLASSES, 1.0
        )
        same = distillation_loss(
            logits,
            targets,
            matching,
            mask,
            criterion=criterion,
            distill_weight=1.0,
            distill_temp=1.0,
        )
        different = distillation_loss(
            logits,
            targets,
            other,
            mask,
            criterion=criterion,
            distill_weight=1.0,
            distill_temp=1.0,
        )
        self.assertLess(same.item(), 1e-3)
        self.assertGreater(different.item(), same.item() + 1.0)

    def test_row_without_teacher_falls_back_to_plain_ce(self):
        logits = torch.tensor([[10.0, -10.0, -10.0], [0.2, 0.1, -0.3]])
        targets = torch.tensor([0, 2])
        criterion = nn.CrossEntropyLoss()
        teacher, mask = gather_teacher_batch(
            [[(0, 5.0)], None], torch.tensor([0, 1]), self.CLASSES, 1.0
        )
        self.assertEqual(mask.tolist(), [True, False])
        weight, temp = 0.7, 1.0
        got = distillation_loss(
            logits,
            targets,
            teacher,
            mask,
            criterion=criterion,
            distill_weight=weight,
            distill_temp=temp,
        )
        hard = nn.functional.cross_entropy(logits, targets, reduction="none")
        soft = (
            nn.functional.kl_div(
                (logits / temp).log_softmax(dim=1), teacher, reduction="none"
            ).sum(dim=1)
            * temp**2
        )
        expected = torch.mean(
            torch.stack([(1 - weight) * hard[0] + weight * soft[0], hard[1]])
        )
        self.assertAlmostEqual(got.item(), expected.item(), places=6)

    def test_topk_padded_with_zeros_and_temperature_softens(self):
        topk = [(0, 2.0), (1, 1.0)]
        cold = dense_teacher_probs(topk, self.CLASSES, temperature=1.0)
        self.assertAlmostEqual(cold.sum().item(), 1.0, places=6)
        self.assertEqual(cold[2].item(), 0.0)  # missing class -> zero mass
        self.assertGreater(cold[0].item(), cold[1].item())
        warm = dense_teacher_probs(topk, self.CLASSES, temperature=5.0)
        self.assertAlmostEqual(warm.sum().item(), 1.0, places=6)
        # Higher temperature spreads mass: top class drops, missing stays 0.
        self.assertLess(warm[0].item(), cold[0].item())
        self.assertEqual(warm[2].item(), 0.0)

    def test_invalid_teacher_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            parse_teacher_topk("not json")
        with self.assertRaises(ValueError):
            parse_teacher_topk("[]")
        with self.assertRaises(ValueError):
            dense_teacher_probs([(0, 1.0)], self.CLASSES, temperature=0.0)
        with self.assertRaises(ValueError):
            dense_teacher_probs([(9, 1.0)], self.CLASSES)

    def test_teacher_csv_both_column_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            keyed = Path(directory) / "keyed.csv"
            with keyed.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text_key", "topk"])
                writer.writerow(["hello world", '[[0, 2.0], [1, 0.5]]'])
                writer.writerow(["", "[[0, 1.0]]"])  # skipped: empty key
            table = load_teacher_csv(keyed)
            self.assertEqual(table, {"hello world": [(0, 2.0), (1, 0.5)]})

            raw = Path(directory) / "raw.csv"
            with raw.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text", "teacher_topk"])
                writer.writerow(["Hello, WORLD!", '{"2": 3.0}'])
            table = load_teacher_csv(raw)
            # Raw text is normalized through text_key.
            self.assertEqual(len(table), 1)
            key = next(iter(table))
            self.assertIn("hello", key)
            self.assertEqual(table[key], [(2, 3.0)])

            bad = Path(directory) / "bad.csv"
            bad.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_teacher_csv(bad)

    def test_small_model_logits_flow_through_loss(self):
        torch.manual_seed(0)
        model = build_model(3, buckets=64, embedding_dim=8)
        ids = torch.tensor([1, 5, 9, 2, 7, 3], dtype=torch.long)
        offsets = torch.tensor([0, 2, 4], dtype=torch.long)
        logits = model(ids, offsets)
        self.assertEqual(logits.shape, (3, 3))
        targets = torch.tensor([0, 1, 2])
        criterion = nn.CrossEntropyLoss()
        plain = criterion(logits, targets)
        via_helper = distillation_loss(
            logits,
            targets,
            None,
            None,
            criterion=criterion,
            distill_weight=0.0,
            distill_temp=1.0,
        )
        self.assertAlmostEqual(via_helper.item(), plain.item(), places=6)
        # One-hot teachers on the student's own predictions: finite loss.
        predicted = logits.argmax(dim=1).tolist()
        teacher, mask = gather_teacher_batch(
            [[(index, 4.0)] for index in predicted],
            torch.arange(3),
            self.CLASSES,
            1.0,
        )
        soft = distillation_loss(
            logits,
            targets,
            teacher,
            mask,
            criterion=criterion,
            distill_weight=1.0,
            distill_temp=2.0,
        )
        self.assertTrue(torch.isfinite(soft).item())


if __name__ == "__main__":
    unittest.main()
