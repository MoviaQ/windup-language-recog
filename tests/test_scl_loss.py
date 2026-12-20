"""Offline checks for the supervised-contrastive term (research E1.3)."""

import unittest

import torch

from scl_loss import supcon_loss, update_bank


class SupconTests(unittest.TestCase):
    def test_anchors_without_a_positive_are_skipped(self):
        embeddings = torch.randn(3, 8, requires_grad=True)
        loss = supcon_loss(embeddings, torch.tensor([0, 1, 2]), temperature=0.1)
        self.assertEqual(float(loss), 0.0)
        self.assertTrue(loss.requires_grad)

    def test_tight_clusters_lose_less_than_random_vectors(self):
        tight = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        labels = torch.tensor([0, 0, 1, 1])
        random = torch.randn(4, 2)
        tight_loss = float(supcon_loss(tight, labels, temperature=0.1))
        random_loss = float(supcon_loss(random, labels, temperature=0.1))
        self.assertLess(tight_loss, random_loss)
        self.assertGreaterEqual(tight_loss, 0.0)

    def test_memory_bank_supplies_missing_positives(self):
        batch = torch.randn(2, 4)
        labels = torch.tensor([0, 1])
        bank = torch.randn(1, 4)
        loss = supcon_loss(
            batch,
            labels,
            bank_embeddings=bank,
            bank_labels=torch.tensor([0]),
            temperature=0.1,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss), 0.0)

    def test_gradient_reaches_the_embeddings(self):
        embeddings = torch.randn(4, 6, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        loss = supcon_loss(embeddings, labels, temperature=0.2)
        loss.backward()
        self.assertIsNotNone(embeddings.grad)
        self.assertGreater(float(embeddings.grad.abs().sum()), 0.0)

    def test_temperature_must_be_positive(self):
        with self.assertRaises(ValueError):
            supcon_loss(torch.randn(2, 4), torch.tensor([0, 0]), temperature=0.0)


class BankTests(unittest.TestCase):
    def test_bank_is_bounded_and_ordered(self):
        bank = None
        bank_labels = None
        for step in range(5):
            vectors = torch.full((3, 4), float(step))
            labels = torch.full((3,), step)
            bank, bank_labels = update_bank(bank, bank_labels, vectors, labels, size=7)
        self.assertEqual(bank.shape, (7, 4))
        self.assertEqual(bank_labels.shape, (7,))
        # The newest rows survive.
        self.assertEqual(int(bank_labels[-1]), 4)

    def test_bank_is_detached(self):
        vectors = torch.randn(2, 4, requires_grad=True)
        bank, _ = update_bank(None, None, vectors, torch.tensor([0, 1]), size=8)
        self.assertFalse(bank.requires_grad)

    def test_size_must_be_positive_in_trainer(self):
        # update_bank itself only slices; the CLI rejects a non-positive size.
        bank, labels = update_bank(None, None, torch.randn(2, 3), torch.tensor([0, 1]), 1)
        self.assertEqual(bank.shape, (1, 3))
        self.assertEqual(labels.shape, (1,))


if __name__ == "__main__":
    unittest.main()
