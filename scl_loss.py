"""Supervised contrastive loss for language identification (research E1.3).

ConLID (Foroutan et al., EACL 2026) adds a supervised contrastive term to the
usual cross-entropy and reports out-of-domain gains for low-resource languages.
Their ablation also shows the memory bank is what makes it work: contrastive
pairs sampled only inside a 512-row batch are too few for 100 classes.

This module keeps the loss pure and testable. `train_model.py` owns the bank,
the optimiser and the CLI.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def supcon_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    *,
    bank_embeddings: torch.Tensor | None = None,
    bank_labels: torch.Tensor | None = None,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Mean supervised-contrastive loss over anchors that have a positive.

    `embeddings` are the pooled sentence vectors of the current batch; the
    optional bank holds detached vectors from earlier batches. Positives are
    other rows with the same label, negatives are rows with a different label.
    An anchor with no positive in the batch or bank is skipped: it carries no
    contrastive signal and would otherwise contribute `inf - inf`.
    """
    if temperature <= 0:
        raise ValueError("contrastive temperature must be positive")
    z = F.normalize(embeddings.float(), dim=1)
    if bank_embeddings is not None and bank_embeddings.numel():
        reference = torch.cat([bank_embeddings.float(), z], dim=0)
        reference_labels = torch.cat([bank_labels, labels])
        offset = bank_embeddings.shape[0]
    else:
        reference = z
        reference_labels = labels
        offset = 0
    logits = z @ reference.T / temperature
    same = labels[:, None] == reference_labels[None, :]
    anchors = torch.arange(z.shape[0], device=z.device)
    same[anchors, anchors + offset] = False
    positive = same
    negative = ~same
    negative[anchors, anchors + offset] = False
    floor = float("-inf")
    positive_logits = logits.masked_fill(~positive, floor)
    negative_logits = logits.masked_fill(~negative, floor)
    positive_lse = torch.logsumexp(positive_logits, dim=1)
    all_lse = torch.logsumexp(torch.cat([positive_logits, negative_logits], dim=1), dim=1)
    valid = torch.isfinite(positive_lse)
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    return (all_lse[valid] - positive_lse[valid]).mean()


def update_bank(
    bank_embeddings: torch.Tensor | None,
    bank_labels: torch.Tensor | None,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append detached batch vectors and keep the most recent `size` rows."""
    vectors = embeddings.detach()
    targets = labels.detach()
    if bank_embeddings is not None and bank_embeddings.numel():
        vectors = torch.cat([bank_embeddings, vectors], dim=0)
        targets = torch.cat([bank_labels, targets], dim=0)
    return vectors[-size:], targets[-size:]
