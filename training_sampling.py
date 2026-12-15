"""Temperature-scaled class-then-row sampling for imbalanced training corpora."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def validate_sampling_alpha(alpha: float) -> float:
    """Ensure ``alpha`` is finite and within [0, 1]."""
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("sampling alpha must be finite and in [0, 1]")
    return float(alpha)


def temperature_class_probabilities(counts: Sequence[int], alpha: float) -> torch.Tensor:
    """Per-class draw shares proportional to ``n_L ** alpha`` (float64)."""
    alpha = validate_sampling_alpha(alpha)
    if not counts:
        raise ValueError("Temperature sampling needs at least one class")
    if any(count < 0 for count in counts):
        raise ValueError("Class counts must be non-negative")
    missing = [index for index, count in enumerate(counts) if count == 0]
    if missing:
        raise ValueError(f"Temperature sampling needs data for every class: {missing}")
    counts_tensor = torch.tensor([float(count) for count in counts], dtype=torch.float64)
    share = counts_tensor**alpha
    return share / share.sum()


def temperature_row_probabilities(
    targets: torch.Tensor, counts: Sequence[int], alpha: float
) -> torch.Tensor:
    """Per-row draw probabilities giving language L a share proportional to ``n_L ** alpha``."""
    share = temperature_class_probabilities(counts, alpha)
    counts_tensor = torch.tensor([float(count) for count in counts], dtype=torch.float64)
    return (share / counts_tensor)[targets].to(torch.float32)


def _draw_class_counts(class_probs: torch.Tensor, num_samples: int) -> list[int]:
    """Draw Multinomial(num_samples, class_probs) counts via sequential float64 binomials."""
    probs = class_probs.tolist()
    counts = [0] * len(probs)
    remaining = num_samples
    for index in range(len(probs) - 1):
        if remaining <= 0:
            break
        prob = probs[index]
        remaining_mass = sum(probs[index:])
        if prob <= 0.0 or remaining_mass <= 0.0:
            continue
        cond = min(1.0, max(0.0, prob / remaining_mass))
        drawn = int(
            torch.binomial(
                torch.tensor(float(remaining), dtype=torch.float64),
                torch.tensor(cond, dtype=torch.float64),
            ).item()
        )
        counts[index] = drawn
        remaining -= drawn
    if remaining > 0:
        counts[-1] = remaining
    return counts


class TemperatureSampler:
    """Two-stage class-then-row sampler supporting >2^24 rows without torch.multinomial's limit."""

    def __init__(self, targets: torch.Tensor, counts: Sequence[int], alpha: float):
        self.class_probs = temperature_class_probabilities(counts, alpha)
        if targets.ndim != 1 or targets.numel() == 0:
            raise ValueError("targets must be a non-empty 1D tensor")
        if int(targets.min().item()) < 0 or int(targets.max().item()) >= len(counts):
            raise ValueError("targets contains class indices outside counts range")
        observed = torch.bincount(targets, minlength=len(counts)).tolist()
        if observed != list(counts):
            raise ValueError("counts must match observed class frequencies in targets")
        self._order = torch.argsort(targets, stable=True)
        slices: list[tuple[int, int]] = []
        cursor = 0
        for count in counts:
            slices.append((cursor, cursor + count))
            cursor += count
        self._slices = tuple(slices)

    def draw(self, num_samples: int) -> torch.Tensor:
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        per_class = _draw_class_counts(self.class_probs, num_samples)
        selected = torch.empty(num_samples, dtype=torch.long)
        cursor = 0
        for (start, end), count in zip(self._slices, per_class):
            if count <= 0:
                continue
            offsets = torch.randint(start, end, (count,))
            selected[cursor : cursor + count] = self._order[offsets]
            cursor += count
        return selected[torch.randperm(num_samples)]
