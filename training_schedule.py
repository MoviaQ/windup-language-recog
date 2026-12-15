"""Optimizer, learning-rate scheduling and weight averaging for training.

Keeps training-side optimization logic pure and unit-testable outside the CLI
loop in `train_model.py`. `tools/average_checkpoints.py` reuses
`average_state_dicts` for cross-seed model soups.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

LR_SCHEDULES = ("plateau", "cosine")
DEFAULT_MIN_LR_RATIO = 0.05


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """Adam when weight_decay == 0; AdamW with dense-only decay otherwise.

    Decoupled weight decay is restricted to 2-D+ non-embedding weights so sparse
    hash-table rows (99.7% of parameters) are not decayed on batches that never
    touch them.
    """
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if weight_decay == 0.0:
        return torch.optim.Adam(model.parameters(), lr=lr)
    embedding_ids = {
        id(param)
        for module in model.modules()
        if isinstance(module, (nn.Embedding, nn.EmbeddingBag))
        for param in module.parameters(recurse=False)
    }
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and id(param) not in embedding_ids:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr)


def plateau_patience(early_stop_patience: int) -> int:
    """ReduceLROnPlateau patience bounded so LR decays before early stop.

    PyTorch halves the LR after `patience + 1` non-improving epochs. With early
    stopping at `early_stop_patience`, `min(2, max(0, early_stop_patience - 2))`
    keeps the historical patience=2 for runs with >=4 patience while ensuring
    runs with early_stop_patience >= 2 train at least one epoch at a reduced LR
    (with patience=1, early stopping ends on the first non-improving epoch).
    """
    if early_stop_patience < 1:
        raise ValueError("early_stop_patience must be positive")
    return min(2, max(0, early_stop_patience - 2))


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_steps: int = 0,
    min_lr_ratio: float = DEFAULT_MIN_LR_RATIO,
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""
    if step < 0:
        raise ValueError("step must be non-negative")
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if not 0 <= warmup_steps <= total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps]")
    if not math.isfinite(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be finite and in [0, 1]")
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = total_steps - warmup_steps
    if decay_steps <= 0:
        return 1.0
    if warmup_steps == 0:
        progress = 0.0 if decay_steps == 1 else min(1.0, step / (decay_steps - 1))
    else:
        progress = min(1.0, (step - warmup_steps + 1) / decay_steps)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


class LRSchedule:
    """Uniform batch/epoch stepping interface for plateau and cosine schedules."""

    def __init__(self, optimizer: torch.optim.Optimizer, scheduler, *, per_batch: bool):
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.per_batch = per_batch

    @property
    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def step_batch(self) -> None:
        if self.per_batch:
            self.scheduler.step()

    def step_epoch(self, metric: float) -> None:
        if not self.per_batch:
            self.scheduler.step(metric)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    schedule: str,
    epochs: int,
    steps_per_epoch: int,
    early_stop_patience: int,
    warmup_epochs: float = 0.0,
    min_lr_ratio: float = DEFAULT_MIN_LR_RATIO,
) -> LRSchedule:
    """Create the configured learning-rate schedule."""
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"Unknown lr schedule: {schedule!r}")
    if epochs < 1 or steps_per_epoch < 1:
        raise ValueError("epochs and steps_per_epoch must be positive")
    if schedule == "plateau":
        inner = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=plateau_patience(early_stop_patience),
        )
        return LRSchedule(optimizer, inner, per_batch=False)
    if not math.isfinite(warmup_epochs) or not 0.0 <= warmup_epochs <= epochs:
        raise ValueError("warmup_epochs must be finite and in [0, epochs]")
    if not math.isfinite(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be finite and in [0, 1]")
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(total_steps, int(round(warmup_epochs * steps_per_epoch)))
    inner = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_lr_multiplier(
            step,
            total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        ),
    )
    return LRSchedule(optimizer, inner, per_batch=True)


def average_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Exact float64 elementwise mean of compatible float state dicts on CPU."""
    if not state_dicts:
        raise ValueError("At least one state dict is required")
    first = state_dicts[0]
    expected_keys = set(first.keys())
    for index, state_dict in enumerate(state_dicts[1:], start=1):
        if set(state_dict.keys()) != expected_keys:
            raise ValueError(f"State dict {index} keys do not match state dict 0")
    averaged: dict[str, torch.Tensor] = {}
    count = len(state_dicts)
    for key, reference in first.items():
        if not reference.is_floating_point():
            raise ValueError(
                f"Cannot average non-floating tensor {key!r} (dtype {reference.dtype}); "
                "average fp32 checkpoints before compressing"
            )
        accumulator = reference.detach().to(device="cpu", dtype=torch.float64)
        for index, state_dict in enumerate(state_dicts[1:], start=1):
            tensor = state_dict[key]
            if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
                raise ValueError(
                    f"Tensor {key!r} mismatch at state dict {index}: "
                    f"expected {tuple(reference.shape)}/{reference.dtype}, "
                    f"got {tuple(tensor.shape)}/{tensor.dtype}"
                )
            accumulator = accumulator + tensor.detach().to(device="cpu", dtype=torch.float64)
        averaged[key] = (accumulator / count).to(dtype=reference.dtype)
    return averaged
