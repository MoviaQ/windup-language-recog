"""On-the-fly text augmentations for streaming training (v24 Stage 2).

Pure-Python transforms applied per epoch inside `StreamingDataset` workers so
the model sees fresh short spans (5-40 chars / 1-4 words) and punctuation-free
web-like fragments every epoch without growing the corpus on disk. Validation
is never augmented.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

SHORT_SPAN_MODES = ("random", "prefix")


@dataclass(frozen=True)
class AugmentationConfig:
    """Per-epoch streaming augmentation settings (all disabled by default)."""

    short_span_prob: float = 0.0
    short_span_min_chars: int = 5
    short_span_max_chars: int = 40
    short_span_mode: str = "random"
    noise_norm_prob: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.short_span_prob) or not 0.0 <= self.short_span_prob <= 1.0:
            raise ValueError("short_span_prob must be finite and in [0, 1]")
        if self.short_span_min_chars < 1:
            raise ValueError("short_span_min_chars must be positive")
        if self.short_span_max_chars < self.short_span_min_chars:
            raise ValueError("short_span_max_chars must be >= short_span_min_chars")
        if self.short_span_mode not in SHORT_SPAN_MODES:
            raise ValueError(f"Unknown short_span_mode: {self.short_span_mode!r}")
        if not math.isfinite(self.noise_norm_prob) or not 0.0 <= self.noise_norm_prob <= 1.0:
            raise ValueError("noise_norm_prob must be finite and in [0, 1]")

    @property
    def enabled(self) -> bool:
        return self.short_span_prob > 0.0 or self.noise_norm_prob > 0.0


def _has_letter(text: str) -> bool:
    return any(char.isalpha() for char in text)


def _char_window(text: str, target: int, rng: random.Random, mode: str) -> str:
    if len(text) <= target or mode == "prefix":
        return text[:target].strip()
    start = rng.randrange(0, len(text) - target + 1)
    return text[start : start + target].strip()


def short_span(
    text: str,
    rng: random.Random,
    *,
    min_chars: int = 5,
    max_chars: int = 40,
    mode: str = "random",
) -> str:
    """Extract a short contiguous span (5-40 chars) respecting word boundaries.

    For spaced scripts, accumulates whole words from either the start
    (`mode='prefix'`) or a random word index (`mode='random'`) until reaching a
    sampled character budget in `[min_chars, max_chars]`. For unspaced scripts
    (e.g. CJK, Thai) or a single long token, slices characters directly. Always
    returns text containing at least one letter when the input does.
    """
    if min_chars < 1 or max_chars < min_chars:
        raise ValueError("Invalid span character bounds")
    if mode not in SHORT_SPAN_MODES:
        raise ValueError(f"Unknown short_span mode: {mode!r}")
    stripped = text.strip()
    if len(stripped) <= min_chars:
        return stripped
    target = rng.randint(min_chars, min(max_chars, len(stripped)))
    words = stripped.split()
    if len(words) <= 1:
        candidate = _char_window(stripped, target, rng, mode)
        return candidate if _has_letter(candidate) else stripped

    start = 0 if mode == "prefix" else rng.randrange(len(words))
    chosen = [words[start]]
    length = len(chosen[0])
    for word in words[start + 1 :]:
        if length + 1 + len(word) > target:
            break
        chosen.append(word)
        length += 1 + len(word)
    candidate = " ".join(chosen)
    if len(candidate) > max_chars:
        candidate = _char_window(candidate, target, rng, "prefix")
    if _has_letter(candidate):
        return candidate
    fallback = _char_window(stripped, target, rng, mode)
    return fallback if _has_letter(fallback) else stripped


def strip_punctuation_and_digits(text: str) -> str:
    """Drop non-letter characters (punctuation, digits, symbols) and normalize spaces."""
    cleaned = " ".join("".join(char if char.isalpha() else " " for char in text).split())
    return cleaned if cleaned else text


def augment_text(text: str, rng: random.Random, config: AugmentationConfig) -> str:
    """Apply enabled stochastic augmentations to one training text."""
    result = text
    if config.short_span_prob > 0.0 and rng.random() < config.short_span_prob:
        result = short_span(
            result,
            rng,
            min_chars=config.short_span_min_chars,
            max_chars=config.short_span_max_chars,
            mode=config.short_span_mode,
        )
    if config.noise_norm_prob > 0.0 and rng.random() < config.noise_norm_prob:
        result = strip_punctuation_and_digits(result)
    return result
