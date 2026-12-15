"""On-the-fly text augmentations for streaming training (v24 Stage 2).

Pure-Python transforms applied per epoch inside `StreamingDataset` workers so
the model sees fresh short spans (5-40 chars / 1-4 words) and punctuation-free
web-like fragments every epoch without growing the corpus on disk. Validation
is never augmented.
"""

from __future__ import annotations

import math
import random
import unicodedata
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


def _is_mark(char: str) -> bool:
    return unicodedata.category(char)[0] == "M"


def _is_letter_or_mark(char: str) -> bool:
    return unicodedata.category(char)[0] in ("L", "M")


def _safe_char_slice(text: str, start: int, end: int, max_chars: int) -> str:
    """Slice `text[start:end]` without starting on or splitting combining marks."""
    end = min(end, len(text))
    while start < end and _is_mark(text[start]):
        start += 1
    if start >= end:
        return ""
    if end < len(text) and _is_mark(text[end]):
        extended = end
        while extended < len(text) and _is_mark(text[extended]):
            extended += 1
        if extended - start <= max_chars:
            end = extended
        else:
            trimmed = end - 1
            while trimmed > start and _is_mark(text[trimmed]):
                trimmed -= 1
            if trimmed > start:
                end = trimmed
    return text[start:end].strip()


def _char_window(text: str, target: int, max_chars: int, rng: random.Random, mode: str) -> str:
    if len(text) <= target or mode == "prefix":
        return _safe_char_slice(text, 0, target, max_chars)
    start = rng.randrange(0, len(text) - target + 1)
    return _safe_char_slice(text, start, start + target, max_chars)


def _bounded_letter_window(text: str, target: int, max_chars: int) -> str:
    """Guaranteed bounded slice starting at the first letter of `text`."""
    for index, char in enumerate(text):
        if char.isalpha():
            span = _safe_char_slice(text, index, index + target, max_chars)
            if _has_letter(span):
                return span
            return text[index : min(len(text), index + max_chars)].strip()
    return text[:max_chars].strip()


def short_span(
    text: str,
    rng: random.Random,
    *,
    min_chars: int = 5,
    max_chars: int = 40,
    mode: str = "random",
) -> str:
    """Extract a bounded short span in `[min_chars, max_chars]` characters.

    For spaced text, accumulates letter-containing words from index 0
    (`mode='prefix'`) or a random word index (`mode='random'`) to stay within
    `[min_chars, max_chars]` whenever enough letter tokens exist. For unspaced
    scripts (CJK, Thai, etc.) or a single long token, takes a combining-mark-safe
    character window. Never returns text longer than `max_chars` when the input
    exceeds `min_chars`, and always preserves at least one letter when present.
    """
    if min_chars < 1 or max_chars < min_chars:
        raise ValueError("Invalid span character bounds")
    if mode not in SHORT_SPAN_MODES:
        raise ValueError(f"Unknown short_span mode: {mode!r}")
    stripped = text.strip()
    if len(stripped) <= min_chars or not _has_letter(stripped):
        return stripped
    target = rng.randint(min_chars, min(max_chars, len(stripped)))
    raw_words = stripped.split()
    if len(raw_words) <= 1:
        candidate = _char_window(stripped, target, max_chars, rng, mode)
        return candidate if _has_letter(candidate) else _bounded_letter_window(stripped, target, max_chars)

    words = [word for word in raw_words if _has_letter(word)]
    start = 0 if mode == "prefix" else rng.randrange(len(words))
    chosen = [words[start]]
    length = len(chosen[0])
    for word in words[start + 1 :]:
        next_len = length + 1 + len(word)
        if next_len > max_chars:
            break
        if next_len > target and length >= min_chars:
            break
        chosen.append(word)
        length = next_len
    if mode == "random" and length < min_chars:
        for word in reversed(words[:start]):
            next_len = length + 1 + len(word)
            if next_len > max_chars:
                break
            chosen.insert(0, word)
            length = next_len
            if length >= min_chars:
                break
    candidate = " ".join(chosen)
    if len(candidate) > max_chars:
        return _bounded_letter_window(candidate, target, max_chars)
    return candidate


def strip_punctuation_and_digits(text: str) -> str:
    """Drop punctuation, digits and symbols while preserving letters, marks and inner apostrophes."""
    normalized = unicodedata.normalize("NFC", text)
    chars: list[str] = []
    last = len(normalized) - 1
    for index, char in enumerate(normalized):
        if _is_letter_or_mark(char):
            chars.append(char)
        elif (
            char in "'’"
            and 0 < index < last
            and _is_letter_or_mark(normalized[index - 1])
            and _is_letter_or_mark(normalized[index + 1])
        ):
            chars.append(char)
        else:
            chars.append(" ")
    cleaned = " ".join("".join(chars).split())
    return cleaned if _has_letter(cleaned) else text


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


def prepare_training_texts(
    texts: list[str],
    *,
    preprocessing: str,
    eligible: list[bool],
    augmentation: AugmentationConfig,
    seed: int,
) -> tuple[list[str], str]:
    """Normalize once (when ticket_v2) and augment eligible rows deterministically.

    Returns `(prepared_texts, remaining_preprocessing)` so `encode()` does not
    normalize a second time after `ticket_v2` cleanup.
    """
    if len(eligible) != len(texts):
        raise ValueError("eligible mask length must match texts length")
    if preprocessing == "ticket_v2":
        from ticket_text import normalize_ticket_text

        base_texts = [normalize_ticket_text(text) for text in texts]
        remaining_preprocessing = "none"
    else:
        base_texts = texts
        remaining_preprocessing = preprocessing
    rng = random.Random(seed)
    prepared = [augment_text(text, rng, augmentation) if allow else text for text, allow in zip(base_texts, eligible)]
    return prepared, remaining_preprocessing
