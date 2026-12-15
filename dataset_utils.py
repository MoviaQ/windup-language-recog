"""CSV I/O and stable, accent-insensitive keys for data separation."""

import csv
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

csv.field_size_limit(10_000_000)

# Word boundaries as in language_detector.encode: letters, with inner apostrophes.
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)


def _is_letters(value: str) -> bool:
    """True for letters plus inner apostrophes; excludes Ethiopic numerals etc.

    `[^\\W\\d_]` matches every alphanumeric that is not a decimal digit, which
    includes characters such as U+1372 ETHIOPIC NUMBER TEN. Those fail
    `str.isalpha()` and make `encode()` raise, so filter them here.
    """
    return any(char.isalpha() for char in value) and all(
        char.isalpha() or char in "'’" for char in value
    )


def _survives_preprocessing(value: str, preprocessing: str) -> bool:
    """Mirror the letter check inside `language_detector.encode`.

    `ticket_v2` runs ftfy, which can turn mojibake such as `ÀüÀï` into symbols
    with no letters. Such a word must never become a training row.
    """
    if preprocessing == "ticket_v2":
        from ticket_text import normalize_ticket_text

        value = normalize_ticket_text(value)
    return any(char.isalpha() for char in unicodedata.normalize("NFC", value).lower())


def _word_norm_key(word: str) -> str:
    return unicodedata.normalize("NFC", word).casefold()


def _filter_word_rows(
    words: list[str],
    targets: list[int],
    *,
    min_dominance: float,
    max_freq: int,
    rng: random.Random,
) -> tuple[list[str], list[int]]:
    """Drop cross-label colliding words and downsample ultra-frequent ones.

    Dominance is evaluated before frequency subsampling so capping a large
    language's stopwords never distorts their cross-label share.
    """
    if min_dominance == 0.0 and max_freq == 0:
        return words, targets
    keys = [_word_norm_key(word) for word in words]
    if min_dominance > 0.0:
        totals: dict[str, int] = {}
        # Single-label words store an int label directly; only colliding words allocate a dict.
        owners: dict[str, int | dict[int, int]] = {}
        for key, target in zip(keys, targets):
            totals[key] = totals.get(key, 0) + 1
            owner = owners.get(key)
            if owner is None:
                owners[key] = target
            elif isinstance(owner, int):
                if owner != target:
                    owners[key] = {owner: totals[key] - 1, target: 1}
            else:
                owner[target] = owner.get(target, 0) + 1
        kept_words: list[str] = []
        kept_targets: list[int] = []
        kept_keys: list[str] = []
        for word, target, key in zip(words, targets, keys):
            owner = owners[key]
            if isinstance(owner, int):
                dominance = 1.0
            else:
                dominance = owner[target] / totals[key]
            if dominance >= min_dominance:
                kept_words.append(word)
                kept_targets.append(target)
                kept_keys.append(key)
        words, targets, keys = kept_words, kept_targets, kept_keys
    if max_freq > 0:
        pair_counts = Counter(zip(keys, targets))
        capped_words: list[str] = []
        capped_targets: list[int] = []
        for word, target, key in zip(words, targets, keys):
            count = pair_counts[(key, target)]
            if count <= max_freq or rng.random() < max_freq / count:
                capped_words.append(word)
                capped_targets.append(target)
        words, targets = capped_words, capped_targets
    return words, targets


def add_word_rows(
    texts: list[str],
    targets: list[int],
    *,
    share: float,
    min_chars: int,
    seed: int,
    preprocessing: str = "none",
    min_dominance: float = 0.0,
    max_freq: int = 0,
) -> tuple[list[str], list[int]]:
    """Append isolated-word copies of a random subset of rows (experiment E1.0).

    LiteLID (EMNLP 2026 Findings) showed that training on words split out of
    sentences improves short inputs without hurting long ones. Each augmented
    row keeps its source label and contains one word, so the bag is a strict
    subset of the sentence's features.

    When `min_dominance > 0`, sampled words whose share for their row's label is
    below `min_dominance` across the corpus are dropped (prevents English
    loanwords inside other labels from training as standalone non-English rows).
    When `max_freq > 0`, `(word, label)` pairs appearing more than `max_freq`
    times are subsampled down to an expected count of `max_freq`.

    Deterministic for a given row order and seed. `share=0` returns the inputs
    unchanged. Call it for the training split only: validation must stay as
    written.
    """
    if not math.isfinite(share) or not 0.0 <= share <= 1.0:
        raise ValueError("word-row share must be finite and between 0 and 1")
    if min_chars < 1:
        raise ValueError("word-row minimum length must be positive")
    if not math.isfinite(min_dominance) or not 0.0 <= min_dominance <= 1.0:
        raise ValueError("word-row min_dominance must be finite and between 0 and 1")
    if max_freq < 0:
        raise ValueError("word-row max_freq must be non-negative")
    if share == 0.0:
        return texts, targets
    rng = random.Random(seed)
    extra_texts: list[str] = []
    extra_targets: list[int] = []
    for text, target in zip(texts, targets):
        if rng.random() >= share:
            continue
        words = []
        for word in _WORD.findall(text):
            if len(word) < min_chars or not _is_letters(word):
                continue
            # ASCII words are unaffected by ftfy; only pay for the check when
            # the word contains non-ASCII characters (mojibake lives there).
            if not word.isascii() and not _survives_preprocessing(word, preprocessing):
                continue
            words.append(word)
        if not words:
            continue
        extra_texts.append(rng.choice(words))
        extra_targets.append(target)
    extra_texts, extra_targets = _filter_word_rows(
        extra_texts,
        extra_targets,
        min_dominance=min_dominance,
        max_freq=max_freq,
        rng=rng,
    )
    return texts + extra_texts, targets + extra_targets


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["text", "language"])
        writer.writeheader()
        writer.writerows(rows)


def text_key(text: str) -> str:
    text = text.casefold().translate(str.maketrans({"ł": "l"}))
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )
    return " ".join("".join(c if c.isalpha() else " " for c in text[:384]).split())
