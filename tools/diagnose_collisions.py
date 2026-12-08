"""E0.3 (frequency version): bucket-collision diagnosis for the v23 encoding.

Compares *feature strings* (n-gram text / word text) against the buckets
assigned by ``language_detector.encode`` and reports, on a sample of
``data/prepared_v3/train.csv``:

- how many distinct features vs. used buckets (collision count),
- what share of collisions mixes words with n-grams (type breakdown),
- top 20 most frequent features that sit in a colliding bucket.

Frequency-weighted: occurrence counts are what the model sees, i.e. word
occurrences are multiplied by ``word_repeat`` (v23 uses 4), exactly as
``encode()`` emits them into the EmbeddingBag.

Bucket mapping reuses ``encode()``'s hash formulas verbatim; a
feature->bucket cache only avoids re-hashing identical strings.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# v23 release config: EmbeddingBag 131072 x 64, n-grams 1-5 + words.
BUCKETS = 131072
NGRAMS = (1, 2, 3, 4, 5)
WORD_REPEAT = 4
PREPROCESSING = "ticket_v2"


def _bucket_ngram(piece: str, buckets: int) -> int:
    return int.from_bytes(hashlib.blake2b(piece.encode(), digest_size=8).digest(), "little") % buckets


def _bucket_word(word: str, buckets: int) -> int:
    return int.from_bytes(hashlib.blake2b(("\x00W" + word).encode(), digest_size=8).digest(), "little") % buckets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/prepared_v3/train.csv"))
    parser.add_argument("--max-rows", type=int, default=200_000)
    parser.add_argument("--buckets", type=int, default=BUCKETS)
    parser.add_argument("--word-repeat", type=int, default=WORD_REPEAT)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    if PREPROCESSING == "ticket_v2":
        from ticket_text import normalize_ticket_text
    else:  # pragma: no cover - config constant, kept for parity with encode()
        raise ValueError(f"Unknown preprocessing: {PREPROCESSING}")

    buckets = args.buckets
    ngram_cache: dict[str, int] = {}
    word_cache: dict[str, int] = {}

    # bucket -> set of distinct feature keys ("n:<text>" / "w:<word>")
    bucket_features: dict[int, set[str]] = {}
    # feature key -> occurrence count (model-visible, i.e. words x word_repeat)
    feature_counts: Counter[str] = Counter()
    n_rows = 0
    n_skipped = 0
    total_occurrences = 0

    with args.csv.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if n_rows - n_skipped >= args.max_rows:
                break
            n_rows += 1
            text = normalize_ticket_text(row["text"])
            text = unicodedata.normalize("NFC", text).lower().strip()
            if not any(char.isalpha() for char in text):
                n_skipped += 1
                continue
            text = " " + text + " "
            feats: list[tuple[int, str]] = []
            for n in NGRAMS:
                for i in range(len(text) - n + 1):
                    piece = text[i : i + n]
                    bucket = ngram_cache.get(piece)
                    if bucket is None:
                        bucket = _bucket_ngram(piece, buckets)
                        ngram_cache[piece] = bucket
                    feats.append((bucket, "n:" + piece))
            words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text, flags=re.UNICODE)
            for word in words:
                bucket = word_cache.get(word)
                if bucket is None:
                    bucket = _bucket_word(word, buckets)
                    word_cache[word] = bucket
                key = "w:" + word
                feats.extend([(bucket, key)] * args.word_repeat)
            for bucket, key in feats:
                members = bucket_features.get(bucket)
                if members is None:
                    bucket_features[bucket] = {key}
                else:
                    members.add(key)
                feature_counts[key] += 1
            total_occurrences += len(feats)

    n_distinct = len(feature_counts)
    n_used_buckets = len(bucket_features)
    colliding = {b: m for b, m in bucket_features.items() if len(m) > 1}
    n_colliding_buckets = len(colliding)

    ngram_distinct = sum(1 for k in feature_counts if k.startswith("n:"))
    word_distinct = n_distinct - ngram_distinct

    # Type breakdown of colliding buckets.
    ngram_only = word_only = mixed = 0
    mixed_occ = colliding_occ = 0
    for members in colliding.values():
        has_w = any(m.startswith("w:") for m in members)
        has_n = any(m.startswith("n:") for m in members)
        if has_w and has_n:
            mixed += 1
            mixed_occ += sum(feature_counts[m] for m in members)
        elif has_n:
            ngram_only += 1
        else:
            word_only += 1
        colliding_occ += sum(feature_counts[m] for m in members)

    print(f"rows examined: {n_rows} (skipped letterless: {n_skipped})")
    print(f"total feature occurrences (model-visible, words x{args.word_repeat}): {total_occurrences}")
    print(f"distinct features: {n_distinct} (n-grams: {ngram_distinct}, words: {word_distinct})")
    print(f"buckets used: {n_used_buckets} / {buckets} ({100 * n_used_buckets / buckets:.1f}%)")
    print(f"colliding buckets (>1 distinct feature): {n_colliding_buckets} "
          f"({100 * n_colliding_buckets / n_used_buckets:.2f}% of used)")
    print(f"occurrences landing in colliding buckets: {colliding_occ} "
          f"({100 * colliding_occ / total_occurrences:.2f}% of all)")
    print("colliding-bucket types: "
          f"mixed word<->n-gram: {mixed} ({100 * mixed / n_colliding_buckets:.1f}%), "
          f"n-gram-only: {ngram_only} ({100 * ngram_only / n_colliding_buckets:.1f}%), "
          f"word-only: {word_only} ({100 * word_only / n_colliding_buckets:.1f}%)")
    print(f"occurrences in mixed buckets: {mixed_occ} "
          f"({100 * mixed_occ / total_occurrences:.2f}% of all, "
          f"{100 * mixed_occ / colliding_occ:.1f}% of colliding)")

    # Top-N most frequent features that share their bucket with another feature.
    colliding_keys = {m for members in colliding.values() for m in members}
    top = [k for k, _ in feature_counts.most_common() if k in colliding_keys][: args.top]
    # Reverse index feature -> bucket for the report.
    key_bucket = {m: b for b, members in colliding.items() for m in members}
    print(f"\ntop {args.top} most frequent features in colliding buckets:")
    for rank, key in enumerate(top, 1):
        bucket = key_bucket[key]
        members = colliding[bucket]
        others = sorted(((feature_counts[m], m) for m in members if m != key), reverse=True)[:3]
        others_s = ", ".join(f"{m!r}x{c}" for c, m in others)
        print(f"{rank:2d}. {key!r} x{feature_counts[key]} -> bucket {bucket} "
              f"({len(members)} features; top co-residents: {others_s})")


if __name__ == "__main__":
    main()
