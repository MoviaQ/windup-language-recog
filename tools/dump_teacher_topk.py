"""Dump top-k teacher probabilities for distillation (research E1.2).

Scores every row of one or more training CSVs with a fastText teacher
(GlotLID v4) and writes ``text_key,topk`` rows for
``train_model.py --teacher-csv`` (skeleton in worktree e12). Values are
log-probabilities per *our* class index, so ``softmax(logits / T)`` at
T=1 recovers the teacher distribution. Rows whose teacher top-k has no
mass on any of our labels are skipped (they train on plain CE).

Example (smoke test, 1000 rows):

    .venv/bin/python tools/dump_teacher_topk.py --teacher models/glotlid.bin \\
        --csv data/prepared_v3/train.csv --limit 1000 --output /tmp/teacher_smoke.csv

Full dump (overnight, ~14.9M rows, roughly an hour on one core):

    .venv/bin/python tools/dump_teacher_topk.py --teacher reports/teacher/glotlid_v4_small.bin \\
        --csv data/prepared_v3/train.csv --output reports/teacher/teacher_topk.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_label_noise import load_teacher  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dataset_utils import text_key  # noqa: E402


def load_inverse(mapping_path: Path, languages: list[str]) -> dict[str, str]:
    """GlotLID label -> our code (same convention as the audit tool)."""
    from audit_label_noise import load_mapping

    mapping = load_mapping(mapping_path, languages)
    inverse: dict[str, str] = {}
    for code, labels in mapping.items():
        for label in labels:
            inverse.setdefault(label, code)
    return inverse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, required=True,
                        help="fastText .bin teacher (e.g. GlotLID v4 small)")
    parser.add_argument("--csv", type=Path, action="append", required=True,
                        help="training CSV with text column; repeatable")
    parser.add_argument("--mapping", type=Path, default=ROOT / "data" / "glotlid_labels.json")
    parser.add_argument("--languages", type=Path, default=ROOT / "data" / "languages.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20,
                        help="raw teacher labels per row before mapping to our codes")
    parser.add_argument("--keep", type=int, default=5,
                        help="our-classes kept per row (by probability mass)")
    parser.add_argument("--limit", type=int, default=0,
                        help="score only the first N rows per file (0 = all)")
    parser.add_argument("--sample-rate", type=float, default=1.0,
                        help="keep this fraction of rows, drawn by a stable hash of "
                        "the text key (spreads across the file; 1.0 = all)")
    args = parser.parse_args(argv)
    if args.top_k < 1 or args.keep < 1 or args.limit < 0:
        parser.error("--top-k and --keep must be positive, --limit non-negative")
    if not 0 < args.sample_rate <= 1:
        parser.error("--sample-rate must be in (0, 1]")
    languages = json.loads(args.languages.read_text(encoding="utf-8"))
    index_of = {code: position for position, code in enumerate(languages)}
    inverse = load_inverse(args.mapping, languages)
    score, _ = load_teacher(args.teacher, args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows_in = rows_out = skipped = 0
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text_key", "topk"])
        writer.writeheader()
        for path in args.csv:
            with path.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    text = row.get("text") or ""
                    if not text.strip():
                        continue
                    rows_in += 1
                    if args.limit and rows_in > args.limit:
                        break
                    key = text_key(text)
                    if args.sample_rate < 1:
                        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
                        draw = int.from_bytes(digest, "little") % 1_000_000
                        if draw >= args.sample_rate * 1_000_000:
                            skipped += 1
                            continue
                    try:
                        labels, probabilities = score(text)
                    except Exception:  # noqa: BLE001 - one bad row must not kill a 15M-row dump
                        skipped += 1
                        continue
                    mass: dict[str, float] = defaultdict(float)
                    for label, probability in zip(labels, probabilities):
                        code = inverse.get(label)
                        if code is not None and probability > 0:
                            mass[code] += float(probability)
                    if not mass:
                        skipped += 1
                        continue
                    best = sorted(mass.items(), key=lambda item: -item[1])[: args.keep]
                    cell = json.dumps(
                        {index_of[code]: math.log(probability) for code, probability in best},
                        sort_keys=True,
                    )
                    writer.writerow({"text_key": key, "topk": cell})
                    rows_out += 1
                    if rows_in % 500000 == 0:
                        elapsed = time.perf_counter() - start
                        print(f"... {rows_in} rows in, {rows_out} out, "
                              f"{elapsed:.0f}s ({rows_in / elapsed:.0f} rows/s)", flush=True)
            if args.limit and rows_in >= args.limit:
                break
    elapsed = time.perf_counter() - start
    print(f"done: {rows_in} rows in, {rows_out} with teacher, {skipped} skipped, "
          f"{elapsed:.0f}s -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
