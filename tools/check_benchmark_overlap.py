"""Check an evaluation set for exact text overlap with a training corpus.

Published benchmarks sometimes share upstream data with training corpora
(CommonLID includes MADLAD-400 lines; our corpus uses MADLAD-400). This tool
measures how many evaluation lines are byte-identical after the shared
``text_key`` normalisation, so a suspiciously high score can be attributed or
cleared.

Example:

    .venv/bin/python tools/check_benchmark_overlap.py \
        --benchmark-dir reports/commonlid --corpus data/prepared_v3/train.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset_utils import text_key  # noqa: E402


def benchmark_keys(directory: Path) -> dict[str, str]:
    """text_key -> gold tag for every JSONL file in the directory."""
    keys: dict[str, str] = {}
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(row.get("text") or "")
            if not any(char.isalpha() for char in text):
                continue
            keys[text_key(text)] = str(row.get("tag") or row.get("language") or "")
    return keys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, action="append", required=True,
                        help="training CSV(s) with text,language; repeatable")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    keys = benchmark_keys(args.benchmark_dir)
    if not keys:
        raise SystemExit(f"No benchmark rows in {args.benchmark_dir}")
    hits: Counter = Counter()
    scanned = 0
    for path in args.corpus:
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                scanned += 1
                if text_key(row.get("text") or "") in keys:
                    hits[row.get("language") or "?"] += 1
    matched = sum(hits.values())
    report = {
        "benchmark_rows": len(keys),
        "corpus_rows_scanned": scanned,
        "exact_matches": matched,
        "share_of_benchmark": matched / len(keys),
        "by_corpus_label": dict(hits.most_common()),
    }
    print(f"benchmark rows: {len(keys)}; corpus rows scanned: {scanned}")
    print(f"exact text_key matches: {matched} ({matched / len(keys):.2%} of the benchmark)")
    print("by corpus label:", hits.most_common(15))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
