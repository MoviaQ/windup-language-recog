"""Per-label F1 gaps between two systems in an evaluate_flores report.

    python tools/compare_labels.py --report reports/m1/flores_devtest.json \
        --ours ours --other glotlid_v4_restricted --slice full \
        --output reports/m1/per_label_diff.csv

Prints the labels where ``ours`` is furthest behind and furthest ahead, and
writes every shared label to CSV. Only labels scored by both systems are
compared; a label one system cannot reach (e.g. a GlotLID-unreachable code) is
reported as skipped instead of counting as a 100-point gap.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def label_differences(report: dict, ours: str, other: str, slice_name: str) -> list[dict]:
    """One row per gold label scored by both systems, sorted by F1 difference."""
    left = report["systems"][ours][slice_name]["per_language"]
    right = report["systems"][other][slice_name]["per_language"]
    shared = sorted(set(left) & set(right))
    if not shared:
        raise ValueError(f"{ours} and {other} share no scored labels in {slice_name!r}")
    rows = []
    for code in shared:
        ours_f1, other_f1 = left[code]["f1"], right[code]["f1"]
        rows.append(
            {
                "label": code,
                "support": left[code]["support"],
                "ours_f1": ours_f1,
                "other_f1": other_f1,
                "difference": ours_f1 - other_f1,
            }
        )
    rows.sort(key=lambda row: row["difference"])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ours", default="ours")
    parser.add_argument("--other", required=True)
    parser.add_argument("--slice", dest="slice_name", default="full")
    parser.add_argument("--top", type=int, default=10, help="rows shown on each side")
    parser.add_argument("--output", type=Path, help="write every shared label here as CSV")
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = label_differences(report, args.ours, args.other, args.slice_name)
    behind, ahead = rows[: args.top], rows[-args.top :][::-1]
    print(f"shared labels: {len(rows)}; macro F1 gap: {100 * sum(r['difference'] for r in rows) / len(rows):+.2f} pp")
    print(f"| label | support | ours | {args.other} | difference (pp) |")
    print("|---|---:|---:|---:|---:|")
    for row in behind + ahead:
        print(
            f"| {row['label']} | {row['support']} | {100 * row['ours_f1']:.2f} | "
            f"{100 * row['other_f1']:.2f} | {100 * row['difference']:+.2f} |"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in reversed(rows):
                writer.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
