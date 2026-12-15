"""Paired comparison of two checkpoints on identical FLORES-200 items.

Both inputs are prediction JSONL files written by
``tools/evaluate_flores.py --predictions-out``. The tool checks that they cover
the same items with the same gold labels, rebuilds the usual length slices from
the FLORES split, and reports the paired accuracy difference with a bootstrap
over sentences and McNemar's test, reusing ``paired_comparison`` so the numbers
match the ones published in ``docs/experiments.md``.

Use it for an A/B after both checkpoints were selected on FLORES dev.
Devtest is reporting-only: run each checkpoint once there, then compare.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_flores import build_items, paired_comparison, slice_items

ROOT = Path(__file__).resolve().parents[1]


def load_predictions(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            item_id = row.get("id")
            if not item_id:
                raise ValueError(f"{path}:{line_number} has no id")
            if item_id in rows:
                raise ValueError(f"{path}:{line_number} repeats id {item_id}")
            rows[item_id] = row
    return rows


def compare(
    golds: Sequence[str],
    ours: Sequence[str],
    other: Sequence[str],
    groups: Sequence[str],
    slices: dict[str, list[int]],
    *,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-slice paired difference (ours - other) on aligned item lists."""
    return {
        name: paired_comparison(
            list(golds),
            list(ours),
            list(other),
            indices,
            list(groups),
            resamples=resamples,
            seed=seed,
        )
        for name, indices in slices.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, required=True, help="prediction JSONL for the new checkpoint (B)")
    parser.add_argument("--other", type=Path, required=True, help="prediction JSONL for the baseline (A)")
    parser.add_argument("--flores-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "devtest"), default="devtest")
    parser.add_argument("--extra-variants", action="store_true")
    parser.add_argument("--languages", type=Path, default=ROOT / "data/languages.json")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    languages = list(json.loads(args.languages.read_text(encoding="utf-8")))
    items = build_items(args.flores_dir, args.split, languages, variants=args.extra_variants)
    slices = slice_items(items)
    ours = load_predictions(args.ours)
    other = load_predictions(args.other)

    expected = [item["id"] for item in items]
    missing_ours = [item_id for item_id in expected if item_id not in ours]
    missing_other = [item_id for item_id in expected if item_id not in other]
    if missing_ours or missing_other:
        parser.error(
            f"predictions do not cover this split: {len(missing_ours)} missing in "
            f"--ours, {len(missing_other)} in --other (wrong --split or --extra-variants?)"
        )

    golds = [item["gold"] for item in items]
    groups = [item["id"].rsplit(":", 1)[0] for item in items]
    ours_labels = [ours[item_id]["ours"] for item_id in expected]
    other_labels = [other[item_id]["ours"] for item_id in expected]
    mismatched = [item_id for item_id in expected if ours[item_id]["gold"] != other[item_id]["gold"]]
    if mismatched:
        parser.error(f"{len(mismatched)} items disagree on the gold label")

    result = compare(
        golds,
        ours_labels,
        other_labels,
        groups,
        slices,
        resamples=args.resamples,
        seed=args.seed,
    )
    report = {
        "meta": {
            "split": args.split,
            "ours": str(args.ours),
            "other": str(args.other),
            "items": len(items),
            "difference": "ours - other (percentage points)",
            "resampled_unit": "FLORES sentence (all its prefixes together)",
        },
        "slices": result,
    }
    print(f"{'slice':10} {'diff pp':>8} {'95% CI':>18} {'ours/other only':>16} {'p':>10}")
    for name, entry in result.items():
        low, high = entry["ci95"]
        print(
            f"{name:10} {entry['accuracy_difference'] * 100:+8.2f} "
            f"{low * 100:+8.2f}..{high * 100:+6.2f} "
            f"{entry['ours_only_correct']:7}/{entry['other_only_correct']:<7} "
            f"{entry['mcnemar_p']:10.2g}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
