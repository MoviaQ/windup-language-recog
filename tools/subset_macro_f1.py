"""Macro F1 per label group from an evaluate_flores report.

A report scores every gold label of the run; when the run covers more labels
than a comparison (the 100-code model, the labels GlotLID can reach), the
headline macro F1 mixes populations. This tool recomputes macro F1 from the
stored per-language rows, so every number in the docs comes from one report.

    python tools/subset_macro_f1.py --report reports/m1/flores_devtest.json \
        --group old=data/languages.json --group new=reports/m1/new_labels.json \
        --slice full --slice len<=20

Groups are JSON label lists; ``all`` means every gold label in the report.
Labels absent from the report (no gold items in that slice) are reported as
missing instead of silently shrinking the group.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]


def load_group(spec: str) -> tuple[str, list[str] | None]:
    """``all`` or ``name=path.json`` -> (name, labels or None for all)."""
    if spec == "all":
        return "all", None
    name, separator, path = spec.partition("=")
    if not separator or not name or not path:
        raise ValueError(f"--group expects all or NAME=PATH, got {spec!r}")
    labels = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(labels, list) or not all(isinstance(code, str) for code in labels):
        raise ValueError(f"{path}: expected a JSON list of label strings")
    return name, labels


def subset_macro_f1(report: dict, system: str, slice_name: str,
                    labels: Iterable[str] | None) -> dict:
    """Macro F1 over one label group; ``labels=None`` means all gold labels."""
    entry = report["systems"][system].get(slice_name)
    if entry is None:
        raise ValueError(f"report has no slice {slice_name!r} for {system}")
    per_language = entry["per_language"]
    selected = sorted(per_language) if labels is None else sorted(set(labels))
    missing = [code for code in selected if code not in per_language]
    present = [code for code in selected if code in per_language]
    if not present:
        raise ValueError(f"group has no scored labels in slice {slice_name!r}")
    macro_f1 = sum(per_language[code]["f1"] for code in present) / len(present)
    supports = [per_language[code]["support"] for code in present]
    return {
        "labels": len(present),
        "missing": missing,
        "texts": sum(supports),
        "macro_f1": macro_f1,
        "min_f1": min(per_language[code]["f1"] for code in present),
        "max_f1": max(per_language[code]["f1"] for code in present),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True,
                        help="JSON written by tools/evaluate_flores.py")
    parser.add_argument("--group", action="append", default=[],
                        help="all, or NAME=PATH to a JSON label list; repeatable")
    parser.add_argument("--slice", action="append", default=[],
                        help="slice name; repeatable; default: every slice in the report")
    parser.add_argument("--system", action="append", default=[],
                        help="system name; repeatable; default: every system")
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    groups = [load_group(spec) for spec in (args.group or ["all"])]
    systems = args.system or list(report["systems"])
    slices = args.slice or list(report["systems"][systems[0]])
    print("| system | group | labels | texts | macro F1 | worst | best |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for system in systems:
        for name, labels in groups:
            for slice_name in slices:
                result = subset_macro_f1(report, system, slice_name, labels)
                missing = f" (missing {len(result['missing'])})" if result["missing"] else ""
                print(f"| {system} | {name}{missing} | {result['labels']} | {result['texts']} | "
                      f"{100 * result['macro_f1']:.2f} | {100 * result['min_f1']:.1f} | "
                      f"{100 * result['max_f1']:.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
