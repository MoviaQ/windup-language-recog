"""Why does the model answer ``und``? Refusal reasons of the stored acceptance policy.

Kanban U1. This tool fits nothing and proposes no threshold. For each text it
runs ``LanguageDetector.decide`` (the same decision as ``predict_details``)
and counts, per source:

  * refusals by the exact set of unmet conditions (``low_confidence``,
    ``low_margin``, both, lexical gates, ensemble disagreement);
  * refusals whose confidence is at least 0.80 / 0.90 / 0.95;
  * refusals whose raw top-1 was right (the coverage the gate gives up),
    per gold language and per evidence length group;
  * letterless texts, which predict_details refuses with ValueError.

The report holds aggregates only: no text, no per-row records.

FLORES ``dev`` is the data the v23 policy was fitted on, so its numbers are
in-sample. FLORES ``devtest`` and CommonLID are reporting-only: describe them,
never choose a threshold from them (kanban U4/U5).

Example:

    .venv/bin/python tools/diagnose_und.py --model model.npz \\
        --flores-dir data/raw_audit/flores200_dataset --flores-split dev \\
        --flores-split devtest --commonlid-dir reports/commonlid \\
        --workers 4 --output reports/und_diagnosis_v23.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIDENCE_LEVELS = (0.80, 0.90, 0.95)
POLICY_GATES = (
    "temperature",
    "min_confidence",
    "min_confidence_by_language",
    "min_confidence_by_language_and_length",
    "min_margin_by_length",
    "ambiguous_single_words",
    "single_word_language",
)

_DETECTOR = None


def _init(model_path: str) -> None:
    global _DETECTOR
    from language_detector import LanguageDetector

    _DETECTOR = LanguageDetector(model_path)


def _decide(text: str) -> dict[str, Any] | None:
    """Aggregate-ready fields of one decision; None for a letterless text."""
    try:
        decision = _DETECTOR.decide(text)
    except ValueError:
        return None
    return {
        "best": decision.details["best_language"],
        "confidence": decision.details["confidence"],
        "reasons": decision.reasons,
        "length_group": decision.length_group,
    }


def run_decisions(model: Path, texts: list[str], workers: int) -> list[dict[str, Any] | None]:
    if workers <= 1:
        _init(str(model))
        return [_decide(text) for text in texts]
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(model),)) as pool:
        return pool.map(_decide, texts, chunksize=512)


def _breakdown(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for row in rows:
        cell = table.setdefault(row[key], {"texts": 0, "refused": 0, "refused_raw_correct": 0})
        cell["texts"] += 1
        if row["reasons"]:
            cell["refused"] += 1
            cell["refused_raw_correct"] += row["best"] == row["gold"]
    return dict(sorted(table.items()))


def summarize(rows: list[dict[str, Any]], letterless: int) -> dict[str, Any]:
    """Counts over decided rows (gold, best, confidence, reasons, length_group)."""
    refused = [row for row in rows if row["reasons"]]
    return {
        "texts": len(rows),
        "letterless": letterless,
        "accepted": len(rows) - len(refused),
        "refused": len(refused),
        "refused_raw_correct": sum(row["best"] == row["gold"] for row in refused),
        "refused_by_reasons": dict(Counter("+".join(row["reasons"]) for row in refused).most_common()),
        "refused_with_confidence_at_least": {
            f"{level:.2f}": sum(row["confidence"] >= level for row in refused) for level in CONFIDENCE_LEVELS
        },
        "by_length_group": _breakdown(rows, "length_group"),
        "by_gold_language": _breakdown(rows, "gold"),
    }


def policy_summary(calibration: dict[str, Any]) -> dict[str, Any]:
    """The stored gates; a gate this checkpoint lacks is named, not dropped."""
    return {gate: calibration.get(gate, "not present") for gate in POLICY_GATES}


def diagnose(model: Path, texts: list[str], golds: list[str], workers: int,
             slices: dict[str, list[int]] | None = None) -> dict[str, Any]:
    decisions = run_decisions(model, texts, workers)
    rows = [{**decision, "gold": gold} for decision, gold in zip(decisions, golds) if decision is not None]
    letterless = sum(decision is None for decision in decisions)
    report = summarize(rows, letterless)
    if slices:
        report["by_slice"] = {}
        for name, indices in slices.items():
            picked = [decisions[i] for i in indices]
            sliced = [{**d, "gold": golds[i]} for d, i in zip(picked, indices) if d is not None]
            report["by_slice"][name] = summarize(sliced, sum(d is None for d in picked))
    return report


def flores_source(flores_dir: Path, split: str, languages: list[str]):
    from tools.evaluate_flores import build_items

    items = build_items(flores_dir, split, languages)
    slices: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        slices.setdefault(item["variant"], []).append(index)
    return [item["text"] for item in items], [item["gold"] for item in items], slices


def commonlid_source(data_dir: Path, languages: list[str], label_map: Path):
    from tools.evaluate_commonlid import build_label_inverse, load_rows

    labels = json.loads(label_map.read_text(encoding="utf-8"))["labels"]
    rows, skipped_tags, letterless = load_rows(data_dir, build_label_inverse(languages, labels))
    extra = {"letterless_before_model": letterless, "skipped_out_of_label_set": sum(skipped_tags.values())}
    return [text for text, _ in rows], [code for _, code in rows], extra


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "model.npz")
    parser.add_argument("--flores-dir", type=Path)
    parser.add_argument("--flores-split", action="append", choices=("dev", "devtest"), default=[])
    parser.add_argument("--commonlid-dir", type=Path)
    parser.add_argument("--label-map", type=Path, default=ROOT / "data" / "glotlid_labels.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.flores_split and args.flores_dir is None:
        parser.error("--flores-split needs --flores-dir")
    if not args.flores_split and args.commonlid_dir is None:
        parser.error("give at least one --flores-split or --commonlid-dir")

    from language_detector import LanguageDetector
    from tools.evaluate_flores import file_sha256, git_state

    detector = LanguageDetector(args.model)
    report: dict[str, Any] = {
        "tool": "tools/diagnose_und.py",
        "model": str(args.model),
        "model_sha256": file_sha256(args.model),
        "git": git_state(),
        "policy": policy_summary(detector.calibration),
        "sources": {},
    }
    for split in args.flores_split:
        texts, golds, slices = flores_source(args.flores_dir, split, detector.languages)
        result = diagnose(args.model, texts, golds, args.workers, slices)
        result["status"] = "in-sample (policy fitting data)" if split == "dev" else "reporting-only"
        report["sources"][f"flores_{split}"] = result
    if args.commonlid_dir is not None:
        texts, golds, extra = commonlid_source(args.commonlid_dir, detector.languages, args.label_map)
        result = diagnose(args.model, texts, golds, args.workers)
        report["sources"]["commonlid"] = {**result, **extra, "status": "reporting-only"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, source in report["sources"].items():
        print(f"{name}: texts={source['texts']} refused={source['refused']} "
              f"raw-correct among refused={source['refused_raw_correct']} "
              f"reasons={source['refused_by_reasons']} "
              f"conf>=.80/.90/.95={list(source['refused_with_confidence_at_least'].values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
