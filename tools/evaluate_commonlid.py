"""Evaluate a checkpoint on CommonLID (web-domain LID benchmark).

CommonLID is evaluation-only (Common Crawl Terms of Use); nothing here reads
it for training. Coverage is restricted to the model's label set: lines whose
gold tag is not one of our codes are skipped and counted, so the headline
number is "accuracy on the web subset we can name", not the full benchmark.

Tags in the JSONL files are ISO 639-3 without script (``eng``); our codes are
ISO 639-1, so the GlotLID label map (``data/glotlid_labels.json``) provides
the inverse mapping.

Example:

    .venv/bin/python tools/evaluate_commonlid.py --model model.npz \\
        --data-dir reports/commonlid --output reports/commonlid/v23.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# CommonLID tags use ISO 639-3 macrolanguage codes for some languages whose
# GlotLID labels name a specific member (Malay is ``zsm``, Arabic ``arb``).
# Without these aliases 52k lines (28k Malay, 16k Arabic) were skipped and
# the reported accuracy was computed on a skewed subset.
MACROLANGUAGE_ALIASES = {
    "msa": "ms",
    "ara": "ar",
    "swa": "sw",
    "mlg": "mg",
    "orm": "om",
    "est": "et",
}


def build_label_inverse(languages: list[str], label_map: dict) -> dict[str, str]:
    """Gold tag -> our code, from GlotLID label stems plus macrolanguage aliases."""
    language_set = set(languages)
    inverse: dict[str, str] = {}
    for code, labels in label_map.items():
        if code not in language_set:
            continue
        for label in labels:
            inverse.setdefault(label.split("_")[0], code)
    for tag, code in MACROLANGUAGE_ALIASES.items():
        if code in language_set:
            inverse.setdefault(tag, code)
    return inverse


@dataclass
class CommonLIDRows:
    """(text, code) rows mapped to our labels, with what was left out and why."""

    rows: list[tuple[str, str]] = field(default_factory=list)
    skipped_tags: Counter = field(default_factory=Counter)
    letterless: int = 0
    malformed: int = 0


def load_rows(data_dir: Path, inverse: dict[str, str], limit_per_language: int = 0) -> CommonLIDRows:
    """Read every ``*-commonlid.jsonl`` file; raises ValueError when nothing is evaluable."""
    files = sorted(data_dir.glob("*-commonlid.jsonl"))
    if not files:
        raise ValueError(f"No CommonLID files in {data_dir}")
    loaded = CommonLIDRows()
    per_language_seen: Counter = Counter()
    for path in files:
        with path.open(encoding="utf-8") as stream:
            lines = [line.strip() for line in stream]
        for line in lines:
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                loaded.malformed += 1
                continue
            tag = str(row.get("tag") or "")
            code = inverse.get(tag)
            if code is None:
                loaded.skipped_tags[tag] += 1
                continue
            if limit_per_language:
                if per_language_seen[code] >= limit_per_language:
                    continue
                per_language_seen[code] += 1
            text = str(row.get("text") or "")
            if not any(char.isalpha() for char in text):
                loaded.letterless += 1
                continue
            loaded.rows.append((text, code))
    if not loaded.rows:
        raise ValueError(f"No evaluable rows in {data_dir} after label mapping.")
    return loaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "model.npz")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "reports" / "commonlid")
    parser.add_argument("--languages", type=Path, default=ROOT / "data" / "languages.json")
    parser.add_argument("--label-map", type=Path, default=ROOT / "data" / "glotlid_labels.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit-per-language", type=int, default=0)
    parser.add_argument(
        "--acceptance",
        action="store_true",
        help="apply the stored und policy (predict_details) and report coverage "
        "and accepted precision instead of raw top-1 only",
    )
    args = parser.parse_args(argv)

    from language_detector import LanguageDetector

    document = json.loads(args.languages.read_text(encoding="utf-8"))
    languages = list(document) if isinstance(document, dict) else list(document)
    label_map = json.loads(args.label_map.read_text(encoding="utf-8"))["labels"]
    inverse = build_label_inverse(languages, label_map)

    try:
        loaded = load_rows(args.data_dir, inverse, args.limit_per_language)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    rows, skipped_tags, letterless = loaded.rows, loaded.skipped_tags, loaded.letterless
    detector = LanguageDetector(args.model)
    predictions: list[str | None] = []
    unscoreable = 0
    accepted_flags: list[bool] = []
    texts = [text for text, _ in rows]
    if args.acceptance:
        for text in texts:
            try:
                details = detector.predict_details(text)
            except ValueError:
                predictions.append(None)
                accepted_flags.append(False)
                continue
            predictions.append(str(details["best_language"]))
            accepted_flags.append(details["language"] != "und")
        scored = [index for index, value in enumerate(predictions) if value is not None]
        unscoreable = len(predictions) - len(scored)
        rows = [rows[index] for index in scored]
        predictions = [predictions[index] for index in scored]
        accepted_flags = [accepted_flags[index] for index in scored]
    else:
        for start in range(0, len(texts), 256):
            chunk = texts[start : start + 256]
            try:
                predictions.extend(detector.predict_many(chunk, batch_size=256))
            except ValueError:
                # One row can become letterless after ticket cleanup; isolate it.
                for text in chunk:
                    try:
                        predictions.append(detector.predict(text))
                    except ValueError:
                        predictions.append(None)
        unscoreable = sum(1 for value in predictions if value is None)
        scored = [(row, predicted) for row, predicted in zip(rows, predictions) if predicted is not None]
        rows = [row for row, _ in scored]
        predictions = [predicted for _, predicted in scored]
    correct = Counter()
    total = Counter()
    predicted_counts = Counter()
    for (text, gold), predicted in zip(rows, predictions):
        total[gold] += 1
        predicted_counts[predicted] += 1
        if predicted == gold:
            correct[gold] += 1
    overall = sum(correct.values()) / len(rows)
    per_language = {}
    for code in sorted(total):
        precision = correct[code] / predicted_counts[code] if predicted_counts[code] else 0.0
        recall = correct[code] / total[code]
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_language[code] = {
            "lines": total[code],
            "accuracy": recall,
            "precision": precision,
            "f1": f1,
        }
    macro = sum(value["accuracy"] for value in per_language.values()) / len(per_language)
    macro_f1 = sum(value["f1"] for value in per_language.values()) / len(per_language)
    report = {
        "model": str(args.model),
        "rows_evaluated": len(rows),
        "labels_covered": len(per_language),
        "accuracy": overall,
        "macro_accuracy": macro,
        "macro_f1": macro_f1,
        "bad_lines_after_cleanup": unscoreable,
        "letterless_lines": letterless,
        "malformed_lines": loaded.malformed,
        "skipped_out_of_label_set": sum(skipped_tags.values()),
        "top_skipped_tags": dict(skipped_tags.most_common(20)),
        "per_language": per_language,
    }
    if args.acceptance:
        accepted_by_language = Counter(
            gold for (_, gold), accepted in zip(rows, accepted_flags) if accepted
        )
        for code, stats in per_language.items():
            stats["accepted_coverage"] = accepted_by_language[code] / stats["lines"]
        accepted_total = sum(accepted_flags)
        accepted_correct = sum(
            1 for (_, gold), predicted, accepted in zip(rows, predictions, accepted_flags)
            if accepted and predicted == gold
        )
        report["acceptance"] = {
            "coverage": accepted_total / len(rows),
            "accepted_precision": accepted_correct / accepted_total if accepted_total else 0.0,
            "accepted_errors": accepted_total - accepted_correct,
        }
    print(f"rows: {len(rows)} over {len(per_language)} labels; "
          f"accuracy {overall:.4f}, macro accuracy {macro:.4f}, macro F1 {macro_f1:.4f}; "
          f"skipped {sum(skipped_tags.values())} lines outside the label set")
    if args.acceptance:
        acc = report["acceptance"]
        print(f"acceptance: coverage {acc['coverage']:.4f}, "
              f"accepted precision {acc['accepted_precision']:.4f}, "
              f"errors {acc['accepted_errors']}")
    worst = sorted(per_language.items(), key=lambda item: item[1]["accuracy"])[:10]
    for code, stats in worst:
        print(f"  {code}: {stats['accuracy']:.3f} on {stats['lines']} lines")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
