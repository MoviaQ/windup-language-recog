"""Group metric bs+hr on FLORES devtest (reporting only).

Product decision 2026-12-04: a bs<->hr swap counts as a group-level result,
not two errors. This script reports standard raw accuracy alongside accuracy
with the rule "gold bs + predicted hr (and vice versa) = correct".

It never fits or selects anything: devtest is reporting-only. It reuses an
existing v23 devtest report with per-item predictions when one is present in
reports/v23/ or reports/release/; otherwise it runs inference on the FLORES
devtest full sentences for bos_Latn (bs) and hrv_Latn (hr) -- 1012 + 1012 =
2024 texts -- with the bundled model.npz (v23).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GROUP = {"bs", "hr"}
GOLD_FILES = {"bs": "bos_Latn", "hr": "hrv_Latn"}
FLORES_DIR = ROOT / "data" / "raw_audit" / "flores200_dataset"
MODEL = ROOT / "model.npz"
REPORT_GLOBS = ["reports/v23/flores_devtest*.json", "reports/release/flores_devtest*.json"]


def group_correct(gold: str, pred: str) -> bool:
    """Standard match, or a bs<->hr swap inside the group."""
    return pred == gold or (gold in GROUP and pred in GROUP)


def summarize(pairs: list[tuple[str, str]]) -> dict:
    total = len(pairs)
    raw_ok = sum(1 for g, p in pairs if p == g)
    group_ok = sum(1 for g, p in pairs if group_correct(g, p))
    bs_to_hr = sum(1 for g, p in pairs if g == "bs" and p == "hr")
    hr_to_bs = sum(1 for g, p in pairs if g == "hr" and p == "bs")
    bs_n = sum(1 for g, _ in pairs if g == "bs")
    hr_n = sum(1 for g, _ in pairs if g == "hr")
    return {
        "texts": total,
        "raw_accuracy": raw_ok / total,
        "group_accuracy": group_ok / total,
        "bs_texts": bs_n,
        "hr_texts": hr_n,
        "bs_predicted_hr": bs_to_hr,
        "hr_predicted_bs": hr_to_bs,
    }


def load_jsonl_pairs(path: Path) -> list[tuple[str, str]]:
    """Pairs from the per-item predictions file evaluate_flores writes."""
    pairs: list[tuple[str, str]] = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        gold, pred = row.get("gold"), row.get("ours")
        if gold in GROUP and isinstance(pred, str):
            pairs.append((gold, pred))
    return pairs


def sibling_predictions(json_path: Path) -> Path | None:
    """evaluate_flores writes <report>.json next to <report>.jsonl."""
    candidate = json_path.with_suffix(".jsonl")
    return candidate if candidate.is_file() else None


def load_report_pairs() -> tuple[str, list[tuple[str, str]]] | None:
    """Return (path, pairs) from an existing devtest report, if it has per-item data."""
    for pattern in REPORT_GLOBS:
        for path in sorted(glob.glob(str(ROOT / pattern))):
            try:
                doc = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            jsonl = sibling_predictions(Path(path))
            if jsonl is not None:
                pairs = load_jsonl_pairs(jsonl)
                if pairs:
                    return str(jsonl), pairs
            rows = doc.get("items") or doc.get("predictions")
            if not isinstance(rows, list) or not rows:
                continue
            pairs = []
            for row in rows:
                if not isinstance(row, dict):
                    break
                gold = row.get("gold")
                pred = row.get("ours") or row.get("pred") or row.get("prediction")
                if gold in GROUP and isinstance(pred, str):
                    pairs.append((gold, pred))
            else:
                if pairs:
                    return path, pairs
    return None


def run_fresh_pairs() -> tuple[str, list[tuple[str, str]]]:
    from language_detector import LanguageDetector

    detector = LanguageDetector(MODEL)
    pairs: list[tuple[str, str]] = []
    for code, flores_code in sorted(GOLD_FILES.items()):
        path = FLORES_DIR / "devtest" / f"{flores_code}.devtest"
        texts = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
        assert len(texts) == 1012, f"{path}: {len(texts)} lines, expected 1012"
        preds = detector.predict_many(texts)
        pairs.extend(zip([code] * len(texts), preds))
    return "fresh inference on FLORES devtest full sentences (bos_Latn + hrv_Latn)", pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path,
                        help="per-item predictions JSONL from evaluate_flores "
                        "--predictions-out (default: auto-detect, else fresh inference)")
    args = parser.parse_args()
    if args.predictions is not None:
        source, pairs = str(args.predictions), load_jsonl_pairs(args.predictions)
        if not pairs:
            raise SystemExit(f"No bs/hr rows in {args.predictions}")
    else:
        found = load_report_pairs()
        if found is not None:
            source, pairs = found
        else:
            source, pairs = run_fresh_pairs()
    stats = summarize(pairs)
    print(f"source: {source}")
    print(f"texts: {stats['texts']} (bs={stats['bs_texts']}, hr={stats['hr_texts']})")
    print(f"raw accuracy (standard):        {100 * stats['raw_accuracy']:.2f}%")
    print(f"group accuracy (bs/hr as one):  {100 * stats['group_accuracy']:.2f}%")
    print(f"delta: +{100 * (stats['group_accuracy'] - stats['raw_accuracy']):.2f} pp")
    print(f"bs predicted as hr: {stats['bs_predicted_hr']}/{stats['bs_texts']}")
    print(f"hr predicted as bs: {stats['hr_predicted_bs']}/{stats['hr_texts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
