"""Single deterministic confidence-threshold fit (stdlib only at import).

ONE algorithm, fixed upfront, no variant search: for each predicted-language
x code_group cell in {en,es,bg} x {short,long}, consider only rows blocked by
nothing except possibly confidence. Lower the cell threshold exclusively to
the lowest confidence among correct NEW (withheld, best == true) rows that
is STRICTLY above the confidence of every wrong NEW row in that eligible
set, and below the current threshold. No correct recoveries -> keep the
original threshold. All true labels veto (not just en/es/bg).

Float semantics: fitted values are EXACT observed confidences (torch
float32 round-tripped exactly through JSON). The gate blocks on
`confidence < threshold`, so a row with confidence equal to the fitted
threshold is accepted; no invented epsilon is added or subtracted.
"""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys as _sys
if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))

from diagnostics.v21_diagnostics import resolve_effective_threshold

TARGET_LANGS = ("en", "es", "bg")
CELL_GROUPS = ("short", "long")


def eligible_rows(records, languages=TARGET_LANGS):
    """Rows whose ONLY possible blockade is confidence, in a target cell.

    Pure function. Rows blocked by any other gate are excluded entirely:
    they count neither as recoveries nor as vetoes.
    """
    out = []
    for record in records:
        if record.get("best") not in languages:
            continue
        if record.get("code_group") not in CELL_GROUPS:
            continue
        blocks = record.get("blocks") or {}
        if any(v for k, v in blocks.items() if k != "confidence"):
            continue
        out.append(record)
    return out


def fit_cell(rows, current_threshold):
    """Fitted threshold for one cell, or None to keep the original.

    Pure function. Only currently-withheld rows with no non-confidence
    blockade participate; accepted rows are ignored (a lower threshold can
    never un-accept them), and rows blocked by other gates count neither as
    recoveries nor as vetoes. Returns the minimum correct confidence
    strictly above every wrong confidence, or None when no correct row
    qualifies (including tie-only cases).
    """
    clean = [r for r in rows
             if not any(v for k, v in (r.get("blocks") or {}).items()
                        if k != "confidence")]
    withheld = [r for r in clean if r.get("predicted") == "und"]
    correct = [r["confidence"] for r in withheld if r.get("best") == r.get("true_language")]
    wrong = [r["confidence"] for r in withheld if r.get("best") != r.get("true_language")]
    if not correct:
        return None
    floor = max(wrong) if wrong else float("-inf")
    recoverable = [c for c in correct if c > floor]
    if not recoverable:
        return None
    fitted = min(recoverable)
    if fitted >= current_threshold:
        return None
    return fitted


def fit_thresholds(records, languages, calibration):
    """Fit one threshold per cell; output holds only cells with a fitted value.

    Pure function. Each entry records the previous effective threshold and
    its source, the fitted value, and eligible-set counts for audit.
    """
    calibration = calibration or {}
    cells = {}
    for record in eligible_rows(records, languages):
        cells.setdefault((record["best"], record["code_group"]), []).append(record)
    out = {}
    for (lang, group), rows in sorted(cells.items()):
        value, source = resolve_effective_threshold(calibration, lang, group)
        fitted = fit_cell(rows, value)
        if fitted is None:
            continue
        withheld = [r for r in rows if r.get("predicted") == "und"]
        wrong = [r["confidence"] for r in withheld if r.get("best") != r.get("true_language")]
        out[(lang, group)] = {
            "previous": {"value": value, "source": source},
            "fitted": fitted,
            "n_correct_new": sum(1 for r in withheld if r.get("best") == r.get("true_language")),
            "n_wrong_new": len(wrong),
            "max_wrong_conf": max(wrong) if wrong else None,
        }
    return out


def apply_selection(calibration, selection):
    """Return (new_calibration, changes) writing fitted values per cell.

    Pure function. Writes go to min_confidence_by_language_and_length ONLY,
    one contextual entry per fitted cell; global, language-level, margin,
    agreement and lexical entries are untouched. Input is never mutated.
    """
    new_cal = copy.deepcopy(calibration or {})
    contextual = new_cal.setdefault("min_confidence_by_language_and_length", {})
    olds = {}
    for key in selection.get("cells", {}):
        lang, group = key.split("|", 1)
        value, source = resolve_effective_threshold(calibration, lang, group)
        olds[key] = {"value": value, "source": source}
    changes = {}
    for key, cell in selection.get("cells", {}).items():
        lang, group = key.split("|", 1)
        contextual.setdefault(lang, {})[group] = cell["fitted"]
        changes[key] = [olds[key], cell["fitted"]]
    return new_cal, changes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", nargs="+", required=True,
                    help="baseline diagnostics JSONL files (fit pool)")
    ap.add_argument("--langs", nargs="+", default=list(TARGET_LANGS))
    ap.add_argument("--base-model", default="model.pt")
    ap.add_argument("--out", required=True, help="frozen selection JSON path")
    args = ap.parse_args()

    import torch
    pool, files = [], []
    for name in args.records:
        path = (ROOT / name).resolve()
        rows = [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines()]
        files.append({"file": name, "n": len(rows)})
        pool.extend(rows)
    checkpoint = torch.load((ROOT / args.base_model).resolve(),
                            map_location="cpu", weights_only=True)
    fitted = fit_thresholds(pool, tuple(args.langs),
                            checkpoint.get("calibration", {}))
    selection = {
        "cells": {f"{lang}|{group}": cell for (lang, group), cell in fitted.items()},
        "pool": {"files": files, "n_rows": len(pool),
                 "note": ("combined public-valid + authored local fit pool; "
                          "any wrong row vetoes, any source")},
        "algorithm": ("per predicted-lang x code_group cell, confidence-only "
                      "eligible rows; min correct confidence strictly above "
                      "every wrong confidence; else keep original"),
    }
    out_path = (ROOT / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cells": selection["cells"], "n_pool": len(pool)}, indent=2))


if __name__ == "__main__":
    main()
