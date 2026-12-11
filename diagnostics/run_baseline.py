"""Baseline + controlled ablations. Offline; never writes model.pt.

Outputs are named by --out-prefix ('local' for demo runs, 'valid' for the
public papluca valid). Records omit raw text by default (--include-text
opts in); every record carries source/file/row_id plus SHA-256 hashes only
(no raw or normalized text). The original filtered population always goes
through REAL per-row inference; dedup is a first-row view, never copied
predictions.
"""
import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys as _sys
if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))

ABLATIONS = {
    "no_confidence": {"confidence"},
    "no_margin": {"margin_floor"},
    "no_agreement": {"disagreement"},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", default=["data/synthetic.csv", "data/demo.csv"])
    ap.add_argument("--lang-col", default="language")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--source-label", default="local")
    ap.add_argument("--source-url", default="")
    ap.add_argument("--out-prefix", default="local")
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--include-text", action="store_true")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--evidence-class", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model", default="model.pt")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from language_detector import LanguageDetector
    from diagnostics.v21_diagnostics import (
        EVIDENCE_CLASSES, EVIDENCE_LOCAL_DEMO, WORD_COUNT_METHOD, block_pair_counts,
        collect_records, ensure_usable_rows, filter_min_words, load_labeled_rows,
        select_firsts, summarize_records, variant_records,
    )
    evidence_class = args.evidence_class or EVIDENCE_LOCAL_DEMO
    if evidence_class not in EVIDENCE_CLASSES:
        raise ValueError(f"unknown evidence_class: {evidence_class}")

    model_path = (ROOT / args.model).resolve()
    detector = LanguageDetector(model_path)
    raw_rows, per_file = [], {}
    for name in args.inputs:
        path = (ROOT / name).resolve()
        rows, info = load_labeled_rows(
            path, lang_col=args.lang_col, text_col=args.text_col,
            source_label=args.source_label, name=name, max_rows=args.max_rows)
        per_file[name] = {"rows_raw": len(rows), "sha256": sha256(path),
                          "bytes": path.stat().st_size, **info}
        raw_rows.extend(rows)

    kept, dropped = filter_min_words(raw_rows, min_words=args.min_words)
    ensure_usable_rows(kept, "kept rows")
    # REAL inference on every kept row (case/accent variants each get their
    # own prediction); dedup below is only a first-row view of these results.
    all_records = collect_records(detector, kept, source=args.source_label,
                                  evidence_class=evidence_class,
                                  include_text=args.include_text)
    if args.no_dedupe:
        records, dupe_records = all_records, []
    else:
        records, dupe_records = select_firsts(all_records)

    summary_all = summarize_records(all_records)
    summary = summarize_records(records)
    primaries = Counter(r.get("primary_block") or "accepted" for r in records)
    marginal = Counter()
    for r in records:
        for k, v in (r.get("blocks") or {}).items():
            if v:
                marginal[k] += 1
    pairs = {f"{a}+{b}": n for (a, b), n in block_pair_counts(records).items()}

    ablation_out = {}
    if args.ablations:
        for variant, disabled in ABLATIONS.items():
            var = variant_records(records, disabled)
            vsum = summarize_records(var)
            rec = sum(1 for b, v in zip(records, var)
                      if b.get("predicted") == "und"
                      and v.get("predicted") not in (None, "und")
                      and v.get("predicted") == v.get("true_language"))
            err = sum(1 for b, v in zip(records, var)
                      if b.get("predicted") == "und"
                      and v.get("predicted") not in (None, "und")
                      and v.get("predicted") != v.get("true_language"))
            ablation_out[variant] = {"disabled": sorted(disabled), "summary": vsum,
                                     "recovered_correct": rec, "new_errors": err}

    code_files = ["diagnostics/v21_diagnostics.py", "diagnostics/run_baseline.py",
                  "tests/test_v21_diagnostics.py"]
    out = (ROOT / args.out_dir).resolve()
    out.mkdir(exist_ok=True)
    # The diagnostics file keeps the FULL kept population (every row's own
    # prediction) so paired candidate joins never miss a row; the deduped
    # view lives in the summary only.
    (out / f"{args.out_prefix}_diagnostics.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_records),
        encoding="utf-8")
    report = {
        "run": {"prefix": args.out_prefix, "source_label": args.source_label,
                "min_words": args.min_words, "word_count_method": WORD_COUNT_METHOD,
                "deduplicated": not args.no_dedupe, "include_text": args.include_text,
                "threads": args.threads, "ablations": sorted(ablation_out)},
        "inputs": per_file,
        "filter": {"dropped_below_min_words": len(dropped),
                   "dropped_row_ids": [(d.get("file"), d.get("row_id")) for d in dropped[:5000]]},
        "dedup": {"n_unique": len(records), "n_dupes": len(dupe_records),
                  "dupe_row_ids": [(d.get("file"), d.get("row_id")) for d in dupe_records[:5000]]},
        "populations": {"original_kept": summary_all, "deduped": summary},
        "summary": summary,
        "primary_block_histogram": dict(primaries),
        "block_counts": dict(marginal),
        "block_pair_counts": pairs,
        "ablations": ablation_out,
        "code": {"files": {f: sha256(ROOT / f) for f in code_files}},
        "model": {"path": str(model_path), "bytes": model_path.stat().st_size,
                  "sha256": sha256(model_path), "languages": len(detector.languages)},
        "sources": [{"label": args.source_label, "url": args.source_url or None,
                     "inputs": sorted(per_file)}],
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform()},
        "protocol": ("Offline diagnostics; no test labels opened or used for tuning. "
                     "Ablations are computed on saved raw records (no weight changes); "
                     "descriptive only, not model selection."),
    }
    (out / f"{args.out_prefix}_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"prefix": args.out_prefix, "n_raw": len(raw_rows),
                      "n_kept": len(kept), "n_unique": len(records),
                      "summary": summary, "primary_blocks": dict(primaries),
                      "ablations": {k: {"A": v["summary"]["answered"],
                                        "C": v["summary"]["correct"],
                                        "E": v["summary"]["wrong"],
                                        "recovered": v["recovered_correct"],
                                        "new_errors": v["new_errors"]}
                                     for k, v in ablation_out.items()}},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
