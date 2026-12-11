"""Paired evaluation of a diagnostic candidate vs the frozen v21 baseline.

Runs REAL predict_details with the candidate checkpoint on the same kept
rows, joins paired outcomes by (file, row_id, text_sha256), and reports
transitions on the FULL original population (every case/accent variant gets
its own prediction). Descriptive adaptive validation, NOT a blind test:
the languages were already chosen on this valid set.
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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def outcome(predicted, true):
    if predicted == "und":
        return "und"
    return "correct" if predicted == true else "wrong"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--lang-col", default="language")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--source-label", required=True)
    ap.add_argument("--evidence-class", required=True)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--base-model", default="model.pt")
    ap.add_argument("--candidate-model", required=True)
    ap.add_argument("--baseline-records", required=True)
    ap.add_argument("--candidate-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from language_detector import LanguageDetector
    from diagnostics.v21_diagnostics import (
        EVIDENCE_CLASSES, WORD_COUNT_METHOD, collect_records,
        filter_min_words, load_labeled_rows, summarize_records,
    )
    if args.evidence_class not in EVIDENCE_CLASSES:
        raise ValueError(f"unknown evidence_class: {args.evidence_class}")

    raw_rows, per_file = [], {}
    for name in args.inputs:
        path = (ROOT / name).resolve()
        rows, info = load_labeled_rows(
            path, lang_col=args.lang_col, text_col=args.text_col,
            source_label=args.source_label, name=name)
        per_file[name] = {"sha256": sha256(path), "bytes": path.stat().st_size,
                          **info}
        raw_rows.extend(rows)
    kept, _ = filter_min_words(raw_rows, min_words=args.min_words)

    base_by_key = {}
    for line in (ROOT / args.baseline_records).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        base_by_key[(record["file"], record["row_id"])] = record

    candidate = LanguageDetector((ROOT / args.candidate_model).resolve())
    cand_records = collect_records(candidate, kept, source=args.source_label,
                                   evidence_class=args.evidence_class)
    if len(cand_records) != len(kept):
        raise ValueError("candidate record count diverged from kept rows")
    paired = []
    for row, cand in zip(kept, cand_records):
        key = (row["file"], row["row_id"])
        base = base_by_key.get(key)
        if base is None:
            raise ValueError(f"baseline record missing for {key}")
        if base["text_sha256"] != cand["text_sha256"]:
            raise ValueError(f"row drift at {key}")
        paired.append((base, cand))

    transitions = Counter()
    per_lang, per_bucket = {}, {}
    for base, cand in paired:
        true = base["true_language"]
        t = (outcome(base["predicted"], true), outcome(cand["predicted"], true))
        transitions[f"{t[0]}->{t[1]}"] += 1
        for table, label in ((per_lang, true),
                             (per_bucket, base.get("length_bucket", "?"))):
            entry = table.setdefault(label, Counter())
            entry[f"{t[0]}->{t[1]}"] += 1
    recovered = sum(1 for b, c in paired
                    if b["predicted"] == "und" and outcome(c["predicted"], b["true_language"]) == "correct")
    new_errors = sum(1 for b, c in paired
                     if b["predicted"] == "und" and outcome(c["predicted"], b["true_language"]) == "wrong")
    regressions = [(b["file"], b["row_id"]) for b, c in paired
                   if outcome(b["predicted"], b["true_language"]) == "correct"
                   and outcome(c["predicted"], c["true_language"]) != "correct"]
    cand_summary = summarize_records([
        {"predicted": c["predicted"], "true_language": c["true_language"],
         "length_bucket": c.get("length_bucket"), "code_group": c.get("code_group")}
        for _, c in paired])
    # Case/accent sensitivity: normalized-hash groups whose member outcomes differ.
    groups = {}
    for _, cand in paired:
        groups.setdefault(cand["normalized_key_sha256"], []).append(
            outcome(cand["predicted"], cand["true_language"]))
    divergent_groups = sum(1 for outcomes in groups.values() if len(set(outcomes)) > 1)

    base_path = (ROOT / args.base_model).resolve()
    cand_path = (ROOT / args.candidate_model).resolve()
    code_files = ["diagnostics/v21_diagnostics.py", "diagnostics/run_baseline.py",
                  "diagnostics/build_candidate.py", "diagnostics/run_candidate.py",
                  "diagnostics/fit_confidence.py",
                  "tests/test_v21_diagnostics.py", "tests/test_fit_confidence.py"]
    evaluation = {
        "candidate": args.candidate_name,
        "design": ("DESCRIPTIVE ADAPTIVE validation on the already-inspected "
                   "valid set; NOT a blind test, NOT model selection."),
        "run": {"source_label": args.source_label,
                "evidence_class": args.evidence_class,
                "min_words": args.min_words,
                "word_count_method": WORD_COUNT_METHOD, "threads": args.threads},
        "n_paired": len(paired),
        "candidate_summary": cand_summary,
        "recovered_correct": recovered,
        "new_errors": new_errors,
        "base_correct_to_not_correct": len(regressions),
        "regression_row_ids": regressions[:5000],
        "transitions": dict(transitions),
        "transitions_per_language": {k: dict(v) for k, v in sorted(per_lang.items())},
        "transitions_per_length": {k: dict(v) for k, v in sorted(per_bucket.items())},
        "case_accent_divergent_groups": divergent_groups,
        "base_model": {"bytes": base_path.stat().st_size,
                       "sha256": sha256(base_path)},
        "candidate_model": {"bytes": cand_path.stat().st_size,
                            "sha256": sha256(cand_path)},
        "inputs": per_file,
        "code": {"files": {f: sha256(ROOT / f) for f in code_files}},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform()},
        "deployment_status": "BLOCKED",
        "deployment_gates": ["frozen tickets", "independent holdout",
                             "fasttext matched evaluation"],
    }
    out_path = (ROOT / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate": args.candidate_name, "n": len(paired),
                      "summary": cand_summary, "recovered": recovered,
                      "new_errors": new_errors,
                      "regressions": len(regressions),
                      "status": "BLOCKED"}, indent=2))


if __name__ == "__main__":
    main()
