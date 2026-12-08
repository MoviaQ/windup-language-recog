"""Build the E1.1 English-cleaning removal list (experiment E1.1).

Reads the `disagreements.csv` produced by `tools/audit_label_noise.py` and
selects rows where the teacher confidently says English:

    teacher_code == "en"
    AND teacher_mass >= --threshold (default 0.9)
    AND teacher_code != stored language
    AND our prediction != stored language

The last conjunct needs our own checkpoint: pass `--model model.npz` to
rescore the candidate texts with `LanguageDetector`. Without `--model` the
script runs in dry-run mode on the audit CSV alone (the v3 audit was run
without `--model`, so its `our_label` column is empty) and reports the
teacher-side matches as *candidates*, flagging that the our-model conjunct
could not be checked.

Safety: rows whose stored language participates in `--ambiguous-pairs`
(ms:id, bs:hr, bs:sr, hr:sr, nb:da by default) are NOT written to the
removal list unless `--include-ambiguous` is given. They are printed
separately for manual review: the teacher is known to be weak on those
pairs, so an `en` verdict on a short `bs`/`id` row deserves a human look
before deletion.

Output: one `dataset_utils.text_key` per line (join key against
`data/prepared_v3/train.csv`), sorted by language for reviewability.
Keys are accent- and case-insensitive and cover the first 384 characters,
so the 400-character truncation in `disagreements.csv` does not change them;
newline-to-space normalisation in the audit matches the key function, which
maps every non-letter to a space.

Never points at FLORES devtest, the public test split or any retraining:
it only reads an audit report and writes a key list under `reports/`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset_utils import text_key  # noqa: E402

DEFAULT_THRESHOLD = 0.9
DEFAULT_AMBIGUOUS = "ms:id,bs:hr,bs:sr,hr:sr,nb:da"


def find_disagreements(explicit: Path | None) -> Path:
    """Locate the full-corpus audit disagreements, preferring audit_v3."""
    if explicit is not None:
        return explicit
    preferred = ROOT / "reports" / "audit_v3" / "disagreements.csv"
    if preferred.exists():
        return preferred
    candidates = sorted((ROOT / "reports").glob("*/disagreements.csv"))
    if not candidates:
        raise SystemExit(
            "no disagreements.csv found under reports/; "
            "run tools/audit_label_noise.py first or pass --disagreements"
        )
    return candidates[0]


def parse_ambiguous_pairs(value: str) -> set[frozenset[str]]:
    pairs: set[frozenset[str]] = set()
    for item in (part.strip() for part in value.split(",")):
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"ambiguous pair must look like 'ms:id': {item!r}")
        pairs.add(frozenset(parts))
    return pairs


def ambiguous_languages(pairs: set[frozenset[str]]) -> set[str]:
    return {code for pair in pairs for code in pair}


def confidence(row: dict) -> float:
    """Marginalised teacher mass, falling back to the top-label probability."""
    for column in ("teacher_mass", "teacher_probability"):
        try:
            return float(row.get(column) or 0.0)
        except ValueError:
            continue
    return 0.0


def load_our_model(path: Path):
    from language_detector import LanguageDetector

    detector = LanguageDetector(path)

    def score(text: str) -> str:
        return detector.predict_details(text)["best_language"]

    return score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disagreements", type=Path, default=None,
                        help="audit disagreements.csv (default: reports/audit_v3/)")
    parser.add_argument("--out", type=Path, default=None,
                        help="key list to write (default: sibling to_remove_en.txt)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--model", type=Path, default=None,
                        help="our .npz checkpoint; without it this is a dry run")
    parser.add_argument("--ambiguous-pairs", default=DEFAULT_AMBIGUOUS,
                        help="stored languages in these pairs need manual review")
    parser.add_argument("--include-ambiguous", action="store_true",
                        help="write ambiguous-language rows to the removal list too")
    args = parser.parse_args(argv)

    disagreements = find_disagreements(args.disagreements)
    out = args.out or disagreements.parent / "to_remove_en.txt"
    ambiguous = parse_ambiguous_pairs(args.ambiguous_pairs)
    guarded = ambiguous_languages(ambiguous)

    with disagreements.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"language", "teacher_code", "text"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise SystemExit(f"{disagreements} lacks columns: {sorted(missing)}")

    our_model = load_our_model(args.model) if args.model else None
    dry_run = our_model is None

    safe: list[tuple[str, str]] = []  # (language, key)
    held: list[dict] = []  # ambiguous-language candidates for manual review
    skipped_our_agrees = 0
    for row in rows:
        language = (row.get("language") or "").strip()
        teacher_code = (row.get("teacher_code") or "").strip()
        if teacher_code != "en":
            continue
        if teacher_code == language:
            continue
        if confidence(row) < args.threshold:
            continue
        if our_model is not None:
            if our_model(row.get("text") or "") == language:
                skipped_our_agrees += 1
                continue
        elif (row.get("our_label") or "").strip() == language:
            skipped_our_agrees += 1
            continue
        entry = (language, text_key(row.get("text") or ""))
        if language in guarded:
            held.append(row)
            if args.include_ambiguous:
                safe.append(entry)
        else:
            safe.append(entry)

    safe.sort()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as stream:
        for _, key in safe:
            stream.write(key + "\n")

    counts = Counter(language for language, _ in safe)
    print(f"Read {len(rows)} disagreements from {disagreements}")
    print(f"Mode: {'dry-run (no --model; our-model conjunct unchecked)' if dry_run else f'rescored with {args.model}'}")
    print(f"English candidates (teacher>={args.threshold}): {len(safe) + len(held)}")
    print("To remove per language:")
    for language in sorted(counts):
        print(f"  {language:6} {counts[language]:4}")
    print(f"Wrote {len(safe)} keys to {out}")
    if skipped_our_agrees:
        print(f"Skipped where our model agrees with the label: {skipped_our_agrees}")
    if held:
        held_counts = Counter(row["language"] for row in held)
        verb = "WRITTEN but needs a human look (--include-ambiguous)" \
            if args.include_ambiguous else "HELD for manual review (not written)"
        print(f"{verb} (stored language in --ambiguous-pairs):")
        for language in sorted(held_counts):
            print(f"  {language:6} {held_counts[language]:4}")
        print("Rule safety: REVIEW NEEDED "
              f"({len(held)} candidate(s) touch ambiguous languages; "
              "delete only after a human look)")
    else:
        print("Rule safety: SAFE (no candidate touches ambiguous languages)")
    if dry_run:
        print("Note: dry-run numbers are an upper bound; re-run with --model "
              "to enforce the our-model-disagrees conjunct before deleting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
