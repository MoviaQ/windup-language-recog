"""Audit training-label noise with a stronger teacher (experiment E0.1).

Samples training rows per language, scores them with GlotLID (or another
fastText teacher) and optionally with our own checkpoint, then reports how
often the teacher confidently disagrees with the stored label.

Why: the v22 model card blames low English confidence on English text inside
other labels' data. This tool measures that, per language, before any retrain.
A disagreement is a *suspicion*, not a corrected label: the teacher is wrong
on `bs`/`hr` and `nb`/`nno` too. Review the disagreements CSV by hand.

Split policy: reads training data only. Never point it at FLORES devtest, the
public test split or any file whose name contains "test". Output goes to an
ignored directory (`reports/`).

Teacher labels are ISO 639-3 + script (e.g. `zho_Hans`). `data/glotlid_labels.json`
maps our 100 ISO 639-1 codes onto them; several labels per code are summed into
one probability. The mapping is validated against the teacher's own label list,
so a typo or a GlotLID version change fails loudly instead of silently scoring 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES_FILE = ROOT / "data" / "languages.json"
DEFAULT_MAPPING = ROOT / "data" / "glotlid_labels.json"

AGREE = "agree"
DISAGREE_SUPPORTED = "disagree_supported"
DISAGREE_AMBIGUOUS = "disagree_ambiguous"
DISAGREE_UNSUPPORTED = "disagree_unsupported"
UNCERTAIN = "uncertain"
BUCKETS = (
    AGREE,
    DISAGREE_SUPPORTED,
    DISAGREE_AMBIGUOUS,
    DISAGREE_UNSUPPORTED,
    UNCERTAIN,
)

# A teacher probability below this is not evidence: the row stays "uncertain".
DEFAULT_THRESHOLD = 0.9


def stable_digest(text: str) -> bytes:
    """Deterministic per-text digest, independent of file order or seed."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def load_languages(path: Path = LANGUAGES_FILE) -> list[str]:
    return list(json.loads(path.read_text(encoding="utf-8")))


def load_mapping(path: Path, languages: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Code -> teacher labels for the requested languages.

    The file covers the whole project label set, so an audit of the 100-code
    model may carry the extra 88 labels; only the requested codes are returned.
    A code without labels fails loudly unless the file lists it under
    ``unreachable_labels`` (GlotLID v4 has no label for it).
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    labels = document.get("labels")
    if not isinstance(labels, dict):
        raise ValueError(f"{path} has no 'labels' object")
    unreachable = set(document.get("unreachable_labels", {}))
    missing = [code for code in languages if code not in labels and code not in unreachable]
    if missing:
        raise ValueError(f"{path} has no labels for: {', '.join(missing)}")
    empty = [code for code in languages if code in labels and not labels[code]]
    if empty:
        raise ValueError(f"{path} has empty label lists for: {', '.join(empty)}")
    return {code: tuple(labels[code]) for code in languages if code in labels}


def invert_mapping(mapping: dict[str, tuple[str, ...]]) -> dict[str, str]:
    """Teacher label -> our code. A label may belong to only one code."""
    inverse: dict[str, str] = {}
    for code, labels in mapping.items():
        for label in labels:
            if label in inverse and inverse[label] != code:
                raise ValueError(f"teacher label {label} is mapped to two codes")
            inverse[label] = code
    return inverse


def marginalise(
    labels: Sequence[str], probabilities: Sequence[float], inverse: dict[str, str]
) -> dict[str, float]:
    """Sum teacher probabilities over every label that belongs to one of our codes."""
    scores: dict[str, float] = defaultdict(float)
    for label, probability in zip(labels, probabilities):
        code = inverse.get(label)
        if code is not None:
            scores[code] += float(probability)
    return dict(scores)


@dataclass(frozen=True)
class Verdict:
    bucket: str
    code: str | None
    mass: float
    top_label: str
    top_probability: float


def parse_ambiguous_pairs(value: str, languages: Sequence[str]) -> set[frozenset[str]]:
    """Parse `ms:id,bs:hr` into unordered code pairs.

    Disagreements inside these pairs are reported separately: languages such as
    Malay/Indonesian or Bosnian/Croatian are mutually intelligible, so a teacher
    disagreement is not evidence of a wrong label.
    """
    pairs: set[frozenset[str]] = set()
    for item in (part.strip() for part in value.split(",")):
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"ambiguous pair must look like 'ms:id': {item!r}")
        if parts[0] == parts[1]:
            raise ValueError(f"ambiguous pair repeats one code: {item!r}")
        unknown = [code for code in parts if code not in languages]
        if unknown:
            raise ValueError(f"ambiguous pair uses unknown codes: {item!r}")
        pairs.add(frozenset(parts))
    return pairs


def classify(
    given: str,
    labels: Sequence[str],
    probabilities: Sequence[float],
    inverse: dict[str, str],
    threshold: float = DEFAULT_THRESHOLD,
    ambiguous: set[frozenset[str]] = frozenset(),
) -> Verdict:
    """Decide whether the teacher agrees with the stored label, and how strongly."""
    if len(labels) == 0 or len(probabilities) == 0:
        return Verdict(UNCERTAIN, None, 0.0, "", 0.0)
    top_label = labels[0]
    top_probability = float(probabilities[0])
    scores = marginalise(labels, probabilities, inverse)
    if scores:
        code, mass = max(scores.items(), key=lambda item: item[1])
    else:
        code, mass = None, 0.0
    top_is_supported = top_label in inverse
    if not top_is_supported and top_probability >= threshold:
        # The teacher's own answer is a language outside our 100 labels
        # (`nno_Latn` for a Bokmål row, `yue_Hani` for Chinese, ...).
        bucket = DISAGREE_UNSUPPORTED
        code = None
        mass = 0.0
    elif code == given and mass >= threshold:
        bucket = AGREE
    elif code is not None and mass >= threshold:
        bucket = (
            DISAGREE_AMBIGUOUS
            if frozenset({given, code}) in ambiguous
            else DISAGREE_SUPPORTED
        )
    else:
        bucket = UNCERTAIN
    return Verdict(bucket, code, mass, top_label, top_probability)


@dataclass
class Sample:
    language: str
    text: str
    digest: bytes


@dataclass
class AuditResult:
    per_language: dict[str, Counter]
    disagreements: list[dict]
    confusions: Counter
    by_length: dict[str, Counter]


def length_group(text: str) -> str:
    """Same slices the FLORES evaluation reports, so results line up."""
    if len(text) <= 20:
        return "<=20"
    if len(text) <= 50:
        return "21-50"
    if len(text) <= 100:
        return "51-100"
    return ">100"


class StratifiedReservoir:
    """Keep the `per_language` rows with the smallest stable digests.

    Deterministic for a given corpus: no seed, no dependence on file order.
    Memory is O(languages x per_language), so a 15M-row corpus is fine.
    """

    def __init__(self, per_language: int) -> None:
        if per_language < 1:
            raise ValueError("per_language must be positive")
        self.per_language = per_language
        self._heaps: dict[str, list[tuple[int, str]]] = defaultdict(list)

    def add(self, language: str, text: str) -> None:
        digest = stable_digest(text)
        key = -int.from_bytes(digest, "big")
        heap = self._heaps[language]
        if len(heap) < self.per_language:
            heapq.heappush(heap, (key, text))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, text))

    def samples(self) -> list[Sample]:
        rows = [
            Sample(language, text, stable_digest(text))
            for language, heap in self._heaps.items()
            for _, text in heap
        ]
        rows.sort(key=lambda row: (row.language, row.digest))
        return rows


def iter_corpus(
    paths: Iterable[Path],
    languages: set[str],
    limit_rows: int | None = None,
) -> tuple[Iterable[dict], Counter]:
    """Rows with a supported language; other rows are counted and skipped."""
    skipped: Counter = Counter()

    def rows() -> Iterable[dict]:
        seen = 0
        for path in paths:
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                if not {"text", "language"}.issubset(reader.fieldnames or []):
                    raise ValueError(f"{path} needs text and language columns")
                for row in reader:
                    if limit_rows is not None and seen >= limit_rows:
                        return
                    seen += 1
                    language = (row.get("language") or "").strip()
                    text = row.get("text") or ""
                    if language not in languages:
                        skipped[language] += 1
                        continue
                    if not any(char.isalpha() for char in text):
                        skipped["<no letters>"] += 1
                        continue
                    yield {"language": language, "text": text}

    return rows(), skipped


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(
    samples: Sequence[Sample],
    teacher: Callable[[str], tuple[Sequence[str], Sequence[float]]],
    inverse: dict[str, str],
    threshold: float,
    ambiguous: set[frozenset[str]] = frozenset(),
    our_model: Callable[[str], tuple[str, float]] | None = None,
) -> AuditResult:
    """Score every sampled row and aggregate per language and input length."""
    per_language: dict[str, Counter] = defaultdict(Counter)
    by_length: dict[str, Counter] = defaultdict(Counter)
    confusions: Counter = Counter()
    disagreements: list[dict] = []
    for sample in samples:
        labels, probabilities = teacher(sample.text)
        verdict = classify(
            sample.language, labels, probabilities, inverse, threshold, ambiguous
        )
        group = length_group(sample.text)
        by_length[group]["rows"] += 1
        by_length[group][verdict.bucket] += 1
        counts = per_language[sample.language]
        counts["rows"] += 1
        counts[verdict.bucket] += 1
        our_label, our_confidence = "", None
        if our_model is not None:
            our_label, our_confidence = our_model(sample.text)
            counts["our_disagrees_with_label"] += int(our_label != sample.language)
            if our_label != sample.language:
                counts["both_disagree_with_label"] += 1
        if verdict.bucket == AGREE:
            continue
        if verdict.bucket == UNCERTAIN:
            continue
        teacher_side = verdict.code or verdict.top_label or "<none>"
        confusions[(sample.language, teacher_side, verdict.bucket)] += 1
        disagreements.append(
            {
                "language": sample.language,
                "bucket": verdict.bucket,
                "teacher_label": verdict.top_label,
                "teacher_probability": round(verdict.top_probability, 4),
                "teacher_code": verdict.code or "",
                "teacher_mass": round(verdict.mass, 4),
                "our_label": our_label,
                "our_confidence": "" if our_confidence is None else round(our_confidence, 4),
                "text": sample.text.replace("\n", " ")[:400],
            }
        )
    return AuditResult(per_language, disagreements, confusions, by_length)


LENGTH_GROUPS = ("<=20", "21-50", "51-100", ">100")


def summarise_lengths(by_length: dict[str, Counter]) -> dict[str, dict]:
    report: dict[str, dict] = {}
    for group in LENGTH_GROUPS:
        counts = by_length.get(group)
        if not counts:
            continue
        rows = counts["rows"] or 1
        report[group] = {
            "rows": counts["rows"],
            **{bucket: counts[bucket] for bucket in BUCKETS},
            "confident_rate": round(
                (counts[AGREE] + counts[DISAGREE_SUPPORTED]
                 + counts[DISAGREE_AMBIGUOUS] + counts[DISAGREE_UNSUPPORTED]) / rows,
                4,
            ),
        }
    return report


def summarise(per_language: dict[str, Counter]) -> dict:
    totals = Counter()
    for counts in per_language.values():
        totals.update(counts)
    report: dict[str, dict] = {}
    for language, counts in sorted(per_language.items()):
        rows = counts["rows"] or 1
        report[language] = {
            "rows": counts["rows"],
            **{bucket: counts[bucket] for bucket in BUCKETS},
            "agree_rate": round(counts[AGREE] / rows, 4),
            "suspicious_rate": round(
                (counts[DISAGREE_SUPPORTED] + counts[DISAGREE_UNSUPPORTED]) / rows, 4
            ),
            "ambiguous_rate": round(counts[DISAGREE_AMBIGUOUS] / rows, 4),
            "our_disagrees_with_label": counts["our_disagrees_with_label"],
            "both_disagree_with_label": counts["both_disagree_with_label"],
        }
    return report


def top_confusions(confusions: Counter, limit: int = 40) -> list[dict]:
    return [
        {"language": language, "teacher": teacher, "bucket": bucket, "count": count}
        for (language, teacher, bucket), count in confusions.most_common(limit)
    ]


def write_disagreements(path: Path, rows: Sequence[dict], limit: int) -> int:
    rows = sorted(
        rows,
        key=lambda row: (
            row["language"],
            row["bucket"] != DISAGREE_SUPPORTED,
            -float(row["teacher_probability"]),
        ),
    )[:limit]
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "language",
        "bucket",
        "teacher_label",
        "teacher_probability",
        "teacher_code",
        "teacher_mass",
        "our_label",
        "our_confidence",
        "text",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def check_teacher_labels(
    mapping: dict[str, tuple[str, ...]],
    teacher_labels: Sequence[str],
    allow_unknown: bool,
) -> list[str]:
    known = set(teacher_labels)
    unknown = sorted({label for labels in mapping.values() for label in labels} - known)
    if unknown and not allow_unknown:
        raise ValueError(
            "teacher does not contain mapped labels (GlotLID version mismatch?): "
            + ", ".join(unknown[:10])
        )
    return unknown


def load_teacher(path: Path, top_k: int) -> tuple[Callable, list[str]]:
    try:
        import fasttext
    except ImportError as error:
        raise SystemExit(
            "Reading a fastText teacher needs a fastText wheel, e.g. "
            "`pip install fasttext-numpy2-wheel` (see docs/label-noise-audit.md)."
        ) from error
    model = fasttext.load_model(str(path))

    def score(text: str) -> tuple[Sequence[str], Sequence[float]]:
        # The list form is the one that works with fasttext-wheel 0.9.2 under
        # numpy >= 2; the single-string form raises there (see
        # requirements-benchmark.txt).
        labels, probabilities = model.predict([text.replace("\n", " ")], k=top_k)
        return [label.removeprefix("__label__") for label in labels[0]], [
            float(probability) for probability in probabilities[0]
        ]

    return score, [label.removeprefix("__label__") for label in model.labels]


def load_our_model(path: Path) -> Callable[[str], tuple[str, float]]:
    sys.path.insert(0, str(ROOT))
    from language_detector import LanguageDetector

    detector = LanguageDetector(path)

    def score(text: str) -> tuple[str, float]:
        details = detector.predict_details(text)
        return details["best_language"], details["confidence"]

    return score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, action="append", required=True,
                        help="training CSV with text,language; repeatable")
    parser.add_argument("--teacher", type=Path, required=True,
                        help="GlotLID or another fastText .bin teacher")
    parser.add_argument("--out", type=Path, required=True, help="report directory")
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--languages", type=Path, default=LANGUAGES_FILE)
    parser.add_argument("--per-language", type=int, default=200)
    parser.add_argument("--teacher-top-k", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--model", type=Path,
                        help="optional .npz/.pt to compare our own prediction")
    parser.add_argument("--max-disagreements", type=int, default=5000)
    parser.add_argument("--limit-rows", type=int, default=None,
                        help="read only the first N rows (smoke test)")
    parser.add_argument("--allow-unknown-labels", action="store_true")
    parser.add_argument(
        "--ambiguous-pairs",
        default="",
        help="Comma-separated code pairs whose disagreements are not label noise, "
        "e.g. 'ms:id,bs:hr,bs:sr,hr:sr,nb:da'.",
    )
    args = parser.parse_args(argv)

    forbidden = [p for p in args.csv if "test" in p.name.lower()]
    if forbidden:
        parser.error(f"refusing reporting data: {', '.join(map(str, forbidden))}")

    languages = load_languages(args.languages)
    mapping = load_mapping(args.mapping, languages)
    inverse = invert_mapping(mapping)
    ambiguous = parse_ambiguous_pairs(args.ambiguous_pairs, languages)
    teacher, teacher_labels = load_teacher(args.teacher, args.teacher_top_k)
    unknown = check_teacher_labels(mapping, teacher_labels, args.allow_unknown_labels)
    if unknown:
        print(
            f"warning: {len(unknown)} mapped labels are absent from the teacher and "
            f"score zero: {', '.join(unknown[:5])}",
            file=sys.stderr,
        )
    our_model = load_our_model(args.model) if args.model else None

    rows, skipped = iter_corpus(args.csv, set(languages), args.limit_rows)
    reservoir = StratifiedReservoir(args.per_language)
    read = 0
    for row in rows:
        read += 1
        reservoir.add(row["language"], row["text"])
    samples = reservoir.samples()

    result = audit(
        samples, teacher, inverse, args.threshold, ambiguous, our_model
    )
    per_language = result.per_language
    report = {
        "tool": "tools/audit_label_noise.py",
        "teacher": str(args.teacher),
        "teacher_top_k": args.teacher_top_k,
        "threshold": args.threshold,
        "ambiguous_pairs": sorted(
            ":".join(sorted(pair)) for pair in ambiguous
        ),
        "sampling": {
            "per_language": args.per_language,
            "method": "smallest blake2b digest per language",
            "rows_read": read,
            "rows_sampled": len(samples),
            "skipped_language": dict(skipped),
        },
        "inputs": [{"path": str(p), "sha256": file_sha256(p)} for p in args.csv],
        "mapping": {
            "path": str(args.mapping),
            "sha256": file_sha256(args.mapping),
            "codes": len(mapping),
            "teacher_labels": len(inverse),
            "unknown_teacher_labels": unknown,
        },
        "totals": {
            "rows": len(samples),
            **{
                bucket: sum(counts[bucket] for counts in per_language.values())
                for bucket in BUCKETS
            },
        },
        "per_language": summarise(per_language),
        "by_length": summarise_lengths(result.by_length),
        "top_confusions": top_confusions(result.confusions),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    written = write_disagreements(
        args.out / "disagreements.csv", result.disagreements, args.max_disagreements
    )

    totals = report["totals"]
    if totals["rows"]:
        print(f"Sampled {totals['rows']} rows from {read} ({len(samples)} kept)")
        for bucket in BUCKETS:
            print(f"  {bucket:22} {totals[bucket]:6} {totals[bucket] / totals['rows']:7.2%}")
    print(f"Wrote {args.out / 'report.json'} and {written} disagreements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
