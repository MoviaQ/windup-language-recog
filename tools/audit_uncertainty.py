"""Audit selective-prediction uncertainty scores (AUGRC/AURC/NAURC) and OOD layers.

Compares zero-cost scores computed from a single forward pass of a released
`.npz` (or legacy `.pt`) checkpoint without retraining:
  - `msp`: top-1 temperature-scaled softmax probability
  - `margin`: top-1 minus top-2 softmax probability
  - `rlog`: raw logit margin z_(1) - z_(2) (temperature-invariant)
  - `neg_entropy`: negative Shannon entropy sum(p * log(p))
  - `energy`: logsumexp(z) (Liu et al., 2020)

All ranking metrics collapse exact score ties into blocks so results never
depend on input row order (Traub et al., NeurIPS 2024; research doc 05).
Torch-free when run on `.npz` checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy_runtime  # noqa: E402
from language_detector import LanguageDetector, NoLettersError, encode_batch, evidence_profile  # noqa: E402

SCORE_NAMES = ("msp", "margin", "rlog", "neg_entropy", "energy")
COVERAGE_TARGETS = (0.80, 0.90, 0.95, 0.97)
RISK_TARGETS = (0.005, 0.01, 0.02)
LENGTH_BUCKETS = ("<=20", "21-50", "51-100", ">100")


def _tie_blocks(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group items by descending exact score; return (block_sizes, block_positive_counts)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if scores.ndim != 1 or labels.ndim != 1 or scores.size != labels.size:
        raise ValueError("scores and labels must be 1-D arrays of equal length")
    if scores.size == 0:
        raise ValueError("At least one sample is required")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_scores[1:] != sorted_scores[:-1])))
    sizes = np.diff(np.append(starts, scores.size))
    positives = np.add.reduceat(sorted_labels, starts)
    return sizes, positives


def _auroc_from_blocks(sizes: np.ndarray, positives: np.ndarray) -> float | None:
    """Exact tie-aware Mann-Whitney AUROC where higher score predicts label == 1."""
    total_pos = int(positives.sum())
    negatives = sizes - positives
    total_neg = int(negatives.sum())
    if total_pos == 0 or total_neg == 0:
        return None
    neg_after = total_neg - np.cumsum(negatives)
    concordant = np.sum(positives * (neg_after + 0.5 * negatives))
    return float(concordant / (total_pos * total_neg))


def _aurc_from_blocks(sizes: np.ndarray, errors: np.ndarray, total: int) -> float:
    """Exact tie-expectation AURC via harmonic sums (order-invariant)."""
    harmonic = np.concatenate(([0.0], np.cumsum(1.0 / np.arange(1, total + 1, dtype=np.float64))))
    cum_n = np.cumsum(sizes)
    c_before = cum_n - sizes
    cum_err = np.cumsum(errors)
    e_before = cum_err - errors
    rate = errors / sizes
    block_sum = errors + (e_before - c_before * rate) * (harmonic[cum_n] - harmonic[c_before])
    return float(np.sum(block_sum) / total)


def selective_metrics(scores: np.ndarray, correct: np.ndarray) -> dict[str, object]:
    """Tie-safe selective-classification metrics (AUGRC, AURC, NAURC, AUROC_f, operating points)."""
    correct_arr = np.asarray(correct, dtype=np.int64)
    if not np.isin(correct_arr, (0, 1)).all():
        raise ValueError("correct must contain only 0/1 or bool values")
    sizes, block_correct = _tie_blocks(scores, correct_arr)
    errors = sizes - block_correct
    total = int(sizes.sum())
    total_errors = int(errors.sum())
    accuracy = float((total - total_errors) / total)

    # Exact tie-collapsed AUGRC: block contribution = (b / N^2) * (E_before + e / 2).
    cum_err = np.cumsum(errors)
    err_before = cum_err - errors
    augrc = float(np.sum((sizes / (total * total)) * (err_before + 0.5 * errors)))

    aurc = _aurc_from_blocks(sizes, errors, total)
    if total_errors == 0 or total_errors == total:
        naurc = 0.0
    else:
        n_correct = total - total_errors
        tail_n = np.arange(n_correct + 1, total + 1, dtype=np.float64)
        tail_err = np.arange(1, total_errors + 1, dtype=np.float64)
        aurc_opt = float(np.sum((1.0 / total) * (tail_err / tail_n)))
        full_risk = total_errors / total
        denom = full_risk - aurc_opt
        naurc = float((aurc - aurc_opt) / denom) if denom > 1e-15 else 0.0

    cum_cov = np.cumsum(sizes) / total
    cum_risk = cum_err / np.cumsum(sizes)
    risk_at_coverage: dict[str, float] = {}
    for target in COVERAGE_TARGETS:
        idx = int(np.searchsorted(cum_cov, target, side="left"))
        idx = min(idx, len(cum_risk) - 1)
        risk_at_coverage[f"{target:.2f}"] = float(cum_risk[idx])

    coverage_at_risk: dict[str, float] = {}
    for target in RISK_TARGETS:
        ok = np.flatnonzero(cum_risk <= target)
        coverage_at_risk[f"{target:.3f}"] = float(cum_cov[ok[-1]]) if ok.size else 0.0

    return {
        "samples": total,
        "accuracy": accuracy,
        "augrc": augrc,
        "aurc": aurc,
        "naurc": naurc,
        "auroc_f": _auroc_from_blocks(sizes, block_correct),
        "risk_at_coverage": risk_at_coverage,
        "coverage_at_risk": coverage_at_risk,
    }


def ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, object]:
    """Tie-safe OOD separation metrics (higher score = in-distribution)."""
    id_arr = np.asarray(id_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_scores, dtype=np.float64)
    if id_arr.ndim != 1 or ood_arr.ndim != 1 or id_arr.size == 0 or ood_arr.size == 0:
        raise ValueError("id_scores and ood_scores must be non-empty 1-D arrays")
    combined_scores = np.concatenate([id_arr, ood_arr])
    id_labels = np.concatenate([np.ones(id_arr.size, dtype=np.int64), np.zeros(ood_arr.size, dtype=np.int64)])
    sizes, id_pos = _tie_blocks(combined_scores, id_labels)
    auroc = _auroc_from_blocks(sizes, id_pos)

    # AUPR treating OOD as the positive class (ranked by -score descending).
    ood_labels = 1 - id_labels
    ood_sizes, ood_pos = _tie_blocks(-combined_scores, ood_labels)
    cum_ood = np.cumsum(ood_pos)
    cum_all = np.cumsum(ood_sizes)
    aupr_ood = float(np.sum((ood_pos / ood_arr.size) * (cum_ood / cum_all)))

    # FPR@95TPR: fraction of OOD accepted when accepting >=95% of ID (highest scores).
    cum_id_tpr = np.cumsum(id_pos) / id_arr.size
    cum_ood_fpr = np.cumsum(sizes - id_pos) / ood_arr.size
    idx95 = min(int(np.searchsorted(cum_id_tpr, 0.95, side="left")), len(cum_ood_fpr) - 1)
    fpr_at_95tpr = float(cum_ood_fpr[idx95])

    # TPR@1%FPR (OOD detection): fraction of OOD rejected when <=1% of ID is rejected.
    cum_id_rej = np.cumsum(ood_sizes - ood_pos) / id_arr.size
    cum_ood_det = cum_ood / ood_arr.size
    ok = np.flatnonzero(cum_id_rej <= 0.01)
    tpr_at_1fpr = float(cum_ood_det[ok[-1]]) if ok.size else 0.0

    return {
        "id_samples": int(id_arr.size),
        "ood_samples": int(ood_arr.size),
        "ood_prevalence": float(ood_arr.size / (id_arr.size + ood_arr.size)),
        "auroc": auroc,
        "aupr_ood": aupr_ood,
        "fpr_at_95tpr": fpr_at_95tpr,
        "tpr_at_1fpr": tpr_at_1fpr,
    }


def compute_score_matrix(logits: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    """Compute all five zero-cost uncertainty scores from a `(N, C)` logit array."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must be a 2-D array with at least 2 classes")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    probs = numpy_runtime.softmax(logits / temperature)
    top2_p = np.partition(probs, -2, axis=1)[:, -2:]
    top2_z = np.partition(logits, -2, axis=1)[:, -2:]
    max_z = logits.max(axis=1, keepdims=True)
    energy = (max_z[:, 0] + np.log(np.sum(np.exp(logits - max_z), axis=1))).astype(np.float64)
    neg_entropy = np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return {
        "msp": top2_p[:, 1],
        "margin": top2_p[:, 1] - top2_p[:, 0],
        "rlog": top2_z[:, 1] - top2_z[:, 0],
        "neg_entropy": neg_entropy,
        "energy": energy,
    }


def _length_bucket(text: str) -> str:
    n = len(text.strip())
    if n <= 20:
        return "<=20"
    if n <= 50:
        return "21-50"
    if n <= 100:
        return "51-100"
    return ">100"


def score_texts(
    detector: LanguageDetector,
    texts: list[str],
    *,
    batch_size: int = 256,
) -> tuple[list[int], np.ndarray, dict[str, np.ndarray]]:
    """Run one forward pass over encodable texts; skip letterless texts and return kept indices."""
    kept_indices: list[int] = []
    valid_texts: list[str] = []
    encoding_options = detector.encoding_options
    for index, text in enumerate(texts):
        try:
            encode_batch([text], **encoding_options)
        except NoLettersError:
            continue
        kept_indices.append(index)
        valid_texts.append(text)
    if not valid_texts:
        raise ValueError("No encodable texts (all inputs lacked letters)")
    logit_chunks: list[np.ndarray] = []
    for start in range(0, len(valid_texts), batch_size):
        chunk = valid_texts[start : start + batch_size]
        ids, offsets = encode_batch(chunk, **encoding_options)
        logit_chunks.append(detector.model.logits(ids, offsets))
    logits = np.concatenate(logit_chunks, axis=0)
    temperature = float(detector.calibration.get("temperature", 1.0))
    return kept_indices, logits, compute_score_matrix(logits, temperature)


def _read_labeled_csv(path: Path, max_rows: int | None) -> tuple[list[str], list[str]]:
    csv.field_size_limit(10_000_000)
    texts: list[str] = []
    labels: list[str] = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"text", "language"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected 'text' and 'language' columns")
        for row in reader:
            texts.append(row["text"])
            labels.append(row["language"])
            if max_rows is not None and len(texts) >= max_rows:
                break
    return texts, labels


def _read_ood_texts(path: Path, max_rows: int | None) -> list[str]:
    if path.suffix.lower() == ".csv":
        csv.field_size_limit(10_000_000)
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if "text" not in (reader.fieldnames or []):
                raise ValueError(f"{path}: expected 'text' column")
            out = []
            for row in reader:
                out.append(row["text"])
                if max_rows is not None and len(out) >= max_rows:
                    break
            return out
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[:max_rows] if max_rows is not None else lines


def audit_dataset(
    detector: LanguageDetector,
    texts: list[str],
    labels: list[str],
    *,
    ood_layers: dict[str, list[str]] | None = None,
    batch_size: int = 256,
) -> dict[str, object]:
    """Evaluate all uncertainty scores overall, by length slice, and against optional OOD layers."""
    known = set(detector.languages)
    filtered_texts = [t for t, label in zip(texts, labels) if label in known]
    filtered_labels = [label for label in labels if label in known]
    kept, logits, scores = score_texts(detector, filtered_texts, batch_size=batch_size)
    kept_texts = [filtered_texts[i] for i in kept]
    kept_labels = [filtered_labels[i] for i in kept]
    preds = [detector.languages[int(idx)] for idx in logits.argmax(axis=1)]
    correct = np.array([pred == gold for pred, gold in zip(preds, kept_labels)], dtype=np.int64)

    overall = {name: selective_metrics(scores[name], correct) for name in SCORE_NAMES}
    by_length_group: dict[str, dict[str, object]] = {}
    groups = [evidence_profile(text)[0] for text in kept_texts]
    for group in ("short", "long"):
        mask = np.array([g == group for g in groups], dtype=bool)
        if mask.any():
            by_length_group[group] = {name: selective_metrics(scores[name][mask], correct[mask]) for name in SCORE_NAMES}

    by_chars: dict[str, dict[str, object]] = {}
    buckets = [_length_bucket(text) for text in kept_texts]
    for bucket in LENGTH_BUCKETS:
        mask = np.array([b == bucket for b in buckets], dtype=bool)
        if mask.any():
            by_chars[bucket] = {name: selective_metrics(scores[name][mask], correct[mask]) for name in SCORE_NAMES}

    ood_report: dict[str, dict[str, object]] = {}
    for layer_name, ood_texts in (ood_layers or {}).items():
        _, _, ood_scores = score_texts(detector, ood_texts, batch_size=batch_size)
        ood_report[layer_name] = {
            name: ood_metrics(scores[name], ood_scores[name]) for name in SCORE_NAMES
        }

    return {
        "temperature": float(detector.calibration.get("temperature", 1.0)),
        "skipped_unknown_label": len(labels) - len(filtered_labels),
        "skipped_letterless": len(filtered_texts) - len(kept),
        "overall": overall,
        "by_length_group": by_length_group,
        "by_chars": by_chars,
        "ood": ood_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("model.npz"))
    parser.add_argument("--csv", type=Path, required=True, help="Labeled evaluation CSV (text,language)")
    parser.add_argument(
        "--ood",
        action="append",
        default=[],
        help="Optional OOD layer as NAME=PATH (.csv with text column or line-per-text file)",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    ood_layers: dict[str, list[str]] = {}
    for spec in args.ood:
        name, sep, raw_path = spec.partition("=")
        if not sep or not name or not raw_path:
            parser.error(f"--ood must be NAME=PATH, got {spec!r}")
        ood_layers[name] = _read_ood_texts(Path(raw_path), args.max_rows)

    detector = LanguageDetector(args.model)
    texts, labels = _read_labeled_csv(args.csv, args.max_rows)
    report = audit_dataset(detector, texts, labels, ood_layers=ood_layers, batch_size=args.batch_size)
    report["model"] = str(args.model)
    report["csv"] = str(args.csv)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Samples: {report['overall']['msp']['samples']} (accuracy: {report['overall']['msp']['accuracy']:.4%})")
    print(f"{'Score':<14} {'AUGRC':>10} {'AURC':>10} {'NAURC':>10} {'AUROC_f':>10} {'R@95%':>10} {'C@0.5%':>10}")
    for name in SCORE_NAMES:
        row = report["overall"][name]
        auroc = f"{row['auroc_f']:.4f}" if row["auroc_f"] is not None else "n/a"
        print(
            f"{name:<14} {row['augrc']:>10.6f} {row['aurc']:>10.6f} {row['naurc']:>10.4f} "
            f"{auroc:>10} {row['risk_at_coverage']['0.95']:>10.4%} {row['coverage_at_risk']['0.005']:>10.2%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
