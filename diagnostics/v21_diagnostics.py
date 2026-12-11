"""v21 acceptance diagnostics: per-blockade records consistent with predict_details.

Stdlib only at import (no torch/ftfy here) so unit tests run without the
runtime env. Torch-dependent collection imports lazily inside functions.
Mirrors LanguageDetector.predict_details: threshold priority
language+length > language > global, margin floor per length group,
lexical flags, ensemble agreement. Records ALL unmet conditions;
primary_block follows the fixed BLOCK_ORDER (documented, not code order).
"""
import hashlib
import re
from collections import Counter
from pathlib import Path

from dataset_utils import text_key

# Word-counting assumption, recorded in every report until the original
# export's counting is known: str.split on the RAW text (punctuation stays
# attached to tokens). Used ONLY for the >=3-words filter and the reporting
# length buckets; the runtime code_group still comes from evidence_profile.
WORD_COUNT_METHOD = "str.split on raw text (assumption; original export counting unknown)"

# evidence_class values: they name the SOURCE of the evidence behind a run,
# never the runtime code_group ('short'/'long' already lives in code_group).
EVIDENCE_LOCAL_DEMO = "non-binding-local-demo"
EVIDENCE_PUBLIC_VALID_ADAPTIVE = "public-validation-adaptive-diagnostic"
EVIDENCE_CLASSES = (EVIDENCE_LOCAL_DEMO, EVIDENCE_PUBLIC_VALID_ADAPTIVE)

BLOCK_ORDER = (
    "lexical_ambiguous",
    "lexical_conflict",
    "disagreement",
    "margin_floor",
    "confidence",
)


def resolve_effective_threshold(calibration, best, length_group):
    """Return (value_or_None, source) mirroring predict_details priority."""
    calibration = calibration or {}
    threshold = calibration.get("min_confidence")
    source = "global" if threshold is not None else "none"
    by_lang = calibration.get("min_confidence_by_language", {}) or {}
    if best in by_lang:
        threshold, source = by_lang[best], "language"
    if length_group is not None:
        contextual = calibration.get("min_confidence_by_language_and_length", {}) or {}
        per_lang = contextual.get(best, {}) or {}
        if length_group in per_lang:
            threshold, source = per_lang[length_group], "language+length"
    return threshold, source


def diagnose_from_details(*, best, confidence, margin, length_group,
                           calibration, agreement=True,
                           ambiguous=False, lexical_conflict=False):
    """Pure policy evaluation; returns thresholds, floors, blocks, primary."""
    calibration = calibration or {}
    threshold, source = resolve_effective_threshold(calibration, best, length_group)
    floors = calibration.get("min_margin_by_length", {}) or {}
    floor = floors.get(length_group) if length_group is not None else None
    blocks = {
        "lexical_ambiguous": bool(ambiguous),
        "lexical_conflict": bool(lexical_conflict),
        "disagreement": not bool(agreement),
        "margin_floor": floor is not None and margin < floor,
        "confidence": threshold is not None and confidence < threshold,
    }
    blocked_any = any(blocks.values())
    primary = next((k for k in BLOCK_ORDER if blocks[k]), None)
    return {
        "effective_threshold": threshold,
        "threshold_source": source,
        "margin_floor": floor,
        "blocks": blocks,
        "blocked_any": blocked_any,
        "primary_block": primary,
    }


def word_count_bucket(n):
    if n < 3:
        return "<3"
    if n <= 5:
        return "3-5"
    if n <= 10:
        return "6-10"
    if n <= 25:
        return "11-25"
    return ">25"


def count_words(text):
    """Filter/reporting word count: str.split on raw text (see WORD_COUNT_METHOD)."""
    return len((text or "").split())


def filter_min_words(rows, min_words=3):
    """Split rows into (kept, dropped) by the explicit min-words filter.

    Kept rows are copies with a 'word_count' field. Pure function.
    """
    kept, dropped = [], []
    for row in rows:
        item = dict(row)
        item["word_count"] = count_words(item.get("text", ""))
        (kept if item["word_count"] >= min_words else dropped).append(item)
    return kept, dropped


def deduplicate_rows(rows):
    """Split rows into (unique, dupes) by normalized text_key; keeps first.

    Pure function; dupes are reported with their row_ids, not dropped silently.
    """
    seen, unique, dupes = set(), [], []
    for row in rows:
        key = text_key(row.get("text", ""))
        if key and key in seen:
            dupes.append(row)
        else:
            seen.add(key)
            unique.append(row)
    return unique, dupes


def require_columns(header, required, name):
    """Fail loudly when required CSV columns are missing (never silent zero rows)."""
    missing = [c for c in required if c not in (header or [])]
    if missing:
        raise ValueError(f"{name}: missing required columns: {sorted(missing)}")
    return list(header)


def ensure_usable_rows(rows, name):
    """Fail loudly when no usable rows remain (never a silent empty report)."""
    if not rows:
        raise ValueError(f"{name}: zero usable rows after filtering")
    return rows


def load_labeled_rows(path, *, lang_col, text_col, source_label, name,
                       max_rows=0):
    """Load labeled rows with strict column/label validation (no torch).

    Returns (rows, info) where rows carry text/language/source/file/row_id.
    Missing columns, empty texts/labels and 'und' labels are counted, not
    silent: empty/und rows are excluded with counts; zero usable rows raises.
    """
    import csv
    from dataset_utils import read_csv
    with open(path, encoding="utf-8", newline="") as stream:
        header = csv.DictReader(stream).fieldnames or []
    require_columns(header, [lang_col, text_col], name)
    rows = [{"text": r.get(text_col, ""), "language": r.get(lang_col, ""),
             "source": source_label, "file": name,
             "row_id": i} for i, r in enumerate(read_csv(Path(path)))]
    n_empty = sum(1 for r in rows if not (r["language"] or "").strip()
                  or not (r["text"] or "").strip())
    rows = [r for r in rows if (r["language"] or "").strip()
            and (r["text"] or "").strip()]
    n_und = sum(1 for r in rows if r["language"].strip() == "und")
    rows = [r for r in rows if r["language"].strip() != "und"]
    if max_rows:
        rows = rows[:max_rows]
    ensure_usable_rows(rows, name)
    return rows, {"excluded_empty": n_empty, "excluded_und": n_und}


def select_firsts(records):
    """Split collected records into (firsts, dupes) by normalized_key_sha256.

    A view over REAL per-row inference results: no forwarding is repeated and
    no prediction is copied between rows. Empty hashes never dedupe, mirroring
    deduplicate_rows' empty-key rule.
    """
    seen, firsts, dupes = set(), [], []
    for record in records:
        key = record.get("normalized_key_sha256") or ""
        if key and key in seen:
            dupes.append(record)
        else:
            seen.add(key)
            firsts.append(record)
    return firsts, dupes


def _length_group_for(detector, text):
    cal = detector.calibration or {}
    needs_group = bool(
        cal.get("min_confidence_by_language_and_length")
        or detector._ambiguous_single_words
        or detector._single_word_language
        or cal.get("min_margin_by_length")
    )
    if not needs_group:
        return None
    from language_detector import evidence_profile
    case = cal.get("word_evidence_case_sensitive", False)
    group, _ = evidence_profile(text, case_sensitive=case)
    return group


def _member_predictions(detector, text):
    """Per-member best labels + agreement, recomputed on the same encoding."""
    import torch
    from language_detector import batch
    model = detector.model
    if not hasattr(model, "members"):
        return [detector.predict(text)], True
    ids, offsets = batch([text], **detector.encoding_options)
    with torch.inference_mode():
        labels, agree = [], None
        for member in model.members:
            labels.append(detector.languages[member(ids, offsets).argmax(dim=1).item()])
        _, agree_t = model.forward_with_agreement(ids, offsets)
        agree = bool(agree_t.item())
    return labels, agree


def _record_ids(text, row, index, source):
    # Privacy: the normalized text_key is NEVER persisted, only the SHA-256
    # of its UTF-8 bytes. Raw text hash stays for join/dedup keys.
    return {
        "source": row.get("source", source),
        "file": row.get("file"),
        "row_id": row.get("row_id", index),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "normalized_key_sha256": hashlib.sha256(
            text_key(text).encode("utf-8")).hexdigest(),
        "text_len_chars": len(text),
        "word_count": count_words(text),
    }


def collect_records(detector, rows, *, source="?", evidence_class,
                    include_text=False):
    """Collect one REAL prediction per row; asserts consistency with predict_details.

    Records carry source/file/row_id/hashes but NOT raw or normalized text
    unless include_text=True. evidence_class names the evidence SOURCE
    (see EVIDENCE_* constants); code_group keeps the runtime short/long.
    Divergence/decision errors carry row identifiers only, never text.
    """
    from language_detector import evidence_profile
    records = []
    for index, row in enumerate(rows):
        text, true = row.get("text", ""), row.get("language", "")
        ids = _record_ids(text, row, index, source)
        try:
            details = detector.predict_details(text)
        except ValueError as exc:
            record = {"true_language": true,
                      "predicted": "und", "best": "und",
                      "confidence": 0.0, "margin": 0.0,
                      "length_bucket": word_count_bucket(count_words(text)),
                      "code_group": None, "evidence_class": evidence_class,
                      "blocked_any": True,
                      "primary_block": "invalid_input",
                      "blocks": dict.fromkeys(BLOCK_ORDER, False),
                      "error": str(exc)}
            record.update(ids)
            if include_text:
                record["text"] = text
            records.append(record)
            continue
        group = _length_group_for(detector, text)
        cal = detector.calibration or {}
        case = cal.get("word_evidence_case_sensitive", False)
        _, single = evidence_profile(text, case_sensitive=case) if group is not None else (None, None)
        lex = detector._single_word_language.get(single)
        ambiguous = bool(single in detector._ambiguous_single_words)
        conflict = bool(lex is not None and lex != details["best_language"])
        members, agree = _member_predictions(detector, text)
        diag = diagnose_from_details(
            best=details["best_language"], confidence=details["confidence"],
            margin=details["margin"], length_group=group, calibration=cal,
            agreement=agree, ambiguous=ambiguous, lexical_conflict=conflict)
        if diag["blocked_any"] != details["uncertain"]:
            raise AssertionError(
                "diagnostics diverged from predict_details at "
                f"{ids['source']}/{ids['file']}/row {ids['row_id']}")
        if (details["language"] != "und") != (not diag["blocked_any"]):
            raise AssertionError(
                "decision mismatch vs predict_details at "
                f"{ids['source']}/{ids['file']}/row {ids['row_id']}")
        records.append({
            "true_language": true,
            "predicted": details["language"], "best": details["best_language"],
            "confidence": details["confidence"], "margin": details["margin"],
            "length_bucket": word_count_bucket(count_words(text)),
            "code_group": group, "evidence_class": evidence_class,
            "effective_threshold": diag["effective_threshold"],
            "threshold_source": diag["threshold_source"],
            "margin_floor": diag["margin_floor"],
            "member_predictions": members, "agreement": agree,
            "lexical_ambiguous": ambiguous, "lexical_conflict": conflict,
            "blocks": diag["blocks"], "blocked_any": diag["blocked_any"],
            "primary_block": diag["primary_block"],
            **ids,
            **({"text": text} if include_text else {}),
        })
    return records


def apply_ablation(blocks, disabled):
    """True when the record would be accepted with `disabled` gates ignored.

    One change per variant: only the named gates are ignored, every other
    condition (including both lexical gates) is evaluated unchanged.
    """
    return not any(v for k, v in (blocks or {}).items() if k not in disabled)


def variant_records(records, disabled):
    """Copy records with the ablated decision in 'predicted' (base kept).

    'predicted_v21' preserves the frozen v21 decision for delta accounting:
    recovered_correct (und -> correct) and new_errors (und -> wrong).
    """
    out = []
    for record in records:
        item = dict(record)
        item["predicted_v21"] = record.get("predicted")
        if record.get("primary_block") == "invalid_input":
            item["predicted"] = "und"
        else:
            item["predicted"] = record.get("best") if apply_ablation(
                record.get("blocks"), disabled) else "und"
        out.append(item)
    return out


def block_pair_counts(records):
    """Count unordered pairs of simultaneously-true blockades (not marginals)."""
    pairs = Counter()
    for record in records:
        active = sorted(k for k, v in (record.get("blocks") or {}).items() if v)
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                pairs[(active[i], active[j])] += 1
    return pairs


def summarize_records(records):
    """N/answered/correct/wrong/withheld + rates + per-language/length splits."""
    n = len(records)
    answered = sum(1 for r in records if r.get("predicted") != "und")
    correct = sum(1 for r in records if r.get("predicted") != "und"
                  and r.get("predicted") == r.get("true_language"))
    wrong = answered - correct
    per_language, per_bucket, per_group = {}, {}, {}
    for r in records:
        lang = r.get("true_language", "?")
        entry = per_language.setdefault(lang, {"n": 0, "answered": 0, "correct": 0, "wrong": 0})
        entry["n"] += 1
        if r.get("predicted") != "und":
            entry["answered"] += 1
            if r.get("predicted") == r.get("true_language"):
                entry["correct"] += 1
            else:
                entry["wrong"] += 1
        for key, table in (("length_bucket", per_bucket), ("code_group", per_group)):
            g = r.get(key)
            e = table.setdefault(str(g), {"n": 0, "answered": 0, "correct": 0, "wrong": 0})
            e["n"] += 1
            if r.get("predicted") != "und":
                e["answered"] += 1
                if r.get("predicted") == r.get("true_language"):
                    e["correct"] += 1
                else:
                    e["wrong"] += 1
    return {
        "n": n, "answered": answered, "correct": correct, "wrong": wrong,
        "withheld": n - answered,
        "coverage": answered / n if n else 0.0,
        "accepted_accuracy": correct / answered if answered else 0.0,
        "correct_answer_rate": correct / n if n else 0.0,
        "per_language": per_language,
        "per_length_bucket": per_bucket,
        "per_code_group": per_group,
    }
