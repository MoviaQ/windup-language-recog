"""Build a narrow diagnostic candidate (calibration-only change).

Two modes: legacy --zero-* behaviour zeroes the effective confidence
cutoffs for predicted en/es/bg; --selection applies a frozen fitted
selection (per-cell contextual thresholds). Raw network weights, margin
floors, ensemble agreement, lexical tables, temperature and the global
cutoff are left untouched in both modes. Base model.pt is only read,
never written.
"""
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys as _sys
if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))

CANDIDATE_NAME = "v22-confidence-en-es-bg"
CANDIDATE_LANGS = ("en", "es", "bg")


def relax_confidence(calibration, languages):
    """Return (new_calibration, changes) with confidence cutoffs zeroed.

    Pure function: zeroes min_confidence_by_language[lang] and every
    min_confidence_by_language_and_length[lang][group] for the given codes.
    The global cutoff is shared by all languages and stays untouched, so a
    code+group with no contextual entry still resolves upwards (documented
    in the manifest, e.g. bg+short -> global).
    """
    new_cal = copy.deepcopy(calibration or {})
    changes = {}
    by_lang = new_cal.setdefault("min_confidence_by_language", {})
    contextual = new_cal.setdefault("min_confidence_by_language_and_length", {})
    for lang in languages:
        if by_lang.get(lang) is not None:
            changes[f"min_confidence_by_language[{lang}]"] = [by_lang[lang], 0.0]
        by_lang[lang] = 0.0
        for group in list((contextual.get(lang) or {}).keys()):
            old = contextual[lang][group]
            if old != 0.0:
                changes[f"contextual[{lang}][{group}]"] = [old, 0.0]
            contextual[lang][group] = 0.0
    return new_cal, changes


def main():
    import argparse
    import hashlib
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="model.pt")
    parser.add_argument("--out", default="reports/candidates/v22-confidence-en-es-bg.pt")
    parser.add_argument("--candidate-name", default=CANDIDATE_NAME)
    parser.add_argument("--selection", default="",
                        help="frozen selection JSON from fit_confidence.py; "
                             "empty keeps the legacy zeroing behaviour")
    args = parser.parse_args()

    import torch
    base_path = (ROOT / args.base).resolve()
    out_path = (ROOT / args.out).resolve()
    base_bytes = base_path.read_bytes()
    checkpoint = torch.load(base_path, map_location="cpu", weights_only=True)
    if args.selection:
        import json as _json
        from diagnostics.fit_confidence import apply_selection
        selection = _json.loads((ROOT / args.selection).read_text(encoding="utf-8"))
        new_cal, changes = apply_selection(checkpoint.get("calibration", {}),
                                           selection)
        modification = ("Fitted per-cell confidence thresholds for predicted "
                        "en/es/bg (contextual writes only); margin, agreement, "
                        "lexical, temperature, global cutoff and all raw "
                        "weights unchanged.")
        name = args.candidate_name
    else:
        new_cal, changes = relax_confidence(checkpoint.get("calibration", {}),
                                            CANDIDATE_LANGS)
        modification = ("Zero effective confidence cutoffs for predicted "
                        "en/es/bg at language and contextual levels; margin, "
                        "agreement, lexical, temperature, global cutoff and "
                        "all raw weights unchanged.")
        name = CANDIDATE_NAME
    checkpoint["calibration"] = new_cal
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    manifest = {
        "candidate": name,
        "modification": modification,
        "base": {"path": str(base_path), "bytes": len(base_bytes),
                 "sha256": hashlib.sha256(base_bytes).hexdigest()},
        "checkpoint": {"path": str(out_path), "bytes": out_path.stat().st_size,
                       "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()},
        "changes": changes,
        "min_words_assumption": ("str.split on raw text "
                                 "(assumption; original export counting unknown)"),
        "deployment_status": "BLOCKED",
        "deployment_gates": ["frozen tickets", "independent holdout",
                             "fasttext matched evaluation"],
    }
    (out_path.with_suffix(".manifest.json")).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate": name, "changes": changes,
                      "sha256": manifest["checkpoint"]["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
