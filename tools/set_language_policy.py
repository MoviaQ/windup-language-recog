"""Set per-language acceptance thresholds in a release .npz without touching weights.

The stored policy already supports a per-language confidence cutoff
(``min_confidence_by_language``) and, since this tool was added, a per-language
top-2 margin floor (``min_margin_by_language``). Both win over the global and
per-length values for the predicted language, so one language can be made more
permissive without loosening the others.

This tool only rewrites ``__meta__.npy``: every weight array is copied byte for
byte, so predictions change only through the policy. Thresholds must come from
the validation split the policy is fitted on; diagnostic test labels are for
reporting only.

Example:

    .venv/bin/python tools/set_language_policy.py --input model.npz \\
        --output model-en.npz --min-confidence-by-language '{"en": 0.5}' \\
        --min-margin-by-language '{"en": 0.3}' --note "en coverage, fitted on FLORES dev"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy_runtime  # noqa: E402

POLICY_KEYS = ("min_confidence_by_language", "min_margin_by_language")


def parse_thresholds(raw: str | None, key: str, languages: set[str]) -> dict[str, float]:
    """Parse a JSON object of language -> threshold, refusing bad input."""
    if raw is None:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{key}: not valid JSON ({error})") from error
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{key}: expected a non-empty JSON object")
    parsed: dict[str, float] = {}
    for language, threshold in value.items():
        if language not in languages:
            raise ValueError(f"{key}: unknown language {language!r}")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError(f"{key}[{language}]: threshold must be a number")
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"{key}[{language}]: threshold must be within [0, 1]")
        parsed[language] = float(threshold)
    return parsed


def update(input_path: Path, output_path: Path, confidence: dict[str, float],
           margin: dict[str, float], note: str | None) -> dict:
    """Write a copy of ``input_path`` with the given per-language thresholds."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("refusing to overwrite the input model; give another --output")
    if output_path.exists():
        raise ValueError(f"{output_path} exists; refusing to overwrite")
    # Single canonical load: validates the format and that the file loads.
    meta, member_arrays = numpy_runtime.load_npz_parts(input_path)
    languages = set(meta["languages"])
    for key, values in zip(POLICY_KEYS, (confidence, margin)):
        unknown = set(values) - languages
        if unknown:
            raise ValueError(f"{key}: unknown language(s) {sorted(unknown)}")
    calibration = dict(meta.get("calibration") or {})
    if not calibration:
        raise ValueError(f"{input_path} has no calibration; fit one before editing the policy")
    for key, values in zip(POLICY_KEYS, (confidence, margin)):
        if values:
            merged = dict(calibration.get(key) or {})
            merged.update(values)
            calibration[key] = dict(sorted(merged.items()))
    if note:
        calibration["per_language_rule"] = note
    meta["calibration"] = calibration

    # Single canonical save: validates the JSON round trip and loadability.
    numpy_runtime.save_npz(output_path, meta, member_arrays)
    return calibration


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-confidence-by-language")
    parser.add_argument("--min-margin-by-language")
    parser.add_argument("--note", help="One line stored as calibration.per_language_rule")
    args = parser.parse_args(argv)
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if not (args.min_confidence_by_language or args.min_margin_by_language):
        parser.error("give --min-confidence-by-language and/or --min-margin-by-language")
    try:
        meta, _ = numpy_runtime.load_npz_parts(args.input)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    languages = set(meta["languages"])
    try:
        confidence = parse_thresholds(args.min_confidence_by_language,
                                      "min_confidence_by_language", languages)
        margin = parse_thresholds(args.min_margin_by_language, "min_margin_by_language", languages)
        calibration = update(args.input, args.output, confidence, margin, args.note)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.output}")
    for key in POLICY_KEYS:
        if key in calibration:
            print(f"  {key}: {calibration[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
