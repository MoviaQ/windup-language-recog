"""Build the 188-label set and its FLORES-200 map (milestone M1, step 1-2).

Reads the M0 inventory, keeps languages with at least one training source, and
writes:

* ``data/languages-188.json`` — code -> name, the 100 existing labels first and
  the 88 new ones after them;
* ``data/flores188_map.json`` — label -> FLORES-200 file, the inverse map, and
  the sources recorded for each new label.

Codes are ISO 639-1 where one exists and does not collide with an existing label,
otherwise ISO 639-3. One label per language, no script labels: a language with
two FLORES files keeps the primary script chosen by the M0 inventory.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pycountry

from evaluate_flores import FLORES_FOR_CODE

ROOT = Path(__file__).resolve().parents[1]

# pycountry has no name for a few ISO 639-3 codes used by FLORES.
NAME_OVERRIDES = {"ajp": "South Levantine Arabic"}

# Wikipedia editions that are not named after the ISO 639-3 code. ``bh`` is the
# Bihari edition, in practice written in Bhojpuri; ``zh-yue`` is Cantonese.
WIKI_ALIASES = {"bho": "bh", "yue": "zh-yue"}


def choose_label(code: str, existing: set[str]) -> str:
    """ISO 639-1 when it exists and is free, otherwise the ISO 639-3 code."""
    language = pycountry.languages.get(alpha_3=code)
    alpha_2 = getattr(language, "alpha_2", None) if language else None
    if alpha_2 and alpha_2 not in existing:
        return alpha_2
    return code


def language_name(code: str) -> str:
    if code in NAME_OVERRIDES:
        return NAME_OVERRIDES[code]
    language = pycountry.languages.get(alpha_3=code)
    return getattr(language, "name", None) or code


def build_label_set(
    existing: dict[str, dict],
    inventory: list[dict],
    flores_for_code: dict[str, str],
) -> tuple[dict[str, dict], dict]:
    """Return (languages, flores_map) for the existing labels plus new rows."""
    label_to_flores = {code: flores_for_code[code] for code in existing}
    files_map = {code: [flores_for_code[code]] for code in existing}
    sources: dict[str, dict] = {}
    languages = dict(existing)

    used = set(existing)
    additions: list[tuple[str, dict]] = []
    for row in inventory:
        code = row["code"]
        label = choose_label(code, used)
        if label in used:
            raise ValueError(f"label collision for {code}: {label}")
        used.add(label)
        additions.append((label, row))
    # Stable output order: the existing labels keep their order, new ones sort.
    for label, row in sorted(additions):
        languages[label] = {"name": language_name(row["code"])}
        label_to_flores[label] = row["primary_flores"]
        files_map[label] = row.get("flores_files", row["primary_flores"]).split("|")
        entry: dict = {}
        if row.get("madlad_code"):
            entry["madlad"] = row["madlad_code"]
        wiki_code = row.get("wiki_code") or WIKI_ALIASES.get(row["code"])
        if wiki_code:
            entry["wikipedia"] = wiki_code
        if int(row.get("tatoeba_bytes") or 0):
            entry["tatoeba"] = row["code"]
        if row.get("openlid_files"):
            entry["openlid"] = row["openlid_files"].split("|")
        sources[label] = entry

    duplicate_files = len(label_to_flores) != len(set(label_to_flores.values()))
    if duplicate_files:
        raise ValueError("two labels map to the same FLORES file")
    for code, flores in flores_for_code.items():
        if label_to_flores[code] != flores:
            raise ValueError(f"existing label {code} moved from {flores}")

    document = {
        "about": (
            "Label to FLORES-200 file map for the 188-language model. One label "
            "per language; a language with several FLORES files keeps the primary "
            "script. Existing labels match tools/evaluate_flores.py FLORES_FOR_CODE. "
            "sources maps each new label to the per-source code each site uses "
            "(MADLAD and Wikipedia prefer ISO 639-1, Tatoeba and OpenLID use 639-3)."
        ),
        "labels": label_to_flores,
        "flores": {flores: label for label, flores in label_to_flores.items()},
        "files": files_map,
        "sources": sources,
    }
    return languages, document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path, default=ROOT / "data/languages.json")
    parser.add_argument("--inventory", type=Path, default=ROOT / "reports/m0/language_inventory.csv")
    parser.add_argument("--out-languages", type=Path, default=ROOT / "data/languages-188.json")
    parser.add_argument("--out-map", type=Path, default=ROOT / "data/flores188_map.json")
    parser.add_argument("--min-sources", type=int, default=1)
    args = parser.parse_args(argv)

    existing = json.loads(args.existing.read_text(encoding="utf-8"))
    with args.inventory.open(encoding="utf-8", newline="") as stream:
        inventory = [
            row
            for row in csv.DictReader(stream)
            if int(row["non_flores_sources"]) >= args.min_sources
        ]
    if not inventory:
        parser.error(f"{args.inventory} has no rows with at least {args.min_sources} sources")

    languages, document = build_label_set(existing, inventory, FLORES_FOR_CODE)
    if len(languages) != 188:
        parser.error(f"expected 188 labels, got {len(languages)} (inventory changed?)")

    args.out_languages.write_text(
        json.dumps(languages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.out_map.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {args.out_languages} ({len(languages)} labels) and "
        f"{args.out_map} ({len(document['labels'])} files)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
