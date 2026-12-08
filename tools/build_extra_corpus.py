"""Build the merged weak-label training corpus (E2.3 data).

Sources (both approved by the owner on 2026-12-08):

* OpenLID-v3 parquet files (``data/raw_openlid/{lang}_{Script}.parquet``),
  columns ``text,language,source``. Two sources are excluded from the start:
  ``pilar`` (ast, CC0) and ``koumankanmtdyufr`` (bm) are pending a licence
  decision and abort their files in past builds; here they are dropped row
  by row instead of dropping the whole language.
* SMOL sentence pairs (``data/raw_smol/smolsent/*.jsonl``, fields
  ``sl``/``tl``/``src``/``trg``). The non-English side (``trg``, labelled by
  ``tl``) is used; files that translate into English (``xx_en``) contribute
  only their English side, so the other direction is lost for those pairs.
  GATITOS token-level rows are not used (they are word lists, not sentences).

Everything is capped per language, cleaned with the release preprocessing,
filtered for duplicate/empty rows, and written as ``train.csv``/``valid.csv``
plus a manifest that ``train_model.py`` understands. FLORES dev and devtest
sentences are removed (exact match or shingle overlap) so the new corpus
cannot leak evaluation text.

Example:

    .venv/bin/python tools/build_extra_corpus.py --openlid-dir data/raw_openlid \\
        --smol-dir data/raw_smol --out data/prepared_extra --cap 50000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset_utils import text_key  # noqa: E402
from ticket_text import normalize_ticket_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_SOURCES = {"pilar", "koumankanmtdyufr", "bhojpuri", "manipuri"}


def excluded_openlid_sources() -> set[str]:
    """Tags the main pipeline rejects, with the reason (licence or owner)."""
    from prepare_multidomain_data import OPENLID_EXCLUDED_TAGS

    return set(OPENLID_EXCLUDED_TAGS)


def allowed_openlid_sources() -> set[str]:
    """OpenLID tags with a permissive licence, shared with the main pipeline.

    prepare_multidomain_data keeps the authoritative allowlist (each tag with
    its licence). Reusing it means this builder cannot silently pull a
    non-commercial source (xlsum, leipzig, til, afriqa, ...) into training.
    """
    from prepare_multidomain_data import OPENLID_ALLOWED_TAGS

    return set(OPENLID_ALLOWED_TAGS)


def flores_keys(flores_csv: Path, shingle: int = 5) -> set[str]:
    """Exact keys plus shingle keys of every FLORES line (leak guard)."""
    exact: set[str] = set()
    for row in csv.DictReader(flores_csv.open(encoding="utf-8")):
        text = row.get("text") or ""
        exact.add(text_key(text))
        words = text_key(text).split()
        for i in range(max(0, len(words) - shingle + 1)):
            exact.add("sh:" + " ".join(words[i : i + shingle]))
    return exact


def is_leak(text_key_value: str, flores: set[str], shingle: int = 5) -> bool:
    if text_key_value in flores:
        return True
    words = text_key_value.split()
    for i in range(max(0, len(words) - shingle + 1)):
        if "sh:" + " ".join(words[i : i + shingle]) in flores:
            return True
    return False


# ISO 639-3 codes that mean one of our labels but are not the GlotLID stems.
SOURCE_ALIASES = {
    "ara": "ar",   # macrolanguage; GlotLID labels the standard as arb
    "fil": "tl",   # Filipino and Tagalog share the shipped label
    "uzn": "uz",   # Northern Uzbek
    "ckb": "ku",   # Sorani is the shipped Kurdish label
    "nob": "nb",
    "zsm": "ms",
    "swh": "sw",
    "plt": "mg",
    "gaz": "om",
    "hbs": None,   # BCMS macrolanguage: deliberately not mapped
}

# Codes that exist upstream but must not be folded into a broader label:
# they are distinct varieties (or another language) and would add label noise.
SOURCE_DROPPED_CODES = {
    "azb": "Southern Azerbaijani, not az",
    "arz": "Egyptian Arabic, not MSA",
    "acm": "Mesopotamian Arabic",
    "ajp": "South Levantine Arabic",
    "apc": "North Levantine Arabic",
    "ary": "Moroccan Arabic",
    "arb": "",     # handled by the label map, kept here only for clarity
}


def normalise_source_code(code: str) -> str:
    """Strip region/script suffixes: ``ar-MA`` -> ``ar``, ``zh-Hant`` -> ``zh``."""
    base = code.replace("_", "-").split("-")[0].lower()
    return SOURCE_ALIASES.get(base, base)


def code_from_script(label: str, inverse: dict[str, str]) -> str | None:
    """``kab_Latn`` -> our two-letter code via the GlotLID label map."""
    if label in inverse:
        return inverse[label]
    stem = label.split("_")[0]
    if stem in SOURCE_DROPPED_CODES:
        return None
    return inverse.get(stem) or SOURCE_ALIASES.get(stem)


def load_language_list(path: Path) -> list[str]:
    """Accept either a code->name map or a plain list (both exist in data/)."""
    document = json.loads(path.read_text(encoding="utf-8"))
    return list(document) if isinstance(document, dict) else list(document)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--openlid-dir", type=Path, default=Path("data/raw_openlid"))
    parser.add_argument("--smol-dir", type=Path, default=Path("data/raw_smol"))
    parser.add_argument("--out", type=Path, default=Path("data/prepared_extra"))
    parser.add_argument("--languages", type=Path, default=ROOT / "data" / "languages.json")
    parser.add_argument("--label-map", type=Path, default=ROOT / "data" / "glotlid_labels.json")
    parser.add_argument("--flores-csv", type=Path, nargs="*",
                        default=[ROOT / "reports" / "flores_dev.csv"])
    parser.add_argument("--cap", type=int, default=50_000)
    parser.add_argument("--valid-per-language", type=int, default=300)
    parser.add_argument("--min-chars", type=int, default=8)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--no-smol", action="store_true")
    parser.add_argument(
        "--openlid-sources",
        choices=("allowlist", "all"),
        default="allowlist",
        help="allowlist keeps only OpenLID tags with a permissive licence "
        "(shared with prepare_multidomain_data); 'all' is for experiments that "
        "must not ship and still drops the named excluded sources",
    )
    args = parser.parse_args(argv)
    languages = load_language_list(args.languages)
    label_map = json.loads(args.label_map.read_text(encoding="utf-8"))["labels"]
    inverse: dict[str, str] = {}
    for code, labels in label_map.items():
        if code not in languages:
            continue
        for label in labels:
            inverse.setdefault(label, code)
            inverse.setdefault(label.split("_")[0], code)
    language_set = set(languages)
    flores: set[str] = set()
    used_flores: list[str] = []
    for csv_path in args.flores_csv:
        if csv_path.is_file():
            flores |= flores_keys(csv_path)
            used_flores.append(str(csv_path))
    if not used_flores:
        raise SystemExit(
            "No FLORES CSV found for the leak guard (--flores-csv); refusing to "
            "build a corpus that cannot be checked against the benchmarks."
        )
    print(f"languages: {len(languages)}; FLORES leak keys: {len(flores)}", flush=True)

    # Deterministic per-row draw so a re-run keeps the same subset.
    def keep(text: str) -> bool:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % 1000 < 500

    per_language: dict[str, list[str]] = defaultdict(list)
    sources: Counter = Counter()
    dropped: Counter = Counter()

    def add(code: str, text: str, source: str) -> None:
        # The keep() hash already samples 50% deterministically, so collection
        # order is arbitrary and the buffer can stop at the cap. This bounds
        # memory to cap strings per language (5M rows at --cap 50000).
        if len(per_language[code]) >= args.cap:
            return
        cleaned = normalize_ticket_text(text)
        if sum(char.isalpha() for char in cleaned) < args.min_chars:
            dropped["short"] += 1
            return
        key = text_key(cleaned)
        if not key or is_leak(key, flores):
            dropped["leak_or_empty"] += 1
            return
        if not keep(key):
            return
        per_language[code].append(cleaned)
        sources[source] += 1

    # SMOL first: it is small (roughly 1-5k sentences per language), and if
    # OpenLID ran first its cap would fill before any SMOL row is read.
    # SMOL sentence pairs: {sl: "en", tl: <code>, src: English, trg: <language>}
    if not args.no_smol and args.smol_dir.is_dir():
        for path in sorted(args.smol_dir.glob("smolsent/*.jsonl")):
            for line in path.open(encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw_code = str(row.get("tl") or "")
                if raw_code.split("-")[0].lower() in SOURCE_DROPPED_CODES:
                    dropped["smol_dropped_variety"] += 1
                    continue
                code = normalise_source_code(raw_code)
                if code not in language_set:
                    dropped["smol_unmapped"] += 1
                    continue
                text = row.get("trg") or ""
                if text:
                    add(code, str(text), "smol")

    # OpenLID-v3 parquet
    parquet_files = sorted(args.openlid_dir.glob("*.parquet")) if args.openlid_dir.is_dir() else []
    allowed_sources = allowed_openlid_sources() if parquet_files else set()
    excluded_sources = excluded_openlid_sources() if parquet_files else set()
    if parquet_files:
        try:
            import pyarrow.parquet as pq
        except ImportError as error:  # pragma: no cover - environment guard
            raise SystemExit("Reading OpenLID parquet needs pyarrow.") from error
        for path in parquet_files:
            label = path.stem
            code = code_from_script(label, inverse)
            if code is None:
                dropped["unmapped_label"] += 1
                continue
            table = pq.read_table(path, columns=["text", "source"])
            texts = table.column("text").to_pylist()
            source_column = table.column("source").to_pylist()
            for text, source in zip(texts, source_column):
                if source in EXCLUDED_SOURCES:
                    dropped["excluded_source"] += 1
                    continue
                if source in excluded_sources:
                    dropped["source_excluded_by_policy"] += 1
                    continue
                if args.openlid_sources == "allowlist" and source not in allowed_sources:
                    dropped["source_not_allowlisted"] += 1
                    continue
                add(code, text, f"openlid:{source}")

    args.out.mkdir(parents=True, exist_ok=True)
    rng = __import__("random").Random(args.seed)
    train_rows: list[tuple[str, str]] = []
    valid_rows: list[tuple[str, str]] = []
    for code in languages:
        rows = per_language.get(code, [])
        # The same cleaned text can arrive from several upstream files; it
        # must not sit in both train and valid.
        seen: set[str] = set()
        unique_rows = []
        for text in rows:
            key = text_key(text)
            if key in seen:
                dropped["duplicate_rows"] += 1
                continue
            seen.add(key)
            unique_rows.append(text)
        rows = unique_rows
        rng.shuffle(rows)
        capped = rows[: args.cap]
        valid_count = min(args.valid_per_language, max(1, args.cap // 10))
        valid = capped[:valid_count]
        train = capped[valid_count:]
        valid_rows.extend((text, code) for text in valid)
        train_rows.extend((text, code) for text in train)
    for name, rows in (("train.csv", train_rows), ("valid.csv", valid_rows)):
        with (args.out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["text", "language"])
            writer.writerows(rows)
    counts = Counter(code for _, code in train_rows)
    manifest = {
        "languages": languages,
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "cap_per_language": args.cap,
        "openlid_sources_mode": args.openlid_sources,
        "flores_guard_files": used_flores,
        "smol_files": len(list((args.smol_dir / "smolsent").glob("*.jsonl")))
        if (args.smol_dir / "smolsent").is_dir() else 0,
        "openlid_files": len(parquet_files),
        "sources": dict(sources.most_common()),
        "dropped": dict(dropped.most_common()),
        "per_language": dict(sorted(counts.items(), key=lambda item: -item[1])),
        "smallest": sorted(counts.items(), key=lambda item: item[1])[:15],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("train_rows", "valid_rows", "sources", "dropped")},
                     indent=2), flush=True)
    print("smallest:", manifest["smallest"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
