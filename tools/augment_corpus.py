"""Append new English/Spanish rows from OpenLID-v3 to an existing corpus.

Only sources on the shared licence allowlist are used; everything else is
dropped (the English file is 96% ``xlsum``, which is non-commercial). Rows are
cleaned with the release preprocessing, deduplicated by ``text_key`` against
the base corpus and against FLORES, and capped per language.

The base corpus is copied unchanged (streamed, no memory blow-up); the new
rows are appended to ``train.csv``. Validation stays the base validation set so
the comparison against v23 changes only the training distribution.

Example:

    .venv/bin/python tools/augment_corpus.py \\
        --base-dir data/prepared_v3 --out data/prepared_v3_enes \\
        --languages en es --cap-per-language 250000
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset_utils import text_key  # noqa: E402
from ticket_text import normalize_ticket_text  # noqa: E402

from build_extra_corpus import allowed_openlid_sources, flores_keys, is_leak  # noqa: E402

PARQUET_FOR_CODE = {"en": "eng_Latn", "es": "spa_Latn", "pl": "pol_Latn"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path, default=Path("data/prepared_v3"))
    parser.add_argument("--openlid-dir", type=Path, default=Path("data/raw_openlid"))
    parser.add_argument("--out", type=Path, default=Path("data/prepared_v3_enes"))
    parser.add_argument("--languages", nargs="+", default=["en", "es"])
    parser.add_argument("--cap-per-language", type=int, default=250_000,
                        help="maximum NEW rows appended per language")
    parser.add_argument("--min-chars", type=int, default=8)
    parser.add_argument("--flores-csv", type=Path, action="append",
                        default=[ROOT / "reports" / "flores_dev.csv"])
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args(argv)
    if args.cap_per_language < 1:
        parser.error("--cap-per-language must be positive")

    manifest = json.loads((args.base_dir / "manifest.json").read_text(encoding="utf-8"))
    languages = manifest["languages"]
    unknown = [code for code in args.languages if code not in languages]
    if unknown:
        raise SystemExit(f"Languages outside the base label set: {unknown}")

    flores: set[str] = set()
    used_flores: list[str] = []
    for path in args.flores_csv:
        if path.is_file():
            flores |= flores_keys(path)
            used_flores.append(str(path))
    if not used_flores:
        raise SystemExit("No FLORES CSV for the leak guard (--flores-csv)")

    # Keys already present for the target languages: enough to deduplicate the
    # rows we are about to add, without holding all 14.9M base rows in memory.
    existing: dict[str, set[str]] = {code: set() for code in args.languages}
    with (args.base_dir / "train.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            code = row.get("language")
            if code in existing:
                existing[code].add(text_key(row.get("text") or ""))
    print("base keys:", {code: len(keys) for code, keys in existing.items()}, flush=True)

    allowed = allowed_openlid_sources()
    added: dict[str, list[str]] = {code: [] for code in args.languages}
    dropped: Counter = Counter()
    try:
        import pyarrow.parquet as pq
    except ImportError as error:  # pragma: no cover - environment guard
        raise SystemExit("Reading OpenLID parquet needs pyarrow.") from error
    for code in args.languages:
        path = args.openlid_dir / f"{PARQUET_FOR_CODE[code]}.parquet"
        if not path.is_file():
            dropped[f"missing_file:{code}"] += 1
            continue
        table = pq.read_table(path, columns=["text", "source"])
        texts = table.column("text").to_pylist()
        sources = table.column("source").to_pylist()
        for text, source in zip(texts, sources):
            if len(added[code]) >= args.cap_per_language:
                break
            if source not in allowed:
                dropped[f"source:{source}"] += 1
                continue
            cleaned = normalize_ticket_text(text or "")
            if sum(char.isalpha() for char in cleaned) < args.min_chars:
                dropped["short"] += 1
                continue
            key = text_key(cleaned)
            if not key or is_leak(key, flores):
                dropped["leak_or_empty"] += 1
                continue
            if key in existing[code]:
                dropped["duplicate"] += 1
                continue
            existing[code].add(key)
            added[code].append(cleaned)
        print(f"{code}: added {len(added[code]):,}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.csv").open("w", encoding="utf-8", newline="") as out_stream:
        writer = csv.writer(out_stream)
        writer.writerow(["text", "language"])
        with (args.base_dir / "train.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                writer.writerow([row["text"], row["language"]])
        for code in args.languages:
            for text in added[code]:
                writer.writerow([text, code])
    shutil.copyfile(args.base_dir / "valid.csv", args.out / "valid.csv")

    new_counts = Counter()
    for code in args.languages:
        new_counts[code] = len(added[code])
    updated = dict(manifest)
    updated["train_rows"] = manifest.get("train_rows", 0) + sum(new_counts.values())
    updated["augmented"] = {
        "base_dir": str(args.base_dir),
        "languages": {code: new_counts[code] for code in args.languages},
        "flores_guard_files": used_flores,
        "dropped": dict(dropped.most_common(20)),
    }
    (args.out / "manifest.json").write_text(
        json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(updated["augmented"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
