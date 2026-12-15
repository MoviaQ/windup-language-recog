"""Append CommonVoice sentences to an existing corpus.

CommonVoice transcript files are streamed from Hugging Face (the ``transcript``
directory, no audio) and only the ``sentence`` column is used. Sentences are
CC0 by the dataset card. Rows go through the release preprocessing, the
duplicate key check against the base corpus, and the FLORES leak guard, then
are capped per language, exactly like ``augment_corpus.py`` does for OpenLID.

The base corpus is streamed unchanged; validation stays the base validation
set, so a comparison against v23 changes only the training distribution.

Example:

    .venv/bin/python tools/augment_commonvoice.py \\
        --base-dir data/prepared_v3_enes --out data/prepared_v24 \\
        --languages en es fr de pl --cap-per-language 60000
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataset_utils import text_key  # noqa: E402
from ticket_text import normalize_ticket_text  # noqa: E402

try:  # script mode (python tools/augment_commonvoice.py) puts tools/ on the path
    from build_extra_corpus import flores_keys, is_leak  # noqa: E402
except ImportError:  # imported as a package (tests)
    from tools.build_extra_corpus import flores_keys, is_leak  # noqa: E402

DEFAULT_REPO = "fsicoli/common_voice_17_0"
# Sentinel for a text key that the base corpus already stores under two labels.
MULTI_LABEL = "\0multi"
# Our 100 codes that CommonVoice publishes under a different directory name.
# Our codes whose CommonVoice directory has a different name. `ku` is absent on
# purpose: CommonVoice publishes Kurmanji (`kmr`) and Sorani (`ckb`) separately,
# and our `ku` label mixes both, so it is not a supported source here.
CV_DIR = {"nb": None, "zh": "zh-CN", "hy": "hy-AM", "ne": "ne-NP", "sv": "sv-SE",
          "pa": "pa-IN", "ku": None}
# A few codes have only the per-clip files; these carry a ``sentence`` column too.
FALLBACK_FILES = ("validated_sentences.tsv", "train.tsv", "other.tsv", "validated.tsv")


def cv_url(repo: str, code: str, name: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/transcript/{code}/{name}"


def available_files(repo: str, code: str) -> list[str]:
    """Which transcript files exist for a language.

    A missing language is an empty list; anything else (network, 5xx, bad JSON)
    is raised, so a broken download never turns into a quietly smaller corpus.
    """
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/transcript/{code}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            entries = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return []
        raise
    return [entry["path"].split("/")[-1] for entry in entries]


def sentence_rows(lines) -> list[str]:
    """Sentences from the TSV rows of a CommonVoice transcript file."""
    reader = csv.reader(lines, delimiter="\t")
    header = next(reader, None)
    if not header or "sentence" not in header:
        raise ValueError(f"no 'sentence' column in header {header!r}")
    column = header.index("sentence")
    out = []
    for row in reader:
        if len(row) > column:
            text = row[column]
            if text:
                out.append(text)
    return out


def stream_sentences(repo: str, code: str, stats: Counter, local_dir: Path | None = None) -> list[str]:
    """Return one language's raw sentences, from a local directory or Hugging Face."""
    if local_dir is not None:
        directory = local_dir / code
        name = next((n for n in FALLBACK_FILES if (directory / n).is_file()), None)
        if name is None:
            stats[f"missing_language:{code}"] += 1
            return []
        print(f"  {code}: {name} (local)", flush=True)
        with (directory / name).open(encoding="utf-8", newline="") as handle:
            return sentence_rows(handle)
    names = available_files(repo, code)
    if not names:
        stats[f"missing_language:{code}"] += 1
        return []
    name = next((n for n in FALLBACK_FILES if n in names), None)
    if name is None:
        stats[f"no_transcript_file:{code}"] += 1
        return []
    request = urllib.request.Request(cv_url(repo, code, name), headers={"User-Agent": "windup-corpus"})
    print(f"  {code}: {name}", flush=True)
    with urllib.request.urlopen(request, timeout=300) as response:
        raw = io.TextIOWrapper(response, encoding="utf-8", newline="")
        return sentence_rows(raw)


def flores_keys_from_dir(flores_dir: Path, shingle: int = 5) -> tuple[set[str], list[str]]:
    """Leak-guard keys for every FLORES dev and devtest line, read straight from the split files.

    Devtest is guarded too: training on it would invalidate the reporting set.
    Reading the directory avoids writing a devtest CSV, which the export tool
    deliberately refuses to produce. Both splits are required: a guard that
    silently covers only `dev` would let devtest rows into training.
    """
    keys: set[str] = set()
    used: list[str] = []
    for split in ("dev", "devtest"):
        directory = flores_dir / split
        if not directory.is_dir() or not any(path.is_file() for path in directory.iterdir()):
            raise ValueError(f"{flores_dir} has no readable '{split}' split; both dev and devtest are required")
        used.append(str(directory))
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                keys.add(text_key(line))
                words = text_key(line).split()
                for i in range(max(0, len(words) - shingle + 1)):
                    keys.add("sh:" + " ".join(words[i:i + shingle]))
    return keys, used


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path, default=Path("data/prepared_v3_enes"))
    parser.add_argument("--out", type=Path, default=Path("data/prepared_v24"))
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--local-dir", type=Path,
                        help="Read {code}/validated_sentences.tsv from disk instead of Hugging Face")
    parser.add_argument("--languages", nargs="+", default=["en", "es", "fr", "de", "pl"])
    parser.add_argument("--cap-per-language", type=int, default=60_000)
    parser.add_argument("--min-chars", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=240)
    parser.add_argument("--flores-csv", type=Path, action="append", default=[])
    parser.add_argument("--flores-dir", type=Path,
                        help="FLORES dev and devtest files; both splits guard against leaks")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Build even when a requested language has no transcript; default is to stop")
    args = parser.parse_args(argv)
    if args.cap_per_language < 1:
        parser.error("--cap-per-language must be positive")
    if args.out.resolve() == args.base_dir.resolve():
        parser.error("--out must differ from --base-dir; the copy would truncate the base corpus")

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
    if args.flores_dir is not None:
        if not args.flores_dir.is_dir():
            raise SystemExit(f"--flores-dir is not a directory: {args.flores_dir}")
        try:
            directory_keys, directory_used = flores_keys_from_dir(args.flores_dir)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        flores |= directory_keys
        used_flores.extend(directory_used)
    if not used_flores:
        raise SystemExit("No FLORES source for the leak guard (--flores-csv or --flores-dir)")
    print(f"FLORES leak keys: {len(flores):,} from {len(used_flores)} source(s)", flush=True)

    # The base builder keeps one label per text key (``cross_label_keys``). Match
    # that here: a candidate is a duplicate when its key already occurs under ANY
    # label, otherwise the same text would train as two different languages.
    # Measured on the 2026-12-14 build: 268 of 817,329 appended rows collided with
    # a base row under another label, and 12 collided across the added languages.
    base_labels: dict[str, str] = {}
    with (args.base_dir / "train.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = text_key(row.get("text") or "")
            if not key:
                continue
            label = row.get("language") or ""
            known = base_labels.get(key)
            if known is None:
                base_labels[key] = label
            elif known != label:
                base_labels[key] = MULTI_LABEL
    print(f"base keys: {len(base_labels):,}", flush=True)

    added: dict[str, list[str]] = {code: [] for code in args.languages}
    dropped: Counter = Counter()
    missing: list[str] = []
    for code in args.languages:
        directory = CV_DIR.get(code, code)
        if directory is None:
            missing.append(f"{code} (no CommonVoice directory for this label)")
            continue
        raw = stream_sentences(args.repo, directory, dropped, args.local_dir)
        if not raw:
            missing.append(f"{code} (no transcript)")
            continue
        print(f"  {code}: {len(raw):,} raw sentences", flush=True)
        for text in raw:
            if len(added[code]) >= args.cap_per_language:
                break
            cleaned = normalize_ticket_text(text)
            letters = sum(char.isalpha() for char in cleaned)
            if letters < args.min_chars:
                dropped["too_short"] += 1
                continue
            if len(cleaned) > args.max_chars:
                dropped["too_long"] += 1
                continue
            key = text_key(cleaned)
            if not key or is_leak(key, flores):
                dropped["leak_or_empty"] += 1
                continue
            if key in base_labels:
                dropped["duplicate"] += 1
                continue
            base_labels[key] = code
            added[code].append(cleaned)
        print(f"{code}: added {len(added[code]):,}", flush=True)

    if missing and not args.allow_missing:
        raise SystemExit("No CommonVoice transcripts for: " + ", ".join(missing)
                         + "; fix the language list or pass --allow-missing")
    if not any(added.values()) and not args.allow_missing:
        raise SystemExit("Nothing was added for any requested language; refusing to write a copy of the base corpus")

    args.out.mkdir(parents=True, exist_ok=True)
    stale_manifest = args.out / "manifest.json"
    if stale_manifest.exists():
        stale_manifest.unlink()  # a leftover manifest must not describe a half-written corpus
    tmp_train = args.out / "train.csv.tmp"
    tmp_valid = args.out / "valid.csv.tmp"
    tmp_manifest = args.out / "manifest.json.tmp"
    base_rows = 0
    with tmp_train.open("w", encoding="utf-8", newline="") as out_stream:
        writer = csv.writer(out_stream)
        writer.writerow(["text", "language"])
        with (args.base_dir / "train.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                writer.writerow([row["text"], row["language"]])
                base_rows += 1
        for code in args.languages:
            for text in added[code]:
                writer.writerow([text, code])
    shutil.copyfile(args.base_dir / "valid.csv", tmp_valid)

    counts = {code: len(added[code]) for code in args.languages}
    updated = dict(manifest)
    updated["train_rows"] = base_rows + sum(counts.values())
    previous = manifest.get("augmented")
    if previous:
        updated["augmented_history"] = [*manifest.get("augmented_history", []), previous]
    updated["augmented"] = {
        "source": f"CommonVoice ({args.repo}), CC0 sentences",
        "base_dir": str(args.base_dir),
        "languages": counts,
        "flores_guard_files": used_flores,
        "dropped": dict(dropped.most_common(20)),
    }
    updated["per_language_note"] = (
        "per_language and counts describe the base corpus; rows appended by this tool "
        "are recorded in augmented.languages only")
    tmp_manifest.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    os.replace(tmp_valid, args.out / "valid.csv")
    os.replace(tmp_train, args.out / "train.csv")
    os.replace(tmp_manifest, args.out / "manifest.json")
    print(json.dumps(updated["augmented"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
