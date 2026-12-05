"""Inventory training-data availability for the 200-language roadmap (M0).

Reads the FLORES-200 file list, removes the languages the 100-code model already
covers, and probes four sources for each remaining language: OpenLID-v3,
MADLAD-400, Wikipedia and Tatoeba. Writes a CSV and a JSON summary in the order a
human should read them: languages with several independent sources first,
FLORES-only languages last.

Nothing is downloaded beyond file listings and HEAD requests; no training data is
stored.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_flores import FLORES_FOR_CODE

import pycountry

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/api/datasets"


def request_json(url: str, attempts: int = 4) -> object:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}: {last!r}")


def head_size(url: str) -> int | None:
    """Content-Length of a file, or None when it is absent."""
    try:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            value = response.headers.get("Content-Length")
            return int(value) if value else 0
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return None


def flores_codes(flores_dir: Path) -> dict[str, list[str]]:
    """Language code -> FLORES-200 files, from the dev split."""
    files = sorted(p.name.rsplit(".", 1)[0] for p in (flores_dir / "dev").glob("*.dev"))
    grouped: dict[str, list[str]] = {}
    for name in files:
        grouped.setdefault(name.split("_")[0], []).append(name)
    return grouped


def covered_codes() -> set[str]:
    """Language codes the bundled model already has a label for."""
    codes = set()
    for flores in FLORES_FOR_CODE.values():
        codes.add(flores.split("_")[0])
    return codes


def choose_primary(files: list[str]) -> str:
    """Preferred file when one language has several scripts."""
    for preferred in ("_Latn", "_Cyrl", "_Arab", "_Deva"):
        for name in files:
            if name.endswith(preferred):
                return name
    return sorted(files)[0]


def openlid_inventory() -> dict[str, dict]:
    """Language code -> files and bytes in HPLT/OpenLID-v3."""
    entries = request_json(f"{HF}/HPLT/OpenLID-v3/tree/main/data")
    inventory: dict[str, dict] = {}
    for entry in entries:
        path = entry.get("path", "")
        match = re.match(r"data/([a-z]{3})_([A-Z][a-z]{3})\.parquet$", path)
        if not match:
            continue
        code = match.group(1)
        item = inventory.setdefault(code, {"files": [], "bytes": 0})
        item["files"].append(path)
        item["bytes"] += int(entry.get("size") or 0)
    return inventory


def source_codes(code: str) -> list[str]:
    """MADLAD and Wikipedia use ISO 639-1 where it exists, then ISO 639-3."""
    language = pycountry.languages.get(alpha_3=code)
    alpha_2 = getattr(language, "alpha_2", None) if language else None
    return [alpha_2, code] if alpha_2 else [code]


def madlad_inventory(codes: list[str], workers: int = 8) -> dict[str, dict]:
    """Language code -> the working MADLAD code, files and bytes."""

    def probe(code: str) -> tuple[str, dict]:
        for candidate in source_codes(code):
            url = f"{HF}/allenai/MADLAD-400/tree/main/data/{candidate}"
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    entries = json.loads(response.read())
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
                continue
            files = [e["path"] for e in entries if e.get("type") == "file" and "clean" in e["path"]]
            if files:
                return code, {
                    "code": candidate,
                    "files": files,
                    "bytes": sum(int(e.get("size") or 0) for e in entries if e.get("type") == "file"),
                }
        return code, {"code": None, "files": [], "bytes": 0}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(probe, codes))


def wikipedia_inventory(codes: list[str]) -> dict[str, str | None]:
    """Language code -> the Wikipedia config code that exists, or None."""
    entries = request_json(f"{HF}/wikimedia/wikipedia/tree/main")
    available = {
        entry["path"].split(".", 1)[1]
        for entry in entries
        if entry.get("type") == "directory" and entry["path"].startswith("20231101.")
    }
    return {
        code: next((candidate for candidate in source_codes(code) if candidate in available), None)
        for code in codes
    }


def tatoeba_sizes(codes: list[str], workers: int = 8) -> dict[str, int | None]:
    def probe(code: str) -> tuple[str, int | None]:
        url = f"https://downloads.tatoeba.org/exports/per_language/{code}/{code}_sentences.tsv.bz2"
        return code, head_size(url)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(probe, codes))


def build_rows(
    flores: dict[str, list[str]],
    skip: set[str],
    openlid: dict[str, dict],
    madlad: dict[str, dict],
    wikipedia: dict[str, str | None],
    tatoeba: dict[str, int | None],
) -> list[dict]:
    rows = []
    for code, files in sorted(flores.items()):
        if code in skip:
            continue
        openlid_item = openlid.get(code, {"files": [], "bytes": 0})
        madlad_item = madlad.get(code, {"files": [], "bytes": 0})
        tatoeba_bytes = tatoeba.get(code)
        wiki_code = wikipedia.get(code)
        sources = [
            name
            for name, present in (
                ("openlid", bool(openlid_item["files"])),
                ("madlad", bool(madlad_item["files"])),
                ("wikipedia", bool(wiki_code)),
                ("tatoeba", bool(tatoeba_bytes)),
            )
            if present
        ]
        rows.append(
            {
                "code": code,
                "flores_files": "|".join(files),
                "primary_flores": choose_primary(files),
                "openlid_files": "|".join(openlid_item["files"]),
                "openlid_bytes": openlid_item["bytes"],
                "madlad_code": madlad_item.get("code") or "",
                "madlad_files": len(madlad_item["files"]),
                "madlad_bytes": madlad_item["bytes"],
                "wiki_code": wiki_code or "",
                "tatoeba_bytes": tatoeba_bytes or 0,
                "non_flores_sources": len(sources),
                "sources": "|".join(sources),
            }
        )
    rows.sort(
        key=lambda row: (row["non_flores_sources"], row["openlid_bytes"] + row["madlad_bytes"] + row["tatoeba_bytes"]),
        reverse=True,
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flores-dir", type=Path, default=ROOT / "data/raw_audit/flores200_dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/m0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--skip-code",
        default="arb,ckb,prs,zho,azb,nno",
        help="codes already represented by a bundled label, or not a label at all",
    )
    args = parser.parse_args(argv)

    flores = flores_codes(args.flores_dir)
    skip = covered_codes() | {code.strip() for code in args.skip_code.split(",") if code.strip()}
    candidates = [code for code in flores if code not in skip]
    print(f"FLORES-200 languages: {len(flores)}; candidates after skip: {len(candidates)}", flush=True)

    print("OpenLID-v3 ...", flush=True)
    openlid = openlid_inventory()
    print("MADLAD-400 ...", flush=True)
    madlad = madlad_inventory(candidates, args.workers)
    print("Wikipedia ...", flush=True)
    wikipedia = wikipedia_inventory(candidates)
    print("Tatoeba ...", flush=True)
    tatoeba = tatoeba_sizes(candidates, args.workers)

    rows = build_rows(flores, skip, openlid, madlad, wikipedia, tatoeba)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "language_inventory.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "flores_languages": len(flores),
        "skipped": sorted(skip & set(flores)),
        "candidates": len(rows),
        "with_three_or_more_sources": sum(1 for row in rows if row["non_flores_sources"] >= 3),
        "with_two_sources": sum(1 for row in rows if row["non_flores_sources"] == 2),
        "with_one_source": sum(1 for row in rows if row["non_flores_sources"] == 1),
        "flores_only": sum(1 for row in rows if row["non_flores_sources"] == 0),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
