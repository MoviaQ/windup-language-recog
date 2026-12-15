# Datasets: what we may train on, what is evaluation-only

This page records the source decisions behind the corpus, so a future change
does not have to rediscover them. Dates are absolute; "owner" means the project
owner.

## Training sources

| Source | Hugging Face ID | Licence (as published) | Status |
| --- | --- | --- | --- |
| MADLAD-400 | `allenai/MADLAD-400` | Dataset card states CC-BY-4.0; the Hugging Face metadata field says `odc-by`. Both require attribution. | Already used by `prepare_multidomain_data.py` |
| FineWeb-2 | `HuggingFaceFW/fineweb-2` | ODC-By 1.0, plus Common Crawl Terms of Use | Already used, partially |
| OpenLID-v3 | `HPLT/OpenLID-v3` | Per source; see the `licenses` directory in `hplt-project/openlid`. Minimum is free non-commercial research use; the model is GPL-3.0. | **Owner approved 2026-12-08** for training data use |
| SMOL (smolsent) | `google/smol` | CC-BY-4.0 | **Owner approved 2026-12-08** |
| CommonVoice 17.0 (sentences) | `fsicoli/common_voice_17_0` (mirror of `mozilla-foundation/common_voice_17_0`) | CC0 1.0 for the sentences | **Owner approved 2026-12-14**; used by `tools/augment_commonvoice.py` |

Notes that matter before shipping weights trained on these:

- OpenLID-v3 mixes sources with different terms and the corpus uses the
  allowlist in `prepare_multidomain_data.py` (`OPENLID_ALLOWED_TAGS`): mt560,
  setimes, globalvoices, nllbSeed, mizan, tico, jojajovai, americas-nli, pali,
  wili2018, tatoeba, commonvoice, hkcancor, Vukuzenzele. Everything else is
  excluded by name, including the non-commercial tags (xlsum, leipzig, til,
  afriqa) and sources the owner rejected (lti, tep, madar, iadd, voa).
  `tools/build_extra_corpus.py` imports that same allowlist; `--openlid-sources
  all` exists only for experiments that must not ship.
- Because the allowlist overlaps what the main pipeline already streams, a
  corpus built from OpenLID alone largely re-adds sources already in
  `data/prepared_v3`. The genuinely new material is SMOL; plan experiments as
  "v3 plus SMOL", not "extra only".
- SMOL ships sentence pairs (`smolsent/`, fields `sl`, `tl`, `src`, `trg`).
  Only the non-English side (`trg`, labelled by `tl`) is used. The `gatitos/`
  files are token-level glosses and are not used for training.
- Both sources are weak-label data: OpenLID labels come from automated
  curation, SMOL from professional translation. They add coverage, not
  verified ground truth.

## Evaluation-only sources (never train on these)

| Source | Hugging Face ID | Why |
| --- | --- | --- |
| CommonLID | `commoncrawl/CommonLID` | Common Crawl ToU; the card explicitly forbids training use and re-hosting |
| FLORES-200 | `facebook/flores`, `openlanguagedata/flores_plus` | CC-BY-SA-4.0, and project policy keeps devtest out of every fitting step |
| WiLI-2018 / MASSIVE | local archives | Split policy: training uses train/validation parts only |

Training on an evaluation set would invalidate the only independent
measurements we have. CommonLID is the web-domain check (Exp J); FLORES devtest
is the reporting set; FLORES dev may select checkpoints and thresholds.

## How to fetch

```bash
# OpenLID-v3 parquet (195 scripts, ~6.2 GB)
.venv/bin/python - <<'PY'
import json, urllib.request
url = "https://huggingface.co/api/datasets/HPLT/OpenLID-v3"
data = json.load(urllib.request.urlopen(url))
for entry in data["siblings"]:
    name = entry["rfilename"]
    if name.startswith("data/") and name.endswith(".parquet"):
        print(name)
PY
# download each into data/raw_openlid/{lang}_{Script}.parquet

# SMOL sentence pairs into data/raw_smol/smolsent/*.jsonl
# (files named {lang}_en.jsonl or {lang}_{lang2}.jsonl under smolsent/)

# CommonLID (gated: accept the dataset card terms while logged in)
# files are data/{iso3}-commonlid.jsonl, place them in reports/commonlid/
```

gated sources need an account that has accepted the dataset terms; the token
itself is not enough. Do not commit downloaded data; `.gitignore` excludes
`data/raw_*`.

## Building a training corpus from them

```bash
.venv/bin/python tools/build_extra_corpus.py \
  --openlid-dir data/raw_openlid --smol-dir data/raw_smol \
  --out data/prepared_extra --cap 50000
.venv/bin/python train_model.py --data-dir data/prepared_extra ...
```

### CommonVoice sentences (added 2026-12-14)

`tools/augment_commonvoice.py` appends short spoken sentences to an existing
corpus. It streams only `transcript/{lang}/validated_sentences.tsv` (no audio),
keeps the `sentence` column, cleans it with the release preprocessing, and
refuses anything that matches FLORES **dev or devtest** (exact or 5-word
shingle). Duplicates are checked against **every label** in the base corpus, not
just the target language, because the builder keeps one label per text key: the
same sentence must never train as two languages. Validation stays the base
split, so a retrain differs from v23 only in the training distribution.

```bash
.venv/bin/python tools/augment_commonvoice.py \
  --base-dir data/prepared_v3_enes --out data/prepared_v24 \
  --languages en es fr de it pl pt nl cs ro hu fi da sv tr ru uk ar ja zh \
  --cap-per-language 50000 --flores-dir data/raw_audit/flores200_dataset
```

The 2026-12-14 build added 817,329 rows across 20 languages (en 407,320 and
es 450,000 rows in total); 21,017 candidates were duplicates, 17,106 too short
and 2,181 hit the FLORES guard. That build predates the cross-label check: it
contains 268 rows whose text already exists in the base corpus under another
label, and 12 that collide between the added languages. A rebuild with the
current tool drops them. Use `--local-dir` to read the transcript files from
disk instead of Hugging Face.

The builder removes FLORES text (exact key and 5-word shingle overlap), drops
letterless rows after cleanup, caps rows per language, and writes a manifest
with source counts and per-language totals.

## Evaluation

```bash
.venv/bin/python tools/evaluate_commonlid.py --model model.npz \
  --data-dir reports/commonlid --output reports/commonlid/v23.json
```

The script scores only lines whose gold tag maps to our label set and reports
the skipped remainder, so the number is honestly partial (55 of 108 tags for
the 100-code model).
