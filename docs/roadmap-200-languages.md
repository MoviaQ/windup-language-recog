# Roadmap: 186 languages

> **Target revised (2026-12-05).** M0 found that FLORES-200 yields 186
trainable languages under one-label-per-language. The filename is historical;
the scope below is 186.

This page is the plan for turning the 100-code model into a 186-language model.
It records the scope decisions, the data work, the evaluation rules and the
milestones. It is a plan, not a result: nothing here has been trained yet.

## Goal

A CPU-only model covering **186 languages** with **one label per language**,
comparable to GlotLID v4 restricted to the same 186 on FLORES-200 devtest, at no more
than ~30 MB.

- Primary measure: raw accuracy and macro F1 on FLORES-200 devtest, restricted to the
  186 labels, with the paired bootstrap and McNemar used elsewhere in this repo.
- Secondary: UDHR-LID and CommonLID (web) on the same 186 labels; calibrated
  coverage and accepted precision; the product set (P1).
- Size and runtime: int8 checkpoint, numpy only, no PyTorch at inference.

## Scope decisions (2026-12-04)

| Decision | Choice |
|---|---|
| Start size | 186 languages |
| Labels | one per language; no script labels (`sr_Latn`/`sr_Cyrl` are one `sr`) |
| Code scheme | ISO 639-1 where it exists, otherwise ISO 639-3 |
| Script handling | none for now; a script feature (E3.2) is a later option, not a label |
| Out-of-set input | keep the acceptance policy (`und`), no separate `other` class yet |
| Data cap | 20k rows per language in M1, raise where data exists in M2 |

Language-only labels are a deliberate simplification: a smaller API surface and no
new breaking change beyond the added codes. The cost is that a model cannot use
script to separate `sr_Latn` from `sr_Cyrl`; both are trained under `sr`.

## Label set

- Build `data/languages-186.json` from the FLORES-200 language list: the current 100
  plus 86 more. Prefer 639-1 codes; for languages without one (e.g. `ace`,
  `ban`, `ceb`, `ckb`, `dzo`, `fon`, `mad`), use the 639-3 code.
- Build `data/flores186_map.json` mapping each label to its FLORES-200 file(s), the
  way `FLORES_FOR_CODE` does for 100 codes today.
- Before training, decide per language whether it is separable from its neighbours
  with the available data. GlotLID v4 dropped 179 labels it could not separate;
  we should expect to merge a few rather than ship a label that only looks good on
  average.
- Keep the existing 100 codes unchanged. Adding codes must not rename or remove
  an existing one.

## Data

Sources, in order of preference:

1. **OpenLID-v3** (194 languages, open data) — closest to the 186 target; use its
   permissive tags and the same filters as the multidomain build.
2. **Wikipedia** dumps per language edition — broad, but formal.
3. **Tatoeba** and **MASSIVE/WiLI** — short sentences; already part of the 100-code
   build.
4. **MADLAD-400** clean shards — web text for languages that have them.
5. **GlotLID-C** — only if access is granted; it is the fallback for the tail, not
   the default, because of its licence and Bible-heavy composition.

Rules that carry over unchanged:

- Every FLORES-200 dev and devtest file (all 204) is removed from training by the
  existing shingle filter. This becomes more important, not less, at 186 labels.
- Exact and prefix/suffix near-duplicate removal; per-label script filter.
- Rows under more than one label are dropped.
- Manifest per build: per-language counts, drop reasons, source URLs and hashes.

New work specific to 186 languages:

- **Data inventory (M0).** For each of the 186 labels, how many rows are available
  per domain, and which languages would be Bible-only. No training until this
  table exists.
- **Label audit.** Run `tools/audit_label_noise.py` with the GlotLID teacher on a
  sample of the new languages before trusting them. Extend
  `data/glotlid_labels.json` to 186 codes the same way it covers 100 today.
- **Licensing.** The 100-code corpus already carries the MT560/JW300 risk the
  owner accepted. Adding OpenLID-v3 rows for 100 more languages needs the same
  explicit decision, recorded in `THIRD_PARTY_NOTICES.md`.

## Architecture

No structural change is planned for M1:

- one mean EmbeddingBag, 131,072 buckets × 64, character 1–5-grams plus words;
- 128-unit ReLU hidden layer, classifier 186 × 128;
- int8 row-wise storage; estimated file about 9 MB (the table dominates; the
  classifier grows by 100 × 128 floats).

If M1 saturates, the ordered options are the ones already planned: E2.1 (262k × 64
in int8) with a seed control, then E2.2 (separate word and character tables).

## Evaluation

- **Selection:** FLORES-200 dev, macro F1, one epoch per checkpoint as today.
- **Reporting:** FLORES-200 devtest read once per checkpoint; UDHR-LID restricted to
  the 186; CommonLID only if its licence and access allow (evaluation only).
- **Reference:** GlotLID v4 restricted to the same 186 labels, predicted with
  `tools/predict_fasttext.py` and compared with `tools/evaluate_flores.py`.
- **Seed rule:** an effect below 0.3 pp needs a second seed or a second-seed
  control ([evaluation validity](evaluation-validity.md)).
- **Product:** report the calibrated model (coverage + accepted precision), not
  only raw accuracy.

Success for M1 is not "186 labels exist". It is: macro F1 on the 186-language
FLORES-200 devtest is at least GlotLID v4's, within the seed spread, and the model is
under 30 MB. If a language cannot reach a usable F1, merge it or drop it; do not
ship a label that is always withheld.

## Milestones

| Milestone | Work | Exit criterion |
|---|---|---|
| **M0** | label set, FLORES-200 map, data inventory, licence decision | 190 clean labels found; 186 chosen. Six FLORES languages have no training source. See [M0 inventory](m0-language-inventory.md) |
| **M1** | build at 20k rows/language, train baseline, evaluate | 186-language FLORES-200 devtest measured against GlotLID restricted |
| **M2** | raise the cap to 100k where data exists; word rows; optional E2.1 | M1 result holds or improves; seed control run |
| **M3** | acceptance calibration, int8 export, release candidate | calibrated coverage/precision reported; `.npz` verified against `.pt` |

## Cost and risks

- **Build:** 186 × 20k = 3.7M rows. Expect 1–3 hours of downloads and filtering,
  depending on how many sources are already cached; disk tens of GB.
- **Training:** about 5 minutes per epoch at 4M rows on 12 cores (scaling from
  17 minutes at 15M), so M1 is a sub-hour run.
- **M2:** 186 × 100k = 18.6M rows; hours to build, about 25 minutes per epoch.

Risks, in order:

1. **Tail languages with one domain.** If a language only has Bible text, it will
   behave like the ConLID problem and fail on web text. Decide per language.
2. **Label ambiguity.** More labels means more close pairs; merge rather than
   pretend.
3. **Licensing.** OpenLID-v3 data is open but its model is GPL-3.0; GlotLID-C is
   request-only. Both need an owner decision before the build.
4. **Evaluation leakage.** All 204 FLORES-200 dev/devtest files must be filtered; a
   single missed file invalidates the comparison at 186 labels.
5. **Short text.** More classes makes short inputs harder; the E1.0 word rows are
   the mitigation to test first.

## Open questions

- Which 86 languages to add: the next FLORES-200 languages by product interest, or
  by data availability? M0 should answer with counts, not preference.
- Whether to keep the current 100 acceptance thresholds or refit all 186 from the
  start. Refitting is cheaper before the release than after.
- Whether CommonLID access is available; if not, UDHR plus the product set carry
  the off-domain check.
