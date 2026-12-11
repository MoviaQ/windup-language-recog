# Diagnostic candidates (all PENDING, BLOCKED) — procedure notes

No raw or normalized texts in this file or in any report artifacts.
All counts below are aggregates over row identifiers and hashes only.

## 0. Iteration log

- **Iteration 1** `v22-confidence-en-es-bg`: zeroed confidence cutoffs for
  predicted en/es/bg. Result on full original valid: 118 recovered but
  **9 new errors** (valid) + **1 new sanity error** (pl, local).
  **REJECTED** — files kept frozen under `reports/candidates/` for audit,
  never deployed.
- **Iteration 2** `v22-confidence-fitted` (below): minimal fitted lowering
  with a wrong-row veto at every cell. Zero new errors, zero regressions.

## 1. Confirmed problems found by self-review (fixed)

1. **Normalized-text leak.** `_record_ids` persisted `text_key` (full
   normalized text), so omitting `text` did NOT protect content.
   Fix: records carry only `text_sha256` (raw) and `normalized_key_sha256`
   (SHA-256 over UTF-8 of `text_key`). `text_key` is still used in memory
   for grouping but is never written to disk. Failing tests first
   (`test_record_ids_hash_normalized_key`, updated collector test), then fix.
2. **Copied predictions for case/accent variants.** `run_baseline.py`
   collected inference only for dedup-first rows and copied the record onto
   other raw rows sharing the normalized key — but the model is
   case-sensitive, so the `original_kept` population could be WRONG.
   Fix: the full filtered population always goes through REAL per-row
   `collect_records`; dedup is a first-row *view* (`select_firsts` by hash,
   no extra forwarding, no copied predictions). Old `valid_*`/`local_*`
   reports were regenerated from scratch.

## 2. Hardening in the same pass

- `evidence_class` names the evidence SOURCE
  (`non-binding-local-demo` / `public-validation-adaptive-diagnostic`),
  never the runtime `code_group` (`short`/`long` stays in `code_group`).
- Strict input validation: missing CSV columns and zero usable rows raise
  `ValueError` naming the file (never a silent empty report); empty/und
  rows are excluded with counts.
- Divergence/decision assertion errors carry row identifiers only, never text.
- `torch.set_num_threads(2)` in runners. `model.pt` only ever read.

## 3. Candidate v22-confidence-en-es-bg (calibration-only)

- Built by `diagnostics/build_candidate.py` from `model.pt` (SHA-256
  `358586ac346be2f4c263d90a6c521cf766a94a3b60787e8efefd424e4337579b`).
- Change: zeroed effective confidence cutoffs for predicted en/es/bg at the
  language level and in all existing contextual entries (7 touched values,
  see `*.manifest.json`). Global cutoff, margin floors, ensemble agreement,
  lexical tables, temperature and ALL raw weights unchanged.
- Weight-identity proof: all 5 `state_dict` tensors equal by key
  (`torch.equal`), zero differing tensors.
- Checkpoint: `reports/candidates/v22-confidence-en-es-bg.pt` (SHA-256
  `9a14f90d784a79b82a28b4a78b71285a074e2601143e17c3840d3f4dd652a083`).
  Base weights file untouched. No release/main changes. Final test set
  never downloaded.

## 4. Paired results, full original population (min_words=3, split-based)

Public papluca valid (`data/raw/papluca_valid.csv`, 1705420 B,
SHA-256 `e0de8be0ab02445906efdbdc30bfc30534a6a224a78c21cea4b35e3bb7f5645b`,
10000 rows): kept 9025, n_paired 9025.

- Baseline v21: A=8376, C=8371, E=5, U=649.
- Candidate: A=8503, C=8489, E=14, U=522.
- Transitions: correct->correct 8371, und->und 522, **und->correct 118**,
  **und->wrong 9**, wrong->wrong 5. Zero correct->* regressions.
- Per focus language (und->correct / und->wrong): es 18/0, bg 58/0,
  en 42/0, ru 0/0, sw 0/0, nl 0/2.
- Per length (und->correct / und->wrong): 3-5: 11/1; 6-10: 30/5;
  11-25: 59/0; >25: 18/3.
- Case/accent check: 0 normalized-hash groups with mixed member outcomes
  on valid.
- Local sanity (demo+synthetic, n=106): und->correct 1 (en), und->wrong 1
  (pl), correct->correct 101, zero regressions of previously-correct rows.

## 5. Status

- `deployment_status: BLOCKED` — missing: frozen tickets, independent
  holdout, fastText matched evaluation.
- This is DESCRIPTIVE ADAPTIVE validation (languages were chosen on this
  same valid set), NOT a blind test and NOT model selection. No publishing;
  candidate stays PENDING under `reports/candidates/`.

## 6. Artifacts (iteration 1, frozen)

- `reports/valid_diagnostics.jsonl` (9025, v21), `reports/valid_summary.json`
- `reports/local_diagnostics.jsonl` (106), `reports/local_summary.json`
- `reports/candidates/v22-confidence-en-es-bg.pt`,
  `.manifest.json`, `.eval.json`, `.local-eval.json`
- Code: `diagnostics/v21_diagnostics.py`, `run_baseline.py`,
  `build_candidate.py`, `run_candidate.py`; tests
  `tests/test_v21_diagnostics.py` (17 diagnostics tests, 43 total OK).

## 7. Iteration 2: v22-confidence-fitted (PENDING, BLOCKED)

Single deterministic algorithm (`diagnostics/fit_confidence.py`, TDD in
`tests/test_fit_confidence.py`: outside-target veto, ties, no-candidates,
other-gate exclusion, cell scoping), frozen BEFORE forward validation.
Per predicted-lang x code_group cell in en/es/bg x short/long, over rows
blocked by nothing except possibly confidence (valid 9025 + authored local
106 as one protective pool; every wrong row of any true language vetoes):
lower the cell threshold to the lowest correct NEW confidence STRICTLY
above every wrong NEW confidence in that cell, else keep the original.
Writes go to contextual entries only; margin/agreement/lexical/temperature/
global/raw weights untouched. Report is explicitly adaptive development
(languages were chosen on this valid set), NOT a blind test.

- Selection `reports/candidates/v22-confidence-fitted.selection.json`:
  bg|long 0.9235->0.7598 (58 correct new, 0 wrong);
  en|long 0.9159->0.9026 (43 correct, 10 wrong vetoing below 0.9008);
  es|long 0.8937->0.8129 (18 correct, 0 wrong).
  Short cells: no qualifying recoveries -> original thresholds kept.
- Checkpoint `reports/candidates/v22-confidence-fitted.pt` (new file;
  iteration-1 files untouched). Weight proof: 5/5 `state_dict` keys equal,
  **0 differing tensors**; only the 3 contextual thresholds above differ.
- Paired forward validation, full original valid (n=9025):
  baseline A=8376/C=8371/E=5/U=649 -> candidate **A=8466/C=8461/E=5/U=559**;
  transitions correct->correct 8371, und->und 559, **und->correct 90**,
  **und->wrong 0**, wrong->wrong 5. Focus (und->correct/und->wrong):
  es 18/0, bg 58/0, en 14/0, ru/sw/nl unchanged (nl's 2 errors from
  iteration 1 are gone). Lengths: 3-5: 8/0; 6-10: 21/0; 11-25: 48/0;
  >25: 13/0. Per-language AND per-length: no correct drop, no error
  increase anywhere. Case/accent divergent groups: 0.
- Local sanity (n=106): 101 correct->correct, 5 und->und, 0 recovered,
  **0 new errors**, 0 regressions (iteration 1 had 1 new pl error here).
- Status stays `deployment_status: BLOCKED` (frozen tickets, independent
  holdout, fastText matched evaluation all still missing). Tool goal is a
  diagnostic candidate, not deployment. Continuation needs: frozen ticket
  set with human labels, a fresh independent holdout, and the matched
  fastText gate evaluation — only then a blind final run.
