# English and Spanish: status and options (2026-12-10)

Owner decision (2026-12-09): English and Spanish performance is the top priority and
the current level is not acceptable. This page records what is measured, what was
tried, and what is still a decision.

## Current state (v23)

**FLORES-200 devtest, per-label F1:**

| Model | `en` full | `en` ≤20 | `es` full | `es` ≤20 |
|---|---:|---:|---:|---:|
| v23 | 99.70 | 88.38 | 100.00 | 84.93 |

FLORES is saturated for these two labels; differences of 0.1 pp there are noise.

**CommonLID (web, evaluation-only), raw top-1:**

| Model | accuracy | macro F1 | `en` | `es` | `ms` |
|---|---:|---:|---:|---:|---:|
| v23 | 95.65 | 85.01 | 84.34 | 90.37 | 90.34 |
| E3.4 uniform weights | **95.71** | **85.54** | 84.62 | 90.52 | 90.20 |
| E3.5 new en/es rows | 95.54 | 84.66 | **85.99** | 90.11 | 91.65 |
| E2.1 262k buckets | 95.45 | 85.08 | 83.91 | 91.20 | 86.79 |

**English by length on the web (v23):** ≤20 chars 45.9% raw / 3.8% accepted coverage;
21–50 65.1 / 9.6; 51–100 83.5 / 32.0; >100 96.3 / 70.2. Long English is fine; the
average is dragged down by short fragments (names, links, broken phrases).

**Spanish by length:** ≤20 48.4 / 10.1; 21–50 78.9 / 26.5; 51–100 86.6 / 55.6;
>100 98.3 / 91.9.

**Main confusions:** English → `sw`, `ms`, `jv`, `sn`, `my`, `id`; Spanish → `gl`,
`gn`, `qu`, `pt`. Several of those labels' corpora contain English or Spanish text;
the measured English contamination in other labels is small (0.27% of sampled rows,
8 confident rows in 30,000), so this is not the main cause.

## Causes, ranked by evidence

1. **Short web text.** Both languages are strong above 100 characters and weak below
   50. This is a domain effect, not a class-size effect.
2. **The acceptance policy.** v23 uses one global threshold plus a margin floor.
   English confidence is lower than most languages, so the same threshold withholds
   half of the English lines that the model actually gets right.
3. **Class weighting.** The loss weights classes by `count^-0.5`; English and Spanish
   are the largest classes and therefore the lowest weight. E3.4 shows removing this
   is neutral on FLORES and slightly better on the web.
4. **Data volume.** English has 150k training rows. The licence allowlist leaves
   207k new English rows in OpenLID-v3 (after dedup). E3.5 shows the data helps
   English (+1.65 pp on web) but costs the rest of the model.

## What has been tried

- **E3.4 (uniform weights):** FLORES neutral, web macro F1 +0.53, English +0.28.
  Candidate; one seed, no calibration yet.
- **E3.5 (new en/es rows):** English +1.65 pp on web, overall −0.10 pp FLORES and
  −0.35 macro F1 on web. Spanish unchanged. Not shippable alone.
- **E3.6 (running 2026-12-10):** new en/es rows + uniform weights. Tests whether
  the English gain survives without the overall loss.
- **E2.1 (262k buckets):** rejected; short-text gain at the cost of long text and
  Malay.
- **Data cleaning (E1.1):** 17 rows in a 20k audit sample; too small to matter.
- **Distillation (E1.2) and contrastive loss (E1.3):** both negative.

## Options and pending decisions

**A. Per-language thresholds (no retraining).** On CommonLID English lines:

| English threshold | Coverage | Precision |
|---|---:|---:|
| current (global + margin) | 49.4% | 98.3% |
| 0.7 | 70.4% | 97.3% |
| 0.6 | 73.8% | 96.5% |
| 0.5 | 77.3% | 95.6% |

Spanish: current 68.9% at 98.0%; threshold 0.7 gives 85.7% at 96.7%.

Decision for the owner: is ~97% accepted precision acceptable in exchange for
answering 70–86% of texts instead of half? Thresholds would be fitted on validation
data with a precision constraint, not tuned on CommonLID (evaluation-only).

**B. Ship the uniform-weight model (E3.4)** after a second seed and a calibration
refit. Small but consistent web gain; no FLORES loss.

**C. Combine data and weights (E3.6).** If it keeps the English gain without the
overall loss, it is the v24 candidate.

**D. More English/Spanish data of a different kind.** SMOL is small; MADLAD-400 and
FineWeb-2 are already partially used and could be sampled deeper for `en`/`es`.

## Not checked

- Calibration and coverage of E3.4/E3.5/E3.6 (training checkpoints carry no `und`
  policy; the CommonLID acceptance numbers above are v23 only).
- Seed variance for all three runs (one seed each).
- Whether the Spanish confusions (`gl`, `gn`, `qu`) are label noise in those
  corpora — the audit sample is too small to tell.
