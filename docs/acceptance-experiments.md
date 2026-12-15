# Acceptance-policy experiments (2026-12-14): what was tried and what it cost

This page records every attempt to answer "why does the model refuse, and can it refuse
less without getting things wrong". It exists so the next attempt does not re-derive it.
All rules were fitted on **FLORES `dev`** (the split the v23 policy was fitted on) and
reported on FLORES `devtest`, CommonLID and the public test. Nothing was tuned on
devtest, CommonLID or the public test.

Baseline throughout: the v23 policy as released — temperature 0.9436, global confidence
cutoff 0.9366, per-length top-2 margin floor 0.9160 (short) / 0.9178 (long).

| Source | Accepted | Correct accepted | Accepted errors | Coverage | Accepted precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLORES dev | 337,676 | 337,353 | 323 | 91.83% | 99.9043% |
| FLORES devtest | 344,733 | 344,391 | 342 | 91.82% | 99.9008% |
| CommonLID | 302,773 | 301,689 | 1,084 | 86.39% | 99.6420% |
| Public test (WiLI/MASSIVE) | 176,442 | 176,047 | 395 | 93.06% | 99.7761% |

## The constraint that decides everything

The refused pool is not precise. Among the 30,053 dev refusals, raw top-1 was right for
21,065 (70.1%). Cutting by margin does not separate them:

| Refusals with margin ≥ | Texts | Raw top-1 right | Precision of the slice |
| ---: | ---: | ---: | ---: |
| 0.90 | 1,737 | 1,663 | 95.74% |
| 0.80 | 7,437 | 6,928 | 93.16% |
| 0.70 | 11,078 | 10,021 | 90.46% |
| 0.50 | 16,289 | 13,997 | 85.93% |
| 0.00 | 30,053 | 21,065 | 70.09% |

Margin distributions overlap: raw-right refusals have margin p50 0.680 / p90 0.894,
raw-wrong refusals 0.259 / 0.731. So accepting more always mixes in wrong answers at a
rate the score itself cannot separate. **Any coverage gain measured on dev costs
precision**; the only question is how much.

## A1. English only: cutoff 0.50, margin floor 0.30

Fitted on dev, one language, as an isolated probe: how much does English alone gain?
(This is the English-only variant. The shipped `model.npz` carries the fifty-language
A2 policy below, which includes `en` at 0.50 / 0.30; its numbers are the A2 row.)

| Source | Change | Coverage | Precision |
| --- | --- | --- | --- |
| FLORES devtest | +1,724 correct, +17 errors | 91.82% → 92.28% | 99.9008% → 99.8964% |
| CommonLID | +6,855 correct, +135 errors | 86.39% → 88.39% | 99.6420% → 99.6065% |
| Public test | +1,401 correct, +365 errors | 93.06% → 93.99% | 99.7761% → 99.5735% |

English acceptances on devtest: 1,677 → 3,418 of 3,780 predicted-English rows (44.4% → 90.4%).

## A2. Fifty languages: per-language grid, 5% error budget

Rule fixed before looking at results: per predicted language with ≥200 dev rows, the
loosest point of confidence {0.50, 0.70, 0.85} × margin {0.30, 0.50, 0.70, 0.90} whose
extra accepted errors stay ≤5% of the extra accepted correct answers; never stricter;
languages recovering <10 rows keep the global values. 50 languages qualified.

| Source | Accepted | Correct accepted | Errors | Coverage | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLORES dev | 342,741 | +4,921 | 467 | 93.21% | 99.8637% |
| FLORES devtest | 349,893 | +4,910 | 592 | 93.19% | 99.8308% |
| CommonLID | 313,644 | +10,254 | 1,701 | 89.49% | 99.4577% |
| Public test | 179,940 | +3,017 | 876 | 94.91% | 99.5132% |

Tighter budgets move along the same curve rather than off it: 2% gives the public test
+2,196 correct / +357 errors (99.5799%), 1% gives +1,727 / +283 (99.6201%).

The public test is the hardest case (6.3 correct per new error, against 19.6 on devtest
and 16.6 on CommonLID). Part of that cost is label noise, not misclassification: of the
524 wrong `en` acceptances, 230 carry confidence ≥0.90, and spot checks show plainly
English text carrying `ig`, `yo` or `km` WiLI labels — for example "who invented peanut
butter, then" labelled `ig`. The labels cannot separate the two cases.

## A3. Pair-aware rules (keyed by best and runner-up): nothing

For each (predicted language, runner-up) pair, a margin floor was chosen so the rows it
adds keep a Wilson lower bound of 0.995, 0.999 or 0.9995. **Zero cells qualified at any
target**: even a perfectly correct cell with ~130 rows has a lower bound near 0.96, and
no cell had the volume to earn the bound. Empirically the (pair, margin) cells sit at
96–98% precision, below the 99.90% baseline. The runner-up identity is not a usable
signal: it equals the gold only for wrong refusals (64.4% of them) and never for right
ones, so a pair rule cannot tell which case it is looking at.

## A4. Error-budget knapsack: the best dev cell costs 36 errors on WiLI

Cells of (predicted language, margin bucket 0.1) were added in precision order until the
error budget was used. The budget of **zero** extra errors on dev adds 314 correct
answers and, on the public test, 272 correct against **36 extra errors**
(99.7761% → 99.7562%). Gains fitted on FLORES do not transfer to WiLI.

## A5. Lexical gate (distinctive-word support): free on FLORES, not on WiLI

A per-language list of distinctive words was built from the training corpus (20,000
sampled rows per language; a word qualifies with ≥20 occurrences and ≥85% share). A
refused row is accepted when ≥2 of its words belong to the predicted language's list and
none belong to another language's list.

| Source | Rows added | Added precision | Aggregate precision |
| --- | ---: | ---: | ---: |
| FLORES dev | 441 | 99.77% | 99.9041% (baseline 99.9043%) |
| FLORES devtest | 396 | 99.75% | 99.9006% (baseline 99.9008%) |
| Public test | 312 | 88.14% | 99.7556% (baseline 99.7761%) |

Free on FLORES, a real loss on WiLI, because short wiki fragments are full of proper
nouns and foreign words that match a distinctive-word list by accident.

## What this means

1. **No rule over these scores gives both.** More coverage and equal precision cannot
   both come from a threshold on the model's own output. Every family above was tried.
2. **The public test is the binding constraint**, and part of it is label noise. A
   keeper would need either better weights (see "Exp R" in [experiments](experiments.md),
   recorded with the CommonVoice pipeline change) or a stronger external signal (a teacher
   model), not a different acceptance rule.
3. **`bs`/`hr` remain refusals by design** (95–97% refused; the pair is not separable on
   short text) and were deliberately excluded from every rule above.

## Machine-readable numbers

[`evaluation-acceptance-2026-12-14.json`](evaluation-acceptance-2026-12-14.json) holds the
same tables for scripts: baseline, A1, A2, the budget and lexical variants, and the
refusal-slice curve. The raw per-row dumps and the fitting scripts were scratch files and
are not kept; the rules are described above well enough to re-derive them from
`tools/diagnose_und.py` and the split files listed in [datasets](datasets.md).

## Not checked

- A second seed for any of these rules; all numbers are one fit on one split.
- Whether the lexical gate improves with a larger lexicon (the variant with 4x more words
  was built but only the small one was measured).
- Whether a teacher-model veto can recover coverage at equal precision. It would mean
  shipping or querying a much larger model, which the release deliberately avoids.
